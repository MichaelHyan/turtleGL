# -*- coding: utf-8 -*-
"""
turtleGL 光栅后端：反向光线追踪

特性：
    * 全 numpy 向量化，无逐像素 Python 循环
    * 均匀网格粗筛候选三角形 + tile 分块
    * 硬阴影、点光 / 平行光
    * 可接力场做频移与表面亮度修正
"""
import numpy as np


def hex2rgb(c):
    c = str(c).lstrip('#')
    if len(c) == 3:
        c = ''.join(ch * 2 for ch in c)
    if len(c) != 6:
        return np.array([1.0, 1.0, 1.0], np.float32)
    try:
        return np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)],
                        np.float32) / 255.0
    except Exception:
        return np.array([1.0, 1.0, 1.0], np.float32)


def ray_tri(orig, dirs, tris, eps=1e-7):
    """Moller-Trumbore，批量。
    orig:(3,) 或 (M,3)  dirs:(M,3)  tris:(K,3,3)
    返回 t:(M,K)，未命中为 inf
    """
    if orig.ndim == 1:
        orig = np.broadcast_to(orig, dirs.shape)
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    p = np.cross(dirs[:, None, :], e2[None, :, :])
    det = np.einsum('mkj,kj->mk', p, e1)
    good = np.abs(det) > eps
    inv = 1.0 / np.where(good, det, 1.0)
    s = orig[:, None, :] - v0[None, :, :]
    u = np.einsum('mkj,mkj->mk', s, p) * inv
    q = np.cross(s, e1[None, :, :])
    v = np.einsum('mkj,mj->mk', q, dirs) * inv
    t = np.einsum('kj,mkj->mk', e2, q) * inv
    # 边界面用 eps 容差，避免相邻三角形共享边处的采样裂缝（白洞）
    ok = (good & (u >= -eps) & (u <= 1.0 + eps) &
          (v >= -eps) & (u + v <= 1.0 + eps) & (t > eps))
    return np.where(ok, t, np.inf)


class tracer(object):
    def __init__(self, cam, tile=24, ambient=0.06):
        self.cam = cam
        self.tile = int(getattr(cam, 'tile', tile))
        self.ambient = float(getattr(cam, 'ambient', ambient))
        self.gamma = float(getattr(cam, 'gamma', 1.0))
        self.shadow = True
        self.tris = None
        self.cols = None
        self.nrm = None
        self.bg = np.array([1.0, 1.0, 1.0], np.float32)
        self._grid = None
        self._scene_r = 1.0

    # ---------------- 数据准备 ----------------
    def prepare(self, faces):
        V, C, cache = [], [], {}
        for f in faces:
            try:
                pts = np.asarray(f[0], np.float32)
                col = f[1]
            except Exception:
                continue
            if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3:
                continue
            pts = pts[:, [0, 2, 1]]
            key = str(col)
            if key not in cache:
                cache[key] = hex2rgb(col) if ('#' in key) else np.array([1., 1., 1.], np.float32)
            c = cache[key]
            for k in range(1, len(pts) - 1):
                V.append(np.stack([pts[0], pts[k], pts[k + 1]]))
                C.append(c)
        if not V:
            self.tris = self.cols = self.nrm = None
            return self
        self.tris = np.asarray(V, np.float32)
        self.cols = np.asarray(C, np.float32)
        n = np.cross(self.tris[:, 1] - self.tris[:, 0],
                     self.tris[:, 2] - self.tris[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        self.nrm = n / np.maximum(ln, 1e-12)
        allv = self.tris.reshape(-1, 3)
        self._bmin = allv.min(0)
        self._bmax = allv.max(0)
        self._scene_r = float(np.linalg.norm(self._bmax - self._bmin)) * 0.5 + 1.0
        self._build_grid()
        self._setup_camera()
        return self

    def _build_grid(self, target=4):
        T = len(self.tris)
        ext = np.maximum(self._bmax - self._bmin, 1e-6)
        res = int(np.clip(round((T / max(target, 1)) ** (1.0 / 3.0)), 4, 48))
        cell = ext / res
        lo = np.clip(((self.tris - self._bmin) / cell).astype(np.int32), 0, res - 1)
        imin, imax = lo.min(1), lo.max(1)
        rng = (imax - imin + 1).astype(np.int64)
        cnt = rng.prod(1)
        owner = np.repeat(np.arange(T), cnt)
        base = np.repeat(np.cumsum(cnt) - cnt, cnt)
        local = np.arange(int(cnt.sum()), dtype=np.int64) - base
        dx = rng[owner, 0]
        dy = rng[owner, 1]
        dz = rng[owner, 2]
        ix = imin[owner, 0] + local % dx
        iy = imin[owner, 1] + (local // dx) % dy
        iz = imin[owner, 2] + local // (dx * dy)
        key = (ix.astype(np.int64) * res + iy) * res + iz
        order = np.argsort(key, kind='stable')
        self._grid = (key[order], owner[order], res, cell)

    def _setup_camera(self):
        cam = self.cam
        pos = np.array([cam.camera_position[0], cam.camera_position[2],
                        cam.camera_position[1]], np.float32)
        d = np.array([cam.camera_direction[0], cam.camera_direction[2],
                      cam.camera_direction[1]], np.float32)
        nd = np.linalg.norm(d)
        d = d / (nd if nd > 1e-12 else 1.0)
        # up 轴退化兜底：视线与 up 平行时换参考轴，避免正交基塌成零
        up = np.array([0.0, 1.0, 0.0], np.float32)
        if abs(float(d @ up)) > 0.999:
            up = np.array([0.0, 0.0, 1.0], np.float32)
            if abs(float(d @ up)) > 0.999:
                up = np.array([1.0, 0.0, 0.0], np.float32)
        xa = np.cross(up, d)
        nx = np.linalg.norm(xa)
        xa = xa / (nx if nx > 1e-12 else 1.0)
        ya = np.cross(d, xa)
        self.cam_pos = pos
        self.W = np.stack([xa, ya, d])
        self.focal = float(cam.camera_focal) or 1.0
        self.rot = float(cam.camera_rotation)

    def _dirs(self, x0, x1, y0, y1):
        W, H = self.cam.image_size
        X = np.arange(x0, x1, dtype=np.float32) - float(W // 2)
        Y = float(H // 2) - np.arange(y0, y1, dtype=np.float32)
        Xg, Yg = np.meshgrid(X, Y)
        x = Xg.ravel()
        y = Yg.ravel()
        c = np.cos(self.rot)
        s = np.sin(self.rot)
        u = x * c + y * s
        v = -x * s + y * c
        dc = np.stack([u, v, np.full_like(u, self.focal)], 1)
        dc /= np.maximum(np.linalg.norm(dc, axis=1, keepdims=True), 1e-9)
        return dc @ self.W

    def _candidates(self, dirs):
        keys, tri_ids, res, cell = self._grid
        p = self.cam_pos
        reach = float(np.linalg.norm(
            np.maximum(np.abs(self._bmin - p), np.abs(self._bmax - p))))
        far = p + (reach * 1.05 + 1e-3) * dirs
        bmin = np.minimum(far.min(0), self.cam_pos)
        bmax = np.maximum(far.max(0), self.cam_pos)
        lo = np.clip(((bmin - self._bmin) / cell).astype(np.int64), 0, res - 1)
        hi = np.clip(((bmax - self._bmin) / cell).astype(np.int64), 0, res - 1)
        X, Y, Z = np.meshgrid(np.arange(lo[0], hi[0] + 1),
                              np.arange(lo[1], hi[1] + 1),
                              np.arange(lo[2], hi[2] + 1), indexing='ij')
        q = ((X.astype(np.int64) * res + Y) * res + Z).ravel()
        q.sort()
        a = np.searchsorted(keys, q, 'left')
        b = np.searchsorted(keys, q, 'right')
        n = b - a
        tot = int(n.sum())
        if tot == 0:
            return np.arange(len(self.tris))
        runs = np.repeat(np.cumsum(n) - n, n)
        idx = np.repeat(a, n) + (np.arange(tot, dtype=np.int64) - runs)
        return np.unique(tri_ids[idx])

    # ---------------- 主渲染 ----------------
    def render(self, ray_object=None):
        cam = self.cam
        W, H = cam.image_size
        img = np.empty((H, W, 3), np.float32)
        img[:] = self.bg
        if self.tris is None or len(self.tris) == 0:
            return img

        field = getattr(cam, 'field', None)
        has_field = field is not None and getattr(field, 'enabled', False)
        lights = self._collect_lights(ray_object)
        rend = int(getattr(cam, 'rend', 0))
        use_shadow = self.shadow and rend == 1

        b_eps = max(1e-2, self._scene_r * 4e-3)
        ts = max(1, self.tile)
        nx = (W + ts - 1) // ts
        ny = (H + ts - 1) // ts
        total = nx * ny
        done = 0

        for y0 in range(0, H, ts):
            for x0 in range(0, W, ts):
                x1 = min(x0 + ts, W)
                y1 = min(y0 + ts, H)
                dirs = self._dirs(x0, x1, y0, y1)
                if has_field and getattr(field, 'aberration', False):
                    dirs = self._aberrate(dirs, field)

                cand = self._candidates(dirs)
                sub = self.tris[cand]
                t = ray_tri(self.cam_pos, dirs, sub)
                j = t.argmin(1)
                m = np.arange(len(dirs))
                tmin = t[m, j]
                hit = np.isfinite(tmin)

                block = np.empty((y1 - y0, x1 - x0, 3), np.float32)
                block[:] = self.bg

                if hit.any():
                    t_safe = np.where(hit, tmin, 1.0)      # 未命中不乘 inf
                    P = self.cam_pos + dirs * t_safe[:, None]
                    nrm = self.nrm[cand[j]]
                    flip = np.einsum('ij,ij->i', nrm, -dirs) < 0
                    nrm = np.where(flip[:, None], -nrm, nrm)
                    base = self.cols[cand[j]]

                    if rend == 0:
                        rgb = base.copy()          # 材质预览：纯色，不受光照
                    elif rend == 2:
                        rgb = nrm * 0.5 + 0.5
                    else:
                        shade = np.full(len(dirs), self.ambient, np.float32)
                        if rend == 1:
                            for kind, lv, lb in lights:
                                if kind == 'sun':
                                    L = np.broadcast_to(-lv, dirs.shape)
                                    dist = np.full(len(dirs), self._scene_r * 2.0, np.float32)
                                else:
                                    dv = lv[None, :] - P
                                    dist = np.linalg.norm(dv, axis=1)
                                    L = dv / np.maximum(dist[:, None], 1e-9)
                                ndl = np.einsum('ij,ij->i', nrm, L)
                                if ndl.max() <= 0:
                                    continue
                                ndl = np.clip(ndl, 0, None)
                                if use_shadow:
                                    # 起点沿法线 + 光线方向双重偏置；
                                    # 同时给命中距离设下界，掠射棱边时命中自身邻面的极近交点不算遮挡
                                    sh_org = P + nrm * (b_eps * 3.0) + L * b_eps
                                    t_sh = ray_tri(sh_org, L, self.tris)
                                    t_near = b_eps * 8.0
                                    t_far = (dist - 3.0 * b_eps)[:, None]
                                    occ = np.any((t_sh > t_near) & (t_sh < t_far), axis=1)
                                    ndl = np.where(occ, 0.0, ndl)
                                atten = lb / (1.0 + 0.01 * dist ** 2) if kind == 'point' else lb
                                shade += ndl * atten
                        rgb = base * shade[:, None]

                    if has_field and getattr(field, 'relativity', False):
                        g = self._gain(P, dirs, field)
                        # 亮度与色相解耦：亮度只吃一次 g，再统一 Reinhard 压回可见范围
                        gv = np.clip(g, 0.35, 2.8)
                        if getattr(field, 'intensity_shift', True):
                            rgb = rgb * gv[:, None]
                        # 色相：g>1 前向蓝移偏冷，g<1 红移偏暖；系数有界，不会把通道打满
                        sh = np.clip(np.log2(np.maximum(g, 1e-3)), -0.8, 0.8)
                        r_mul = np.clip(1.0 - 0.30 * sh, 0.55, 1.40)
                        b_mul = np.clip(1.0 + 0.30 * sh, 0.55, 1.40)
                        rgb = rgb * np.stack(
                            [r_mul, np.ones_like(sh), b_mul], axis=1).astype(np.float32)
                        over = np.maximum(rgb - 0.8, 0.0)
                        rgb = rgb - over + over / (1.0 + over)   # 膝点压缩：只压过亮部分，不动正常亮度

                    rgb = np.clip(rgb, 0.0, 1.0)
                    if self.gamma != 1.0:
                        rgb = np.power(rgb, 1.0 / self.gamma)
                    block.reshape(-1, 3)[hit] = rgb[hit]

                img[y0:y1, x0:x1] = block
                done += 1
                cam.bar(done, total)
        return img

    # ---------------- 辅助 ----------------
    def _gain(self, P, dirs, field):
        """观测/发射频率比 g = f_obs / f_emit。
        引力/折射：g = n_obs / n_emit
        多普勒：g = γ(1 + β·k̂_view)，dirs 为相机->场景射线，前向时 h=+1 -> 蓝移
        """
        n_emit = np.asarray(field.index(P), np.float32).reshape(-1)
        g = np.ones_like(n_emit)
        if getattr(field, 'gravity_shift', True):
            g = g / np.maximum(n_emit, 1e-9)
        if getattr(field, 'doppler', True):
            vel = getattr(self.cam, 'velocity', None)
            if vel is not None:
                b = np.asarray([vel[0], vel[2], vel[1]], np.float32)
                bm = float(np.linalg.norm(b))
                if bm > 1e-9:
                    bm = min(bm, 0.999)
                    bh = b / np.linalg.norm(b)
                    gam = 1.0 / np.sqrt(1.0 - bm ** 2)
                    h = dirs @ bh                     # 前向像素 h≈+1
                    g = g * gam * (1.0 + bm * h)      # 前向蓝移、后向红移
        return np.maximum(g, 1e-6).astype(np.float32)

    def _aberrate(self, dirs, field):
        """狭义相对论光行差：相机系（运动系）方向 -> 实验室方向。
        n∥ = (d∥ - β) / (1 - β·d∥)
        n⊥ = d⊥ / (γ·(1 - β·d∥))
        """
        vel = getattr(self.cam, 'velocity', None)
        if vel is None:
            return dirs
        b = np.asarray([vel[0], vel[2], vel[1]], np.float32)
        bm = float(np.linalg.norm(b))
        if bm < 1e-6:
            return dirs
        bm = min(bm, 0.999)
        bh = b / max(np.linalg.norm(b), 1e-12)
        gam = 1.0 / np.sqrt(1.0 - bm ** 2)
        d_par = dirs @ bh
        d_perp = dirs - d_par[:, None] * bh
        denom = 1.0 - bm * d_par
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        n_par = (d_par - bm) / denom
        n_perp = d_perp / (gam * denom[:, None])
        n = n_par[:, None] * bh + n_perp
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)

    def _collect_lights(self, ry):
        out = []
        if ry is None:
            return out
        for vec, b in getattr(ry, 'sunlight', []):
            out.append(('sun', np.asarray([vec[0], vec[2], vec[1]], np.float32), float(b)))
        for pos, b in getattr(ry, 'pointlight', []):
            out.append(('point', np.asarray([pos[0], pos[2], pos[1]], np.float32), float(b)))
        for p, vec, b in getattr(ry, 'ray', []):
            out.append(('point', np.asarray([p[0], p[2], p[1]], np.float32), float(b)))
        return out