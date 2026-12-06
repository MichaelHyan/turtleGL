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
        bg = getattr(cam, 'bg', None)
        if bg is None:
            self.bg = np.array([1.0, 1.0, 1.0], np.float32)
        elif isinstance(bg, str):
            self.bg = hex2rgb(bg)
        else:
            self.bg = np.asarray(bg, np.float32).reshape(3)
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

    # ---------------- 弯曲光线（零测地线）路径 ----------------
    def _candidates_box(self, lo, hi):
        """场景网格里与包围盒 [lo, hi] 相交的三角形下标"""
        keys, tri_ids, res, cell = self._grid
        ilo = np.clip(np.floor((lo - self._bmin) / cell).astype(np.int64), 0, res - 1)
        ihi = np.clip(np.floor((hi - self._bmin) / cell).astype(np.int64), 0, res - 1)
        X, Y, Z = np.meshgrid(np.arange(ilo[0], ihi[0] + 1),
                              np.arange(ilo[1], ihi[1] + 1),
                              np.arange(ilo[2], ihi[2] + 1), indexing='ij')
        q = ((X.astype(np.int64) * res + Y) * res + Z).ravel()
        q.sort()
        a = np.searchsorted(keys, q, 'left')
        b = np.searchsorted(keys, q, 'right')
        n = b - a
        tot = int(n.sum())
        if tot == 0:
            return None
        runs = np.repeat(np.cumsum(n) - n, n)
        idx = np.repeat(a, n) + (np.arange(tot, dtype=np.int64) - runs)
        return np.unique(tri_ids[idx])

    def _shade_hit(self, base, P, nrm, dirs, lights, rend, use_shadow, b_eps):
        """对命中点求着色（与直线路径同一套规则；阴影射线仍走直线，作近似）"""
        if rend == 0:
            return base.copy()
        if rend == 2:
            return (nrm * 0.5 + 0.5).astype(np.float32)
        shade = np.full(len(base), self.ambient, np.float32)
        for kind, lv, lb in lights:
            if kind == 'sun':
                L = np.broadcast_to(-lv, dirs.shape)
                dist = np.full(len(base), self._scene_r * 2.0, np.float32)
            else:
                dv = lv[None, :] - P
                dist = np.linalg.norm(dv, axis=1)
                L = dv / np.maximum(dist[:, None], 1e-9)
            ndl = np.einsum('ij,ij->i', nrm, L)
            if ndl.max() <= 0:
                continue
            ndl = np.clip(ndl, 0, None)
            if use_shadow:
                sh_org = P + nrm * (b_eps * 3.0) + L * b_eps
                t_sh = ray_tri(sh_org, L, self.tris)
                t_near = b_eps * 8.0
                t_far = (dist - 3.0 * b_eps)[:, None]
                occ = np.any((t_sh > t_near) & (t_sh < t_far), axis=1)
                ndl = np.where(occ, 0.0, ndl)
            atten = lb / (1.0 + 0.01 * dist ** 2) if kind == 'point' else lb
            shade += ndl * atten
        return base * shade[:, None]

    def _relativistic_tint(self, rgb, P, dirs, field):
        """多普勒 / 引力频移的亮度与色相修正"""
        g = self._gain(P, dirs, field)
        gv = np.clip(g, 0.35, 2.8)
        if getattr(field, 'intensity_shift', True):
            rgb = rgb * gv[:, None]
        sh = np.clip(np.log2(np.maximum(g, 1e-3)), -0.8, 0.8)
        r_mul = np.clip(1.0 - 0.30 * sh, 0.55, 1.40)
        b_mul = np.clip(1.0 + 0.30 * sh, 0.55, 1.40)
        rgb = rgb * np.stack([r_mul, np.ones_like(sh), b_mul],
                             axis=1).astype(np.float32)
        over = np.maximum(rgb - 0.8, 0.0)
        return rgb - over + over / (1.0 + over)     # 膝点压缩，只压过亮部分

    def _sky_rgb(self, dirs):
        sky = getattr(self.cam, 'sky', None)
        if sky is None:
            return np.broadcast_to(self.bg, dirs.shape).astype(np.float32)
        return np.asarray(sky(dirs), np.float32).reshape(-1, 3)

    def _render_lensed(self, ray_object=None):
        """广义弯曲光线渲染。

        与直线路径的区别只有一处：光线不再是直线，而是按
        force_field.bend_accel() 积分出来的曲线——黑洞看测地线，
        折射率场看程函方程，两者可以同时存在。

        终止条件（类比光线追踪的反弹次数上限）：
          * 命中场景三角面   → 着色后结束
          * 落入不可观测区域 → 判黑（视界 / 吸收体，物理上收不到信息）
          * 逃逸出场         → 采样 camera.sky 背景
          * 步数用尽         → 交给 camera.lens_exhaust 决定按黑还是按天空
        """
        cam = self.cam
        field = getattr(cam, 'field', None)
        W, H = cam.image_size
        img = np.empty((H, W, 3), np.float32)
        img[:] = self.bg

        lights = self._collect_lights(ray_object)
        rend = int(getattr(cam, 'rend', 0))
        use_shadow = self.shadow and rend == 1
        b_eps = max(1e-2, self._scene_r * 4e-3)

        # 积分参数
        step_scale = float(getattr(cam, 'bend_step', 0.05))
        max_steps = int(getattr(cam, 'bend_steps', 700))
        exhaust = str(getattr(cam, 'lens_exhaust', 'black')).lower()
        h_min = self._scene_r * 2e-3
        h_max = self._scene_r * 0.10

        # 逃逸半径：优先用场的全局设置
        esc_r = getattr(field, 'lens_escape', None)
        if esc_r is None:
            esc_r = self._scene_r * 16.0
        esc_r = float(esc_r)

        has_scene = self.tris is not None and len(self.tris) > 0
        if has_scene:
            sb_lo = self._bmin - b_eps * 4.0
            sb_hi = self._bmax + b_eps * 4.0

        # 后端坐标 (x,z,y) ⇄ turtle 坐标 (x,y,z)：这个交换是自己的逆
        T2B = np.array([0, 2, 1])

        ts = max(1, self.tile)
        nx = (W + ts - 1) // ts
        ny = (H + ts - 1) // ts
        total = nx * ny
        done = 0
        n_hit = n_dark = n_sky = n_exh = 0

        for y0 in range(0, H, ts):
            for x0 in range(0, W, ts):
                x1 = min(x0 + ts, W)
                y1 = min(y0 + ts, H)
                dirs = self._dirs(x0, x1, y0, y1)
                if getattr(field, 'aberration', False):
                    dirs = self._aberrate(dirs, field)

                N = len(dirs)
                col = np.zeros((N, 3), np.float32)
                P = np.broadcast_to(self.cam_pos, dirs.shape).astype(np.float64).copy()
                V = dirs.astype(np.float64).copy()
                act = np.arange(N)

                for _ in range(max_steps):
                    if act.size == 0:
                        break

                    # 自适应步长：到最近场中心越近、走得越细
                    try:
                        hint = field.step_hint(P[:, T2B])
                    except Exception:
                        hint = np.linalg.norm(P, axis=1)
                    h = np.clip(step_scale * np.asarray(hint, float), h_min, h_max)

                    # ---- RK4：一次求出所有场贡献的弯曲 ----
                    # 折射项依赖速度，所以中间步的速度也必须一起推进
                    def acc(PP, VV):
                        return np.asarray(
                            field.bend_accel(PP[:, T2B], VV[:, T2B]), float)[:, T2B]

                    k1r = V
                    k1v = acc(P, V)
                    k2r = V + 0.5 * h[:, None] * k1v
                    k2v = acc(P + 0.5 * h[:, None] * k1r, k2r)
                    k3r = V + 0.5 * h[:, None] * k2v
                    k3v = acc(P + 0.5 * h[:, None] * k2r, k3r)
                    k4r = V + h[:, None] * k3v
                    k4v = acc(P + h[:, None] * k3r, k4r)

                    Pn = P + (h / 6.0)[:, None] * (k1r + 2 * k2r + 2 * k3r + k4r)
                    Vn = V + (h / 6.0)[:, None] * (k1v + 2 * k2v + 2 * k3v + k4v)

                    fin = np.zeros(act.size, bool)

                    # ---- 线段 × 三角面（逐光线 AABB 粗筛）----
                    if has_scene:
                        lo_s = np.minimum(P, Pn)
                        hi_s = np.maximum(P, Pn)
                        near = (np.all(hi_s >= sb_lo, axis=1) &
                                np.all(lo_s <= sb_hi, axis=1))
                        if near.any():
                            jn = np.nonzero(near)[0]
                            cand = self._candidates_box(lo_s[jn].min(0),
                                                        hi_s[jn].max(0))
                            if cand is not None and len(cand):
                                seg = Pn[jn] - P[jn]
                                t = ray_tri(P[jn], seg, self.tris[cand])
                                tmin = t.min(1)
                                ok = (tmin > 1e-9) & (tmin < 1.0 - 1e-9)
                                if ok.any():
                                    k = np.nonzero(ok)[0]
                                    j = jn[k]
                                    tid = cand[t[k].argmin(1)]
                                    Phit = P[j] + tmin[k][:, None] * seg[k]
                                    nrm = self.nrm[tid]
                                    flip = np.einsum('ij,ij->i', nrm, -V[j]) < 0
                                    nrm = np.where(flip[:, None], -nrm, nrm)
                                    rgb = self._shade_hit(self.cols[tid], Phit, nrm,
                                                          V[j], lights, rend,
                                                          use_shadow, b_eps)
                                    if getattr(field, 'relativity', False):
                                        # _gain 内部把速度从 backend 换到 turtle，
                                        # 所以这里和直线路径一样传 backend 坐标
                                        rgb = self._relativistic_tint(
                                            rgb, Phit, V[j], field)
                                    col[act[j]] = rgb
                                    fin[j] = True
                                    n_hit += len(j)

                    # ---- 不可观测：视界 / 吸收体 ----
                    if getattr(field, 'absorb_black', True):
                        try:
                            dark = field.captured(Pn[:, T2B])
                        except Exception:
                            dark = np.zeros(act.size, bool)
                        dark = np.asarray(dark, bool) & (~fin)
                        if dark.any():
                            col[act[dark]] = 0.0
                            fin |= dark
                            n_dark += int(dark.sum())

                    # ---- 逃逸 ----
                    rn = np.linalg.norm(Pn, axis=1)
                    esc = (~fin) & (rn > esc_r)
                    if esc.any():
                        j = np.nonzero(esc)[0]
                        col[act[j]] = self._sky_rgb(Vn[j])
                        fin |= esc
                        n_sky += len(j)

                    keep = ~fin
                    if not keep.any():
                        break
                    act = act[keep]
                    P, V = Pn[keep], Vn[keep]

                # ---- 步数用尽：相当于「反弹次数上限」用完 ----
                if act.size:
                    if exhaust == 'sky':
                        col[act] = self._sky_rgb(V)
                    else:
                        col[act] = 0.0          # 默认：信息不足，按不可观测处理
                    n_exh += int(act.size)

                rgb = np.clip(col, 0.0, 1.0)
                if self.gamma != 1.0:
                    rgb = np.power(rgb, 1.0 / self.gamma)
                img[y0:y1, x0:x1] = rgb.reshape(y1 - y0, x1 - x0, 3)
                done += 1
                cam.bar(done, total)

        cam.lens_stats = dict(hit=n_hit, dark=n_dark, sky=n_sky, exhausted=n_exh,
                              max_steps=max_steps, exhaust=exhaust)
        return img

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
        if (has_field and getattr(field, 'bend_geometry', False)
                and getattr(field, 'has_lens', None) and field.has_lens()):
            return self._render_lensed(ray_object)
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
                        rgb = self._relativistic_tint(rgb, P, dirs, field)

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