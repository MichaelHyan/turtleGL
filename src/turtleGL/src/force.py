# -*- coding: utf-8 -*-
"""
turtleGL 力场模块 (force field)

提供：
    * 局部光速 / 等效折射率场     c(x) = c0 / n(x)
    * 光行时积分                  T = ∫ n ds / c0
    * 狭义相对论频移（多普勒 / 光行差 / 引力红移 / 表面亮度 g^3）

场可以叠加：球状、平面、线性梯度。
"""
import numpy as np


class force_field(object):
    """局部光速场。所有 add_* 返回 self，方便链式调用。"""

    def __init__(self, c0=1.0):
        self.c0 = float(c0)
        self.regions = []
        self.enabled = True

        # 相对论开关
        self.relativity = True
        self.doppler = True
        self.aberration = False
        self.gravity_shift = True
        self.intensity_shift = True

        # 光线步进参数（bend_geometry 时使用）
        self.step_min = 0.5
        self.step_max = 32.0
        self.max_steps = 64
        self.bend_geometry = False

        # ---- 广义弯曲开关 ----
        # refraction     折射率梯度弯曲（程函方程，对所有球/梯度/平面场生效）
        # absorb_black   落入视界或吸收体的光线判为不可观测（纯黑）
        # lens_escape    全局逃逸半径，None 时由渲染端按场景尺度决定
        self.refraction = True
        self.absorb_black = True
        self.lens_escape = None

    # ---------------- 场定义 ----------------
    def add_sphere(self, center, radius, n_in=1.0, k=1.0):
        self.regions.append(dict(
            kind='sphere',
            c=np.asarray(center, float),
            r=max(float(radius), 1e-9),
            n=float(n_in),
            k=float(k)))
        return self

    def add_plane(self, point, normal, n_in=1.0):
        nn = np.asarray(normal, float)
        nn = nn / (np.linalg.norm(nn) + 1e-12)
        self.regions.append(dict(
            kind='plane',
            p=np.asarray(point, float),
            nrm=nn,
            n=float(n_in)))
        return self

    def add_gradient(self, origin, direction, n0=1.0, dn=0.0):
        d = np.asarray(direction, float)
        d = d / (np.linalg.norm(d) + 1e-12)
        self.regions.append(dict(
            kind='grad',
            p=np.asarray(origin, float),
            dir=d,
            n0=float(n0),
            dn=float(dn)))
        return self

    def add_black_hole(self, center, mass, capture_radius=None,
                       escape_radius=None):
        """加入一个 Schwarzschild 黑洞区域（光线弯曲 + 视界俘获）。

        光线按零测地线积分
            d²r⃗/dλ² = -3 M h² r⃗ / r⁵ ,   h = |r⃗ × dr⃗/dλ|
        它与轨道方程 u'' + u = 3 M u² (u = 1/r) 等价，
        但不会在近径向光线上退化（u 方案在 φ 几乎不推进时会卡死）。

        center          黑洞中心（turtle 坐标）
        mass            M，几何单位
        capture_radius  俘获半径，默认 2M（史瓦西视界）
        escape_radius   可选，光线逃逸判定半径
        """
        M = max(float(mass), 1e-12)
        rc = 2.0 * M if capture_radius is None else float(capture_radius)
        self.regions.append(dict(
            kind='bh',
            c=np.asarray(center, float),
            m=M,
            rc=max(rc, 1e-12),
            esc=None if escape_radius is None else float(escape_radius)))
        return self

    def add_absorber(self, center, radius):
        """加入一个不透明吸收体：光线进入后不可观测，直接判黑。

        与黑洞视界等价处理，用来表达「这块区域里的东西看不到」——
        比如致密星核、深埋在介质里的物体。
        """
        self.regions.append(dict(
            kind='absorb',
            c=np.asarray(center, float),
            r=max(float(radius), 1e-12)))
        return self

    def clear(self):
        self.regions = []
        self.enabled = True
        return self

    def __len__(self):
        return len(self.regions)

    # ---------------- 场求值 ----------------
    def index(self, P):
        """折射率 n(x)，支持 (N,3) 或 (...,3)"""
        P = np.asarray(P, float)
        n = np.ones(P.shape[:-1], float)
        for r in self.regions:
            if r['kind'] == 'sphere':
                v = P - r['c']
                d = np.sqrt(np.einsum('...i,...i->...', v, v))
                w = np.exp(-r['k'] * (d / r['r']) ** 2)
                n = n * (1.0 + (r['n'] - 1.0) * w)
            elif r['kind'] == 'plane':
                s = np.einsum('...i,i->...', P - r['p'], r['nrm'])
                n = np.where(s > 0.0, n * r['n'], n)
            elif r['kind'] == 'grad':
                s = np.einsum('...i,i->...', P - r['p'], r['dir'])
                n = n * np.maximum(1e-3, r['n0'] + r['dn'] * s)
        return n

    def lens_regions(self):
        """所有黑洞区域（零测地线弯曲用）"""
        return [r for r in self.regions if r['kind'] == 'bh']

    def absorb_regions(self):
        """所有吸收体区域"""
        return [r for r in self.regions if r['kind'] == 'absorb']

    def refract_regions(self):
        """会贡献折射率的区域（平面阶跃不贡献梯度，但仍会改 n）"""
        return [r for r in self.regions
                if r['kind'] in ('sphere', 'plane', 'grad')]

    def has_lens(self):
        """是否存在任何需要弯曲光线的情况"""
        if self.lens_regions() or self.absorb_regions():
            return True
        return bool(self.refraction) and bool(
            [r for r in self.refract_regions() if r['kind'] != 'plane'])

    def captured(self, P):
        """P（turtle 坐标）是否落入不可观测区域：视界或吸收体"""
        P = np.asarray(P, float)
        out = np.zeros(P.shape[:-1], bool)
        for r in self.lens_regions():
            d = P - r['c']
            out |= np.einsum('...i,...i->...', d, d) < r['rc'] ** 2
        for r in self.absorb_regions():
            d = P - r['c']
            out |= np.einsum('...i,...i->...', d, d) < r['r'] ** 2
        return out

    def bend_accel(self, P, V):
        """统一的光线弯曲加速度（turtle 坐标，P/V 形状 (...,3)）。

        两项叠加，任何一种场都会被正确弯折：

        1) 黑洞零测地线
               a = -3 M h² r⃗ / r⁵ ,  h = |r⃗ × V⃗|
           等价于轨道方程 u'' + u = 3 M u²，但不会在近径向光线上退化。

        2) 折射率梯度（程函方程 / 光线方程）
               dv̂/ds = (∇n - (∇n·v̂) v̂) / n
           即光线总是朝折射率更大的方向弯——局部光速 c = c0/n 越慢，
           弯曲越强。这一项对球状、梯度、平面场统一生效。
        """
        P = np.asarray(P, float)
        V = np.asarray(V, float)
        A = np.zeros(P.shape, float)

        # ---- 1. 黑洞测地线项 ----
        for r in self.lens_regions():
            d = P - r['c']
            rr = np.sqrt(np.einsum('...i,...i->...', d, d)) + 1e-12
            hv = np.cross(d, V)
            h2 = np.einsum('...i,...i->...', hv, hv)
            A += (-3.0 * r['m'] * h2 / rr ** 5)[..., None] * d

        # ---- 2. 折射率梯度项 ----
        if self.refraction and self.regions:
            n = self.index(P)
            gn = self.grad_index(P)
            sp = np.linalg.norm(V, axis=-1, keepdims=True)
            vhat = V / np.maximum(sp, 1e-12)
            proj = np.einsum('...i,...i->...', gn, vhat)[..., None]
            A += (gn - proj * vhat) / np.maximum(n, 1e-9)[..., None] * (sp ** 2)

        return A

    def step_hint(self, P):
        """建议的积分步长尺度：到最近场中心的距离（用于自适应步长）"""
        P = np.asarray(P, float)
        d = np.full(P.shape[:-1], np.inf, float)
        for r in self.regions:
            c = r.get('c', r.get('p'))
            if c is None:
                continue
            dd = P - np.asarray(c, float)
            d = np.minimum(d, np.sqrt(np.einsum('...i,...i->...', dd, dd)))
        return d

    def photon_accel(self, P, V):
        """零测地线加速度，P / V 形状 (...,3)，返回同形状加速度。

        注意：turtleGL 光栅后端内部用 (x, z, y) 坐标系，
        传给本方法的点应与该坐标系一致。
        """
        P = np.asarray(P, float)
        V = np.asarray(V, float)
        A = np.zeros(P.shape, float)
        for r in self.lens_regions():
            d = P - r['c']
            rr = np.sqrt(np.einsum('...i,...i->...', d, d)) + 1e-12
            hv = np.cross(d, V)
            h2 = np.einsum('...i,...i->...', hv, hv)
            A += (-3.0 * r['m'] * h2 / rr ** 5)[..., None] * d
        return A

    def photon_accel_h(self, P, h2):
        """已知守恒量 h² 时的加速度（沿测地线 h 恒定，批量更快）"""
        P = np.asarray(P, float)
        h2 = np.asarray(h2, float)
        A = np.zeros(P.shape, float)
        for r in self.lens_regions():
            d = P - r['c']
            r5 = np.einsum('...i,...i->...', d, d) ** 2.5 + 1e-18
            A += (-3.0 * r['m'] * h2 / r5)[..., None] * d
        return A

    def captured(self, P):
        """点是否落在任一黑洞的俘获半径内"""
        P = np.asarray(P, float)
        out = np.zeros(P.shape[:-1], bool)
        for r in self.lens_regions():
            d = P - r['c']
            out |= np.einsum('...i,...i->...', d, d) < r['rc'] ** 2
        return out

    def speed(self, P):
        """局部光速 c(x)"""
        return self.c0 / np.maximum(self.index(P), 1e-6)

    def grad_index(self, P):
        """解析梯度，平面场贡献 0"""
        P = np.asarray(P, float)
        g = np.zeros(P.shape, float)
        for r in self.regions:
            if r['kind'] == 'sphere':
                v = P - r['c']
                d = np.sqrt(np.einsum('...i,...i->...', v, v)) + 1e-12
                w = np.exp(-r['k'] * (d / r['r']) ** 2)
                dw = w * (-2.0 * r['k'] * d / (r['r'] ** 2))
                g += ((r['n'] - 1.0) * dw)[..., None] * (v / d[..., None])
            elif r['kind'] == 'grad':
                g += r['dn'] * r['dir']
        return g

    # ---------------- 光行时 ----------------
    def travel_time(self, p0, p1, samples=12):
        """沿直线段的传播时间 T = ∫ n ds / c0"""
        p0 = np.asarray(p0, float)
        p1 = np.asarray(p1, float)
        if p0.ndim == 1:
            p0 = p0[None, :]
        if p1.ndim == 1:
            p1 = p1[None, :]
        t = np.linspace(0.0, 1.0, samples + 1)
        seg = p1 - p0
        pts = p0[:, None, :] + seg[:, None, :] * t[None, :, None]
        nbar = self.index(pts).mean(axis=-1)
        return np.linalg.norm(seg, axis=-1) * nbar / max(self.c0, 1e-12)

    # ---------------- 频移 ----------------
    def shift(self, n_obs, n_emit, beta=None, cos_theta=None):
        """返回频率比 g = f_obs / f_emit"""
        n_obs = np.asarray(n_obs, float)
        n_emit = np.asarray(n_emit, float)
        shape = np.broadcast(n_obs, n_emit).shape
        g = np.ones(shape, float)
        if self.gravity_shift:
            g = g * (n_obs / np.maximum(n_emit, 1e-9))
        if self.doppler and beta is not None:
            b = np.asarray(beta, float)
            bmag = np.linalg.norm(b) if b.ndim == 0 else np.linalg.norm(b, axis=-1)
            bmag = np.clip(bmag, 0.0, 0.999)
            gam = 1.0 / np.sqrt(1.0 - bmag ** 2)
            ct = np.clip(cos_theta, -1.0, 1.0) if cos_theta is not None else 0.0
            g = g / (gam * (1.0 - ct * bmag))
        if shape == ():
            return float(g)
        return g