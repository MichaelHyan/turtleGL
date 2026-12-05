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