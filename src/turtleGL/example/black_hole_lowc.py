# -*- coding: utf-8 -*-
"""
低光速黑洞效果图
================
用 turtleGL 的 camera（画布 / 焦距 / 出图）和 force_field（局部光速场
c(x) = c0 / n(x)、引力频移 g = n_obs / n_emit、多普勒、表面亮度 g^3），
再配一段 Schwarzschild 光子测地线的反向追踪，画出：

  * 黑洞阴影：临界碰撞参数 b_c = 3√3 M ≈ 5.196 M
  * 被引力透镜抬起的吸积盘远端 → 阴影上方的次级像
  * 低光速区：越靠近视界 n 越大、光速越慢，辐射被强烈红移
  * 盘物质开普勒运动的多普勒：迎向侧蓝移变亮，背离侧红移变暗

为什么自己写测地线：
    库里 force_field 的 bend_geometry 目前只有属性、尚未接入光线弯曲，
    raster.tracer 走的是直线求交。所以弯曲部分在这里积分：
        d²r⃗/dλ² = -3 M h² r⃗ / r⁵ ,   h = |r⃗ × dr⃗/dλ|
    它与轨道方程 u'' + u = 3 M u²（u = 1/r）等价，
    但不会在近径向光线上退化。
    频移 / 亮度仍交给 force_field.index() 与 force_field.shift()。

运行： python black_hole_lowc.py
输出： black_hole_lowc.png
"""
import os
import time
import numpy as np
import cv2
import turtleGL

# ---------------------------------------------------------------- 可调参数
SCALE = float(os.environ.get('BH_SCALE', '1.0'))     # 1.0 出全图，0.35 快速预览
OUT   = os.environ.get('BH_OUT', 'black_hole_lowc.png')

M      = 1.0                 # 黑洞质量（自然单位，G = c0 = 1）
R_IN   = 6.0 * M             # 盘内缘 = ISCO
R_OUT  = 14.0 * M            # 盘外缘
R_CAM  = 30.0 * M            # 相机到黑洞距离
INC    = np.deg2rad(75.0)    # 与盘法线夹角：15° 俯角，接近侧视
AZ     = np.deg2rad(35.0)    # 方位角

W, H   = int(round(720 * SCALE)), int(round(540 * SCALE))
FOCAL  = 520.0 * SCALE

CAP_R  = 2.05 * M            # 视界附近的俘获半径
ESC_R  = 90.0 * M            # 逃逸半径（超过即采样星空）
MAX_STEP = 1400

t_start = time.time()

# ---------------------------------------------------------------- 相机
camera = turtleGL.camera('turtleGL black hole - low speed of light')
camera.camera_position = [R_CAM * np.sin(INC) * np.cos(AZ),
                          R_CAM * np.sin(INC) * np.sin(AZ),
                          R_CAM * np.cos(INC)]
camera.to_target([0.0, 0.0, 0.0])
camera.camera_focal = FOCAL
camera.type = 1
camera.rend = 1
camera.image_size = [W, H]
camera.grating_size = [W, H]
camera.ambient = 0.02
camera.create_image('#000000')

# ---------------------------------------------------------------- 低光速场
# n(r) = 1 + (n_in - 1) * exp(-k (r/radius)^2)
# 视界附近 n → n_in（光速 c0/n 很慢），远处回到 1（真空光速）
ff = turtleGL.force_field(c0=1.0)
ff.add_sphere([0.0, 0.0, 0.0], 26.0, n_in=1.42, k=1.10)
ff.relativity      = True    # 相对论总开关
ff.doppler         = True    # 开普勒运动的多普勒
ff.gravity_shift   = True    # g = n_obs / n_emit
ff.intensity_shift = True    # 表面亮度 ~ g^3

# ---------------------------------------------------------------- 相机射线
cam = np.asarray(camera.camera_position, np.float64)
r0 = float(np.linalg.norm(cam))
fwd = -cam / r0
upw = np.array([0.0, 0.0, 1.0])
right = np.cross(fwd, upw)
right /= max(float(np.linalg.norm(right)), 1e-9)
upv = np.cross(right, fwd)

xs = np.arange(W) + 0.5 - 0.5 * W
ys = 0.5 * H - np.arange(H) - 0.5
Xg, Yg = np.meshgrid(xs, ys)
dirs = (fwd[None, :] * FOCAL
        + right[None, :] * Xg.reshape(-1, 1)
        + upv[None, :] * Yg.reshape(-1, 1))
dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
N = dirs.shape[0]

# ---------------------------------------------------------------- 星空
def make_sky(Wt=1024, Ht=512, seed=2024):
    rng = np.random.default_rng(seed)
    v = np.linspace(0.0, 1.0, Ht).reshape(Ht, 1)
    sky = np.zeros((Ht, Wt, 3), np.float32)
    sky[..., 0] = 0.006 + 0.010 * (1.0 - v)
    sky[..., 1] = 0.007 + 0.013 * (1.0 - v)
    sky[..., 2] = 0.016 + 0.030 * (1.0 - v)

    nw, nh = 96, 48
    lay = [(rng.random((nh, nw)) ** 3).astype(np.float32) for _ in range(3)]
    neb = (lay[0][..., None] * np.array([0.60, 0.26, 0.95], np.float32)
           + lay[1][..., None] * np.array([0.16, 0.42, 0.95], np.float32)
           + lay[2][..., None] * np.array([0.95, 0.62, 0.32], np.float32))
    neb = cv2.resize(neb, (Wt, Ht), interpolation=cv2.INTER_CUBIC)
    sky += np.clip(neb, 0.0, 1.0) * 0.055

    ns = 3000
    su = rng.uniform(0, Wt, ns)
    sv = rng.uniform(0, Ht, ns)
    sb = (rng.power(0.60, ns) * 1.3).astype(np.float32)
    tint = rng.normal(1.0, 0.12, (ns, 1)).astype(np.float32)
    ci = np.clip(su.astype(int), 0, Wt - 1)
    ri = np.clip(sv.astype(int), 0, Ht - 1)
    col = np.clip(sb[:, None] * tint, 0.0, 1.0) * np.array([1.0, 0.97, 0.92], np.float32)
    for dx, dy, wgt in [(0, 0, 1.0), (1, 0, 0.30), (-1, 0, 0.30),
                        (0, 1, 0.30), (0, -1, 0.30)]:
        np.add.at(sky, (np.clip(ri + dy, 0, Ht - 1), np.mod(ci + dx, Wt)), col * wgt)
    return np.clip(sky * 0.55, 0.0, 1.0)


SKY = make_sky()
SKY_H, SKY_W = SKY.shape[:2]


def sample_sky(d):
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    lon = np.arctan2(d[:, 1], d[:, 0])
    lat = np.arcsin(np.clip(d[:, 2], -1.0, 1.0))
    fx = (lon / (2.0 * np.pi) + 0.5) * SKY_W
    fy = (0.5 - lat / np.pi) * SKY_H
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = (fx - x0)[:, None].astype(np.float32)
    ty = (fy - y0)[:, None].astype(np.float32)
    xa, xb = np.mod(x0, SKY_W), np.mod(x0 + 1, SKY_W)
    ya, yb = np.clip(y0, 0, SKY_H - 1), np.clip(y0 + 1, 0, SKY_H - 1)
    c0 = SKY[ya, xa] * (1 - tx) + SKY[ya, xb] * tx
    c1 = SKY[yb, xa] * (1 - tx) + SKY[yb, xb] * tx
    return (c0 * (1 - ty) + c1 * ty).astype(np.float32)


def blackbody(T):
    """Tanner Helland 黑体近似，T 单位 K，输出 0-1 RGB"""
    T = np.clip(np.asarray(T, np.float64), 1000.0, 40000.0)
    t = T / 100.0
    r = np.where(t <= 66, 255.0,
                 329.698727446 * np.power(np.maximum(t - 60.0, 1e-3), -0.1332047592))
    g = np.where(t <= 66,
                 99.4708025861 * np.log(t) - 161.1195681661,
                 288.1221695283 * np.power(np.maximum(t - 60.0, 1e-3), -0.0755148492))
    b = np.where(t >= 66, 255.0,
                 np.where(t <= 19, 0.0,
                          138.5177312231 * np.log(np.maximum(t - 10.0, 1e-3)) - 305.0447927307))
    return (np.clip(np.stack([r, g, b], axis=1), 0.0, 255.0) / 255.0).astype(np.float32)


# ---------------------------------------------------------------- 测地线积分
def accel(P_, h2_):
    """a = -3 M h² r⃗ / r⁵（Schwarzschild 零测地线，单位 M=1）"""
    r = np.linalg.norm(P_, axis=1)
    return (-3.0 * M * h2_ / r ** 5)[:, None] * P_


P = np.broadcast_to(cam, (N, 3)).astype(np.float64).copy()
V = dirs.astype(np.float64).copy()
_hv = np.cross(P, V)
h2 = np.einsum('ij,ij->i', _hv, _hv)

rgb   = np.zeros((N, 3), np.float32)
skyd  = np.zeros((N, 3), np.float32)
state = np.zeros(N, np.int8)      # 0 未定 / 1 盘面 / 2 俘获 / 3 星空

act = np.arange(N)
n_disk = 0
t_geo = time.time()

for step in range(MAX_STEP):
    if act.size == 0:
        break

    r_now = np.linalg.norm(P, axis=1)
    h = np.clip(0.05 * r_now, 0.02, 1.2)

    k1v = accel(P, h2);                    k1r = V
    k2v = accel(P + 0.5 * h[:, None] * k1r, h2); k2r = V + 0.5 * h[:, None] * k1v
    k3v = accel(P + 0.5 * h[:, None] * k2r, h2); k3r = V + 0.5 * h[:, None] * k2v
    k4v = accel(P + h[:, None] * k3r, h2);       k4r = V + h[:, None] * k3v

    Pn = P + (h / 6.0)[:, None] * (k1r + 2 * k2r + 2 * k3r + k4r)
    Vn = V + (h / 6.0)[:, None] * (k1v + 2 * k2v + 2 * k3v + k4v)

    # ---------- 与赤道盘 z = 0 求交 ----------
    z0 = P[:, 2]
    z1 = Pn[:, 2]
    cross = ((z0 > 0.0) & (z1 <= 0.0)) | ((z0 < 0.0) & (z1 >= 0.0))

    alive = np.ones(act.size, bool)

    if cross.any():
        ci_ = np.nonzero(cross)[0]
        f = np.clip(z0[ci_] / (z0[ci_] - z1[ci_]), 0.0, 1.0)
        Pc = P[ci_] + f[:, None] * (Pn[ci_] - P[ci_])
        rc = np.linalg.norm(Pc, axis=1)

        in_disk = (rc >= R_IN) & (rc <= R_OUT)
        if in_disk.any():
            j = ci_[in_disk]
            Pj = Pc[in_disk]
            rj = np.maximum(rc[in_disk], 1e-6)

            # 盘物质：开普勒圆轨道，从 +z 看逆时针
            rho = np.maximum(np.hypot(Pj[:, 0], Pj[:, 1]), 1e-9)
            vdir = np.stack([-Pj[:, 1] / rho, Pj[:, 0] / rho,
                             np.zeros_like(rho)], axis=1)
            beta = np.minimum(np.sqrt(M / rj), 0.80)

            # 实际光子方向 = -V（反向追踪），观测方向 = -V̂
            vhat = V[j] / np.maximum(np.linalg.norm(V[j], axis=1, keepdims=True), 1e-12)
            nobs = -vhat
            ct = np.einsum('ij,ij->i', vdir, nobs)

            n_emit = np.asarray(ff.index(Pj), np.float64).reshape(-1)
            g = np.asarray(ff.shift(1.0, n_emit, vdir * beta[:, None], ct),
                           np.float64).reshape(-1)
            g = np.clip(g, 0.05, 6.0)

            # 发射温度：内缘 9000 K，向外按 r^-3/4 递减
            T_emit = 13000.0 * np.power(R_IN / rj, 1.60)
            col = blackbody(T_emit * g)

            # 表面亮度：r^-2.5 递减 × 相对论增亮 g^3
            # 盘面亮度：径向衰减 × 相对论增亮（g³），再整体归一化到可曝光的量级
            bright = np.power(R_IN / rj, 2.2) * np.power(np.clip(g, 0.10, 4.0), 3.0)
            rgb[act[j]] = col * (bright * 4.2)[:, None]
            state[act[j]] = 1
            n_disk += int(in_disk.sum())
            alive[ci_[in_disk]] = False

    # ---------- 俘获 / 逃逸 ----------
    rn = np.linalg.norm(Pn, axis=1)
    cap = alive & (rn < CAP_R)
    esc = alive & (~cap) & (rn > ESC_R)

    if cap.any():
        j = np.nonzero(cap)[0]
        state[act[j]] = 2                       # 视界内：纯黑
        alive[j] = False

    if esc.any():
        j = np.nonzero(esc)[0]
        skyd[act[j]] = Vn[j]
        state[act[j]] = 3
        alive[j] = False

    if not alive.any():
        break

    act = act[alive]
    P, V, h2 = Pn[alive], Vn[alive], h2[alive]

    if step % 60 == 0:
        print('  step %4d  active %6d  %.1fs' % (step, act.size, time.time() - t_geo))

print('测地线完成 %.1fs，盘面命中 %d 像素，俘获 %d，星空 %d'
      % (time.time() - t_geo, n_disk, int((state == 2).sum()), int((state == 3).sum())))

# ---------------------------------------------------------------- 合成
sp = state == 3
if sp.any():
    rgb[sp] = sample_sky(skyd[sp])

img = rgb.reshape(H, W, 3).astype(np.float32)

# 光子环柔光：只对亮部做高斯溢出
hi = np.clip(img - 0.92, 0.0, None)
img = img + 0.30 * cv2.GaussianBlur(hi, (0, 0), max(1.0, 3.5 * SCALE))

# 轻微提饱和，找回被曝光压平的色相
_lum = img.mean(axis=2, keepdims=True)
img = np.clip(_lum + (img - _lum) * 1.55, 0.0, None)

# 曝光压缩 + 轻微 gamma
img = 1.0 - np.exp(-0.95 * np.clip(img, 0.0, None))
img = np.power(np.clip(img, 0.0, 1.0), 1.0 / 1.08)

camera.image = (img[:, :, ::-1] * 255.0).astype(np.uint8)
camera.imwrite(OUT)

b_shadow = 3.0 * np.sqrt(3.0) * M
print('阴影半径 b_c = %.3f M, 屏上约 %.0f px'
      % (b_shadow, FOCAL * b_shadow / R_CAM))
print('saved %s  总耗时 %.1fs' % (OUT, time.time() - t_start))