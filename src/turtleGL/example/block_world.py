# -*- coding: utf-8 -*-
"""
Block World Flyer - 方块地形漫游
=================================
基于 turtleGL「光栅」后端（反向光线追踪）的类 Minecraft 方块地形自由飞行 demo。

玩法
----
六自由度自由飞行，不破坏、不放置方块：

    W / S          前进 / 后退
    A / D          左右平移
    Space / Shift  上升 / 下降
    方向键          转头（左右 yaw / 上下 pitch）
    Z / X          调节光速 c（不是你的速度，是宇宙常数）
    R              复位视角
    Esc            退出

光速调节
--------
你的巡航速度 v 固定，c 越小 -> β = v/c 越大 -> 相对论效应越明显：

    * 多普勒频移：前向蓝移、后向红移
    * 相对论光行差：画面向前方汇聚
    * 表面亮度 ∝ g

全部由 turtleGL.force_field 的相对论着色实现。

坐标约定
--------
turtleGL 中 x/y 是水平面，**z 轴朝上**。光栅内部把 (x,y,z) 重排成 (x,z,y)，
所以本文件所有几何都直接按 turtle 的 x/y/z 写。

性能策略（实测数据驱动）
------------------------
光栅是逐像素反向光线追踪，帧开销 ≈ 像素数 × 三角面数。地形网格化是关键：

  1. **顶面二维矩形贪心合并**：等高矩形合成一个四边形
  2. **墙面沿扫描线合并**：同一方向、连续且落差相同的墙合成一个大四边形
  3. **分块 + 视锥剔除**：每帧只提交相机附近的区块
  4. **低位渲染 + 最近邻放大**（112x84 -> 560x420），像素颗粒契合方块风
  5. `rend=0` 材质预览 + 明暗烘焙进顶点色，逐帧零光照开销
"""
import math
import os
import sys
import time

import numpy as np


def _bootstrap():
    """优先用仓库内的 turtleGL 源码，避免误用 site-packages 里的旧版本"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        for rel in ('turtleGL', os.path.join('src', 'turtleGL')):
            pkg = os.path.join(d, rel)
            if os.path.isfile(os.path.join(pkg, '__init__.py')):
                parent = os.path.dirname(pkg)
                if parent not in sys.path:
                    sys.path.insert(0, parent)
                return
        d = os.path.dirname(d)


_bootstrap()
import turtleGL                                   # noqa: E402


# ---------------------------------------------------------------- 地形参数
N = 16                     # 地形边长（格）—— 面数只由它决定
CHUNK = 4                  # 分块边长（格），4x4 = 16 区块
S = 150.0                  # 单格水平尺寸（放大方块 = 世界变辽阔，面数不变）
LH = 66.0                  # 单层高度
H_MAX = 3                  # 最大层数（层数少 -> 地势平缓 -> 合并效率高）

# ---------------------------------------------------------------- 渲染参数
RENDER_W, RENDER_H = 112, 84      # 光栅内部渲染分辨率（帧率主开关）
UPSCALE = 5                       # 放大倍率 -> 画布 560x420
TILE = 24                         # 光栅分块边长
FOCAL = 104.0                     # 焦距：112 宽下约 60° 水平视角

# ---------------------------------------------------------------- 运动参数
V_CRUISE = 165.0           # 巡航速度（固定不变）
LOOK_SPEED = 1.45          # 转头角速度（弧度/秒）
PITCH_LIMIT = 1.35         # 俯仰限位（约 ±77°）

# ---------------------------------------------------------------- 光速
C_DEFAULT = 4200.0         # 默认光速（β ≈ 0.38，可见光行差）
C_MIN = 174.0              # 光速下限（β ≈ 0.95，光行差拉满）
C_MAX = 4200.0             # 光速上限（β ≈ 0.04，几乎无效应）
C_STEP = 1.15              # Z / X 每次调节的倍率

VIEW_DIST = 4200.0         # 区块剔除距离（世界放大了，剔除距离同步放大）

# ---------------------------------------------------------------- 调色板
# 0 水面 / 1 沙滩 / 2 草地 / 3 高地
TOP_COLORS = ['#2E7FA8', '#D9C97A', '#4E9A46', '#7DA85A']
SIDE_COLORS = ['#24527C', '#B9A66B', '#6E4B2A', '#6E4B2A']

# 天空渐变（BGR）
SKY_TOP = (222, 150, 82)
SKY_BOT = (240, 214, 178)


# ---------------------------------------------------------------- 颜色工具
def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _hex_rgb(c):
    c = str(c).lstrip('#')
    return [int(c[i:i + 2], 16) for i in (0, 2, 4)]


def _rgb_hex(rgb):
    return '#%02X%02X%02X' % tuple(int(_clamp(round(v), 0, 255)) for v in rgb)


def shade(color, k):
    return _rgb_hex([v * k for v in _hex_rgb(color)])


TOP_C = list(TOP_COLORS)
SIDE_C = [shade(c, 0.62) for c in SIDE_COLORS]


# ---------------------------------------------------------------- 地形生成
def make_heights(n=N):
    """高度图：低频正弦叠加 + 几个高斯山包，层数少、地势平缓"""
    i = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    h = (np.sin(i * 0.44) * 1.00 + np.cos(j * 0.39) * 0.95
         + np.sin((i + j) * 0.22) * 0.70)
    for ci, cj, r, amp in ((n * 0.28, n * 0.72, n * 0.20, 1.8),
                           (n * 0.72, n * 0.30, n * 0.24, 1.9),
                           (n * 0.50, n * 0.52, n * 0.13, 0.8)):
        d2 = (i - ci) ** 2 + (j - cj) ** 2
        h = h + amp * np.exp(-d2 / (r * r))
    h = (h + 1.9) * 0.95
    return np.clip(np.round(h), 0, H_MAX).astype(np.int32)


def greedy_top(hm):
    """顶面二维矩形贪心：先沿 i 扩宽，再整行沿 j 扩深。等高矩形合并成一个四边形。"""
    n = hm.shape[0]
    vis = np.zeros((n, n), bool)
    quads = []
    for j in range(n):
        for i in range(n):
            if vis[i, j]:
                continue
            h = int(hm[i, j])
            w = 1
            while i + w < n and not vis[i + w, j] and int(hm[i + w, j]) == h:
                w += 1
            d = 1
            while j + d < n:
                ok = True
                for k in range(w):
                    if vis[i + k, j + d] or int(hm[i + k, j + d]) != h:
                        ok = False
                        break
                if not ok:
                    break
                d += 1
            vis[i:i + w, j:j + d] = True
            quads.append((i, j, w, d, h))
    return quads


def _runs_along_i(hm, n, j, sign):
    """固定 j，沿 i 扫描，合并连续且 (h, nh) 相同的墙段。sign=-1 -> 朝 -y"""
    nj = j + sign
    out = []
    start = key = None
    for i in range(n):
        h = int(hm[i, j])
        nh = int(hm[i, nj]) if 0 <= nj < n else 0
        k = (h, nh)
        if nh < h:
            if start is not None and key == k:
                continue
            if start is not None:
                out.append((start, i - 1, key[0], key[1]))
            start, key = i, k
        else:
            if start is not None:
                out.append((start, i - 1, key[0], key[1]))
                start = key = None
    if start is not None:
        out.append((start, n - 1, key[0], key[1]))
    return out


def _runs_along_j(hm, n, i, sign):
    """固定 i，沿 j 扫描，合并连续且 (h, nh) 相同的墙段。sign=-1 -> 朝 -x"""
    ni = i + sign
    out = []
    start = key = None
    for j in range(n):
        h = int(hm[i, j])
        nh = int(hm[ni, j]) if 0 <= ni < n else 0
        k = (h, nh)
        if nh < h:
            if start is not None and key == k:
                continue
            if start is not None:
                out.append((start, j - 1, key[0], key[1]))
            start, key = j, k
        else:
            if start is not None:
                out.append((start, j - 1, key[0], key[1]))
                start = key = None
    if start is not None:
        out.append((start, n - 1, key[0], key[1]))
    return out


class Chunk(object):
    """一个地形区块：面数据 + 包围球，供视锥剔除使用"""
    __slots__ = ('faces', 'cx', 'cy', 'cz', 'rad', 'ntris')

    def __init__(self, faces, cx, cy, cz, rad):
        self.faces = faces
        self.cx, self.cy, self.cz = cx, cy, cz
        self.rad = rad
        self.ntris = sum(max(len(f[0]) - 2, 1) for f in faces)


def build_world(hm):
    """全图网格化（顶面贪心 + 墙面合并），再按面中心分配到区块"""
    n = hm.shape[0]
    half = n * S * 0.5
    nc = (n + CHUNK - 1) // CHUNK
    buckets = {(a, b): [] for a in range(nc) for b in range(nc)}

    def add(face):
        pts = face[0]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        a = min(max(int((cx + half) / (CHUNK * S)), 0), nc - 1)
        b = min(max(int((cy + half) / (CHUNK * S)), 0), nc - 1)
        buckets[(a, b)].append(face)

    # ---- 顶面
    for i, j, w, d, h in greedy_top(hm):
        xa, xb = i * S - half, (i + w) * S - half
        ya, yb = j * S - half, (j + d) * S - half
        z = h * LH
        add([[[xa, ya, z], [xb, ya, z], [xb, yb, z], [xa, yb, z]], TOP_C[h]])

    # ---- y 方向墙（固定 j，沿 i 合并）
    for j in range(n):
        for sign in (-1, 1):
            for i0, i1, h, nh in _runs_along_i(hm, n, j, sign):
                xa, xb = i0 * S - half, (i1 + 1) * S - half
                yy = j * S - half if sign < 0 else (j + 1) * S - half
                z0, z1 = nh * LH, h * LH
                add([[[xa, yy, z0], [xb, yy, z0], [xb, yy, z1], [xa, yy, z1]],
                     SIDE_C[h]])

    # ---- x 方向墙（固定 i，沿 j 合并）
    for i in range(n):
        for sign in (-1, 1):
            for j0, j1, h, nh in _runs_along_j(hm, n, i, sign):
                ya, yb = j0 * S - half, (j1 + 1) * S - half
                xx = i * S - half if sign < 0 else (i + 1) * S - half
                z0, z1 = nh * LH, h * LH
                add([[[xx, ya, z0], [xx, yb, z0], [xx, yb, z1], [xx, ya, z1]],
                     SIDE_C[h]])

    chunks = []
    for (a, b), faces in buckets.items():
        if not faces:
            continue
        cx = (a + 0.5) * CHUNK * S - half
        cy = (b + 0.5) * CHUNK * S - half
        cz = H_MAX * LH * 0.5
        rad = math.sqrt((CHUNK * S * 0.5) ** 2 * 2.0
                        + (H_MAX * LH * 0.5) ** 2) * 1.2
        chunks.append(Chunk(faces, cx, cy, cz, rad))
    return chunks


# ---------------------------------------------------------------- 背景合成
def paint_sky(img_bgr, beta):
    """把纯白（未命中）像素换成天空渐变，并按 β 做整体多普勒色调"""
    mask = np.all(img_bgr >= 253, axis=2)
    if not mask.any():
        return img_bgr
    h, w = img_bgr.shape[:2]
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    grad = (np.array(SKY_TOP, np.float32)
            + (np.array(SKY_BOT, np.float32) - np.array(SKY_TOP, np.float32))
            * (t ** 1.6))
    b = float(min(max(beta, 0.0), 0.95))
    grad = grad * np.array([1.0 + 0.55 * b, 1.0 - 0.05 * b, 1.0 - 0.40 * b],
                           np.float32)
    grad = np.clip(grad, 0.0, 255.0)
    img_bgr[mask] = np.broadcast_to(grad, (h, w, 3)).copy()[mask]
    return img_bgr


# ---------------------------------------------------------------- 游戏主体
class Game(object):
    def __init__(self):
        import turtle
        import cv2
        self.turtle = turtle
        self.cv2 = cv2

        turtle.Screen().setup(RENDER_W * UPSCALE + 40,
                              RENDER_H * UPSCALE + 40)
        turtle.Screen().bgcolor('#0B1026')
        turtle.title('Block World Flyer - 方块地形漫游')
        turtle.hideturtle()
        turtle.penup()
        turtle.tracer(0)

        # ---- 地形
        self.hm = make_heights()
        self.chunks = build_world(self.hm)
        self.total_tris = sum(c.ntris for c in self.chunks)

        # ---- 相机
        self.cam = turtleGL.camera('Block World Flyer')
        self.cam.image_size = [RENDER_W, RENDER_H]
        self.cam.grating_size = [RENDER_W, RENDER_H]
        self.cam.camera_focal = FOCAL
        self.cam.type = 1
        self.cam.rend = 0            # 材质预览：明暗已烘焙，逐帧零光照开销
        self.cam.tile = TILE
        self.cam.ambient = 0.25
        self.cam.gamma = 1.0

        # ---- 光速 / 相对论场
        self.ff = turtleGL.force_field(c0=C_DEFAULT)
        self.ff.relativity = True
        self.ff.doppler = True
        self.ff.aberration = True
        self.ff.gravity_shift = True
        self.ff.intensity_shift = True
        self.c = C_DEFAULT

        self.ray = turtleGL.ray()
        self.ray.add_sunlight([-0.5, -0.6, -1.0], 1.0)   # rend=0 不参与

        # ---- 运行时
        self.running = True
        self.fps = 0.0
        self.beta = 0.0
        self.gamma_v = 1.0
        self.vis_chunks = 0
        self.vis_tris = 0
        self.keys = {k: False for k in
                     ('w', 's', 'a', 'd', 'up', 'down', 'left', 'right',
                      'rise', 'fall')}
        self._bind_keys()
        self.reset()

    # ---------------- 输入 ----------------
    def _bind_keys(self):
        t = self.turtle

        def binder(name, val):
            def _h():
                self.keys[name] = val
            return _h

        pairs = (('w', 'w'), ('w', 'W'), ('s', 's'), ('s', 'S'),
                 ('a', 'a'), ('a', 'A'), ('d', 'd'), ('d', 'D'),
                 ('up', 'Up'), ('down', 'Down'),
                 ('left', 'Left'), ('right', 'Right'),
                 ('rise', 'space'), ('fall', 'Shift_L'), ('fall', 'Shift_R'))
        for name, kn in pairs:
            t.onkeypress(binder(name, True), kn)
            t.onkeyrelease(binder(name, False), kn)

        t.onkey(lambda: self._change_c(1.0 / C_STEP), 'z')
        t.onkey(lambda: self._change_c(1.0 / C_STEP), 'Z')
        t.onkey(lambda: self._change_c(C_STEP), 'x')
        t.onkey(lambda: self._change_c(C_STEP), 'X')
        t.onkey(self.reset, 'r')
        t.onkey(self.reset, 'R')
        t.onkey(self.quit, 'Escape')
        t.listen()

    def _change_c(self, mul):
        """光速调节：c 越小 β 越大，相对论效应越明显"""
        self.c = _clamp(self.c * mul, C_MIN, C_MAX)
        self.ff.c0 = self.c

    def quit(self):
        self.running = False

    # ---------------- 状态 ----------------
    def reset(self):
        half = N * S * 0.5
        self.pos = [0.0, -half - S * 4.0, H_MAX * LH + S * 4.0]
        self.yaw = 0.0                 # 0 = 朝 +y
        self.pitch = -0.12             # 略微俯视
        self.vel = [0.0, 0.0, 0.0]
        self.dir = [0.0, 1.0, 0.0]
        self.last = time.perf_counter()
        self._update_dir()

    def _update_dir(self):
        cp = math.cos(self.pitch)
        self.dir = [math.sin(self.yaw) * cp,
                    math.cos(self.yaw) * cp,
                    math.sin(self.pitch)]

    # ---------------- 逻辑 ----------------
    def update(self, dt):
        dt = min(dt, 0.05)

        # 转头
        dy = (1 if self.keys['right'] else 0) - (1 if self.keys['left'] else 0)
        dp = (1 if self.keys['up'] else 0) - (1 if self.keys['down'] else 0)
        if dy or dp:
            self.yaw += dy * LOOK_SPEED * dt
            self.pitch = _clamp(self.pitch + dp * LOOK_SPEED * dt,
                                -PITCH_LIMIT, PITCH_LIMIT)
            self._update_dir()

        # 六自由度位移
        fw = (1 if self.keys['w'] else 0) - (1 if self.keys['s'] else 0)
        st = (1 if self.keys['d'] else 0) - (1 if self.keys['a'] else 0)
        uz = (1 if self.keys['rise'] else 0) - (1 if self.keys['fall'] else 0)

        vx = vy = vz = 0.0
        if fw:
            vx += self.dir[0] * fw
            vy += self.dir[1] * fw
            vz += self.dir[2] * fw
        if st:
            # 右向量 = 目标方向绕 z 轴转 -90°
            vx += math.cos(self.yaw) * st
            vy += -math.sin(self.yaw) * st
        vz += uz

        ln = math.sqrt(vx * vx + vy * vy + vz * vz)
        if ln > 1e-9:
            k = V_CRUISE / ln
            self.vel = [vx * k, vy * k, vz * k]
        else:
            self.vel = [0.0, 0.0, 0.0]

        for i in range(3):
            self.pos[i] += self.vel[i] * dt

        lim = N * S * 0.5 + S * 6.0
        for i in (0, 1):
            if self.pos[i] > lim:
                self.pos[i] -= 2.0 * lim
            elif self.pos[i] < -lim:
                self.pos[i] += 2.0 * lim
        self.pos[2] = _clamp(self.pos[2], -S * 2.0,
                            H_MAX * LH + S * 10.0)

        # β = |v| / c
        v = math.sqrt(sum(q * q for q in self.vel))
        self.beta = min(v / max(self.c, 1e-6), 0.999)
        self.gamma_v = 1.0 / math.sqrt(max(1.0 - self.beta ** 2, 1e-6))
        if v > 1e-6:
            self.cam.velocity = [q / v * self.beta for q in self.vel]
        else:
            self.cam.velocity = [0.0, 0.0, 0.0]

        self.cam.camera_position = list(self.pos)
        self.cam.camera_direction = list(self.dir)

    # ---------------- 区块剔除 ----------------
    def visible_faces(self):
        px, py, pz = self.pos
        dx, dy, dz = self.dir
        out = []
        nvis = 0
        ntris = 0
        for ch in self.chunks:
            rx, ry, rz = ch.cx - px, ch.cy - py, ch.cz - pz
            d2 = rx * rx + ry * ry + rz * rz
            far = VIEW_DIST + ch.rad
            if d2 > far * far:
                continue
            d = math.sqrt(d2)
            if d > ch.rad + 60.0:
                inv = 1.0 / d
                # 与视线夹角过大的区块整体跳过
                if (rx * dx + ry * dy + rz * dz) * inv < -0.17:
                    continue
            out.extend(ch.faces)
            nvis += 1
            ntris += ch.ntris
        self.vis_chunks = nvis
        self.vis_tris = ntris
        return out

    # ---------------- 渲染 ----------------
    def hud(self, img):
        cv2 = self.cv2
        fg, bg = (245, 248, 255), (16, 10, 26)

        def put(txt, p, scale=0.46, color=fg, thick=1):
            cv2.putText(img, txt, p, cv2.FONT_HERSHEY_DUPLEX, scale, bg,
                        thick + 2, cv2.LINE_AA)
            cv2.putText(img, txt, p, cv2.FONT_HERSHEY_DUPLEX, scale, color,
                        thick, cv2.LINE_AA)

        put('BLOCK WORLD FLYER', (12, 24), 0.55)
        put('c = %.0f u/s   (Z / X)' % self.c, (12, 48))
        put('beta %.3f   gamma %.3f' % (self.beta, self.gamma_v), (12, 70))

        # β 条
        x0, y0, bw, bh = 12, 80, 148, 6
        cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + bh), (60, 50, 70), -1)
        fw = int(bw * min(self.beta, 1.0))
        if fw > 0:
            col = (60, 200, 255) if self.beta < 0.6 else (60, 90, 255)
            cv2.rectangle(img, (x0, y0), (x0 + fw, y0 + bh), col, -1)

        h = img.shape[0]
        put('chunks %d/%d  tris %d/%d'
            % (self.vis_chunks, len(self.chunks), self.vis_tris, self.total_tris),
            (12, h - 30), 0.42, (176, 192, 226))
        put('WASD move  Space/Shift up-down  Arrows look  R reset  Esc quit',
            (12, h - 12), 0.38, (150, 168, 205))

        fps = '%.0f FPS' % self.fps
        (w, _), _ = cv2.getTextSize(fps, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
        put(fps, (img.shape[1] - w - 12, 24), 0.46,
            (60, 200, 255) if self.fps > 9 else (120, 160, 255))

    def render(self, dt):
        cv2 = self.cv2
        faces = self.visible_faces()
        if faces:
            img = np.ascontiguousarray(
                self.cam.grating_cv2(faces, self.ray, self.ff))
        else:
            img = np.full((RENDER_H, RENDER_W, 3), 255, np.uint8)
        paint_sky(img, self.beta)

        big = cv2.resize(img, (RENDER_W * UPSCALE, RENDER_H * UPSCALE),
                         interpolation=cv2.INTER_NEAREST)
        self.hud(big)
        self.cam._blit(np.ascontiguousarray(big[:, :, ::-1]))

    # ---------------- 主循环 ----------------
    def tick(self):
        if not self.running:
            try:
                self.turtle.bye()
            except Exception:
                pass
            return
        now = time.perf_counter()
        dt = now - self.last
        self.last = now
        if dt > 1e-6:
            self.fps += (1.0 / dt - self.fps) * 0.25

        self.update(dt)
        try:
            self.render(dt)
        except Exception:
            import traceback
            traceback.print_exc()
            self.running = False
        self.turtle.ontimer(self.tick, 1)

    def run(self):
        print('Block World Flyer 启动')
        print('  WASD 移动 / 空格升降 / 方向键转头 / Z X 调节光速 / R 复位 / Esc 退出')
        print('  地形 %dx%d 格，%d 区块，共 %d 三角面'
              % (N, N, len(self.chunks), self.total_tris))
        print('  渲染 %dx%d 放大 %dx -> %dx%d'
              % (RENDER_W, RENDER_H, UPSCALE,
                 RENDER_W * UPSCALE, RENDER_H * UPSCALE))
        self.tick()
        # ontimer 只是注册回调，必须进入 tk 事件循环，否则窗口秒关
        try:
            self.turtle.mainloop()
        except Exception as e:
            print('[block_world] mainloop error: %s' % e)


# ---------------------------------------------------------------- 无窗口工具
def _dummy_cam(w=RENDER_W, h=RENDER_H, tile=TILE):
    class _C(object):
        pass
    c = _C()
    c.camera_position = [0.0, -N * S * 0.5 - S * 4.0, H_MAX * LH + S * 4.0]
    c.camera_direction = [0.0, 1.0, -0.30]
    c.camera_rotation = 0.0
    c.camera_focal = FOCAL
    c.image_size = [w, h]
    c.tile = tile
    c.ambient = 0.25
    c.gamma = 1.0
    c.rend = 0
    c.type = 1
    c.field = None
    c.velocity = [0.0, 0.0, 0.0]
    c.bar = lambda i, total: None
    return c


def _sample_faces(chunks):
    """模拟游戏默认机位：只取相机前方一段距离内的区块"""
    px, py, pz = 0.0, -N * S * 0.5 - S * 4.0, H_MAX * LH + S * 4.0
    dx, dy, dz = 0.0, 1.0, -0.30
    out = []
    for ch in chunks:
        rx, ry, rz = ch.cx - px, ch.cy - py, ch.cz - pz
        d2 = rx * rx + ry * ry + rz * rz
        if d2 > (VIEW_DIST + ch.rad) ** 2:
            continue
        d = math.sqrt(d2)
        if d > ch.rad + 60.0:
            if (rx * dx + ry * dy + rz * dz) / d < -0.17:
                continue
        out.extend(ch.faces)
    return out


def bench(runs=3):
    from turtleGL.src.raster import tracer as RT
    hm = make_heights()
    chunks = build_world(hm)
    full = [f for ch in chunks for f in ch.faces]
    sub = _sample_faces(chunks)

    def tris(fs):
        return sum(max(len(f[0]) - 2, 1) for f in fs)

    print('地形 %dx%d 格  %d 区块' % (N, N, len(chunks)))
    print('全图 faces=%d tris=%d' % (len(full), tris(full)))
    print('可见 faces=%d tris=%d  (剔除到 %.0f%%)'
          % (len(sub), tris(sub), 100.0 * len(sub) / max(len(full), 1)))
    print()
    for w, h, tile in ((96, 72, 24), (112, 84, 24), (112, 84, 32),
                       (128, 96, 24), (144, 108, 24)):
        cam = _dummy_cam(w, h, tile)
        RT(cam).prepare(sub).render(None)
        t0 = time.perf_counter()
        for _ in range(runs):
            RT(cam).prepare(sub).render(None)
        dt = (time.perf_counter() - t0) / runs
        print('  %dx%d tile=%d -> %5.0f ms  %5.1f fps'
              % (w, h, tile, dt * 1000.0, 1.0 / max(dt, 1e-9)))


def shot(path='block_world_preview.png', beta=0.0):
    """无窗口渲染一帧，检查地形形态与配色"""
    import cv2
    from turtleGL.src.raster import tracer as RT
    hm = make_heights()
    chunks = build_world(hm)
    faces = _sample_faces(chunks)

    cam = _dummy_cam()
    ff = turtleGL.force_field(c0=C_DEFAULT if beta <= 0 else C_MIN)
    ff.aberration = True
    ff.doppler = True
    ff.gravity_shift = False
    cam.field = ff
    # 速度必须沿视线方向，光行差才会把画面向前汇聚（横向速度测不出来）
    d = cam.camera_direction
    n = math.sqrt(sum(q * q for q in d)) or 1.0
    cam.velocity = [q / n * beta for q in d] if beta > 0 else [0.0, 0.0, 0.0]

    img = RT(cam).prepare(faces).render(None)             # RGB float
    bgr = np.ascontiguousarray(
        (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)[:, :, ::-1])
    paint_sky(bgr, beta)

    big = cv2.resize(bgr, (RENDER_W * UPSCALE, RENDER_H * UPSCALE),
                     interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(path, big)
    print('rendered -> %s (%dx%d) tris=%d'
          % (path, big.shape[1], big.shape[0],
             sum(max(len(f[0]) - 2, 1) for f in faces)))


if __name__ == '__main__':
    if '--bench' in sys.argv:
        bench()
    elif '--shot' in sys.argv:
        shot()
    elif '--shot-beta' in sys.argv:
        shot('block_world_beta.png', beta=0.72)
    else:
        Game().run()