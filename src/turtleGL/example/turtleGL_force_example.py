#示例代码 力场 / 局部光速
# 展示：折射率场让局部光速变化 c(x)=c0/n(x)，进而影响表面亮度（I∝g³）
# 运行后 turtle 窗口直接显示，可改 add_sphere/add_gradient/add_plane 看不同分布
import os
import sys

def _bootstrap():
    """优先使用仓库内的 turtleGL 源码，避免误用 site-packages 旧版"""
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
import turtleGL

# 相机
camera = turtleGL.camera('turtleGL force field example')
camera.camera_position = [420, 320, -620]
camera.to_target([0, 0, 0])
camera.camera_focal = 450
camera.camera_rotation = 0
camera.type = 1
camera.rend = 1
camera.ambient = 0.15      # 环境光底数
camera.image_size = [480, 360]
camera.grating_size = [480, 360]

# 场景：立方体（六面法线朝外）
s = 120
scene = turtleGL.scene()
scene.face = [
    [[[-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s]], '#D04040'],   # -z
    [[[s, -s, s], [s, -s, -s], [s, s, -s], [s, s, s]], '#40D040'],        # +x
    [[[-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s]], '#4040D0'],        # +z
    [[[-s, -s, -s], [-s, -s, s], [-s, s, s], [-s, s, -s]], '#D0D040'],   # -x
    [[[-s, s, -s], [s, s, -s], [s, s, s], [-s, s, s]], '#40D0D0'],       # +y
    [[[-s, -s, s], [-s, -s, -s], [s, -s, -s], [s, -s, s]], '#D040D0'],   # -y
]

# 力场：以原点为中心的球状折射率场
#   c0   全局光速
#   n_in 球心处折射率（光速 = c0/n_in）
#   k    高斯衰减系数
ff = turtleGL.force_field(c0=1.0)
ff.add_sphere([0, 0, -120], 190, n_in=1.8, k=0.55)   # 球偏下，物体上下明暗渐变可见
ff.intensity_shift = True          # 表面亮度按 g³ 缩放
# 备选：线性梯度场 / 平面场
# ff.add_gradient([0, 0, -300], [0, 0, 1], n0=1.0, dn=0.003)
# ff.add_plane([0, 0, 0], [0, 0, 1], n_in=1.5)

# 光源
ray = turtleGL.ray()
ray.add_sunlight([-1, -1, 1], 1.6)

# 渲染：scene.face 数据 + 光源 + 力场
camera.grating(scene.face, ray, ff)
camera.done()