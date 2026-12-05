#示例代码 狭义相对论效果（光行差 + 多普勒色移）
# 相机以 β 沿视线方向匀速运动：
#   * 光行差：画面向前方汇聚，物体看起来变小
#   * 多普勒：前向偏青蓝，后向偏红
# 输出 relativity_beta_0.0/0.3/0.6/0.9.png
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
import numpy as np

camera = turtleGL.camera('turtleGL relativity example')
camera.camera_position = [420, 320, -620]
camera.to_target([0, 0, 0])
camera.camera_focal = 420
camera.camera_rotation = 0
camera.type = 1
camera.rend = 1
camera.ambient = 0.18      # 环境光：让投影阴影呈柔和色调而非纯黑
camera.image_size = [400, 300]
camera.grating_size = [400, 300]


def make_cube(cx, cy, cz, color, s=70):
    return [
        [[[cx-s, cy-s, cz-s], [cx+s, cy-s, cz-s], [cx+s, cy+s, cz-s], [cx-s, cy+s, cz-s]], color],
        [[[cx+s, cy-s, cz+s], [cx+s, cy-s, cz-s], [cx+s, cy+s, cz-s], [cx+s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz+s], [cx+s, cy-s, cz+s], [cx+s, cy+s, cz+s], [cx-s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz-s], [cx-s, cy-s, cz+s], [cx-s, cy+s, cz+s], [cx-s, cy+s, cz-s]], color],
        [[[cx-s, cy+s, cz-s], [cx+s, cy+s, cz-s], [cx+s, cy+s, cz+s], [cx-s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz+s], [cx-s, cy-s, cz-s], [cx+s, cy-s, cz-s], [cx+s, cy-s, cz+s]], color],
    ]


scene = turtleGL.scene()
scene.face = []
for dx, dy, color in [(-240, 0, '#FF7070'), (240, 0, '#70FF70'),
                      (0, 240, '#7070FF'), (0, -240, '#FFFF70'),
                      (0, 0, '#FF70FF')]:
    scene.face += make_cube(dx, dy, 0, color)


ff = turtleGL.force_field(c0=1.0)
ff.aberration = True
ff.doppler = True
ff.intensity_shift = True      # 温和亮度 + 红蓝偏移

ray = turtleGL.ray()
ray.add_sunlight([-1, -1, 1], 1.6)

# 速度沿视线方向，画面才不会被高速甩空
pos = np.array([420.0, 320.0, -620.0], float)
view = -pos / np.linalg.norm(pos)

for beta in [0.0, 0.3, 0.6, 0.9]:
    camera.velocity = (view * beta).tolist()
    camera.create_image('#ffffff')
    camera.grating_cv2(scene.face, ray, ff)
    camera.imwrite('relativity_beta_%.1f.png' % beta)
    print('saved relativity_beta_%.1f.png' % beta)

print('relativity example done')
