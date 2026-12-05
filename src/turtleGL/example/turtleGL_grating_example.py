# 示例代码 光栅模式（新版：反向光线追踪）
# 相比旧 grating 版：
#   * 全 numpy 向量化，不再逐点 turtle.dot，快一到两个数量级
#   * 不需要 scene.sort_*，遮挡由光线求交自动解决
#   * rend=0 材质预览 / rend=1 光照+硬阴影 / rend=2 法线预览
#   * 可选力场：camera.grating(face, ray, field)
#
# 坐标约定：turtleGL 中 x/y 为水平面，z 轴朝上（第三分量是高度）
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

camera = turtleGL.camera('turtleGL grating v2 example')
camera.camera_position = [560, -760, 420]     # 站在高空斜看
camera.to_target([0, 0, -120])
camera.camera_focal = 520
camera.type = 1
camera.rend = 1
camera.image_size = [480, 360]
camera.grating_size = [480, 360]

# 新版光栅参数
camera.tile = 32        # 分块边长：越大越快、越费内存
camera.ambient = 0.22   # 环境光底数，防止背光面全黑
camera.gamma = 1.0      # 输出 gamma 校正

s = 90


def cube(cx, cy, cz, color):
    """以 (cx,cy,cz) 为中心、半边长为 s 的立方体，六面法线朝外"""
    return [
        [[[cx-s, cy-s, cz-s], [cx+s, cy-s, cz-s], [cx+s, cy+s, cz-s], [cx-s, cy+s, cz-s]], color],
        [[[cx+s, cy-s, cz+s], [cx+s, cy-s, cz-s], [cx+s, cy+s, cz-s], [cx+s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz+s], [cx+s, cy-s, cz+s], [cx+s, cy+s, cz+s], [cx-s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz-s], [cx-s, cy-s, cz+s], [cx-s, cy+s, cz+s], [cx-s, cy+s, cz-s]], color],
        [[[cx-s, cy+s, cz-s], [cx+s, cy+s, cz-s], [cx+s, cy+s, cz+s], [cx-s, cy+s, cz+s]], color],
        [[[cx-s, cy-s, cz+s], [cx-s, cy-s, cz-s], [cx+s, cy-s, cz-s], [cx+s, cy-s, cz+s]], color],
    ]


scene = turtleGL.scene()

# 地面：z 恒为 -200
g = 3200
GROUND = -200.0
scene.face = [
    [[[-g, -g, GROUND], [g, -g, GROUND], [g, g, GROUND], [-g, g, GROUND]], '#B4BCC8'],
]

# 三个立方体立在地面上（底面略微抬起 1 个单位，避免与地面共面）
for dx, dy, color in [(-260, 120, '#D05050'),
                      (0, -140, '#50C050'),
                      (280, 60, '#5050D0')]:
    scene.face += cube(dx, dy, GROUND + s + 1.0, color)

# 平行光：从斜上方打下来，立方体在地面投出阴影
ray = turtleGL.ray()
ray.add_sunlight([-0.6, -0.7, -1.0], 1.0)

# 渲染并保存（imshow 会阻塞，这里存图）
camera.create_image('#ffffff')
camera.grating_cv2(scene.face, ray)     # 新版光栅：直接传面数据，无需排序
camera.imwrite('grating_v2.png')
print('rendered -> grating_v2.png')

# 想在 turtle 窗口里实时看，换成下面两行：
# camera.grating(scene.face, ray)
# camera.done()

# 叠加力场（可选）：局部光速 + 亮度按 g^3
# ff = turtleGL.force_field(c0=1.0).add_sphere([0, 0, 0], 400, n_in=1.8)
# camera.grating_cv2(scene.face, ray, ff)