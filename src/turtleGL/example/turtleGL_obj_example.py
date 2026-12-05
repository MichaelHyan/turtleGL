import os, sys
def _bootstrap():
    """优先使用仓库内 turtleGL 源码，避免误用 site-packages 旧版"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        for rel in ('turtleGL', os.path.join('src', 'turtleGL')):
            pkg = os.path.join(d, rel)
            if os.path.isfile(os.path.join(pkg, '__init__.py')):
                p = os.path.dirname(pkg)
                if p not in sys.path:
                    sys.path.insert(0, p)
                return
        d = os.path.dirname(d)
_bootstrap()

#示例代码 透视模式 导入obj模型
import turtleGL
import math
camera = turtleGL.camera('turtleGL obj example')
camera.camera_position = [-101,-121,150]
camera.to_target([0,0,50])
camera.camera_focal = 500
camera.type = 1
camera.rend = 1
scene = turtleGL.scene()
path = 'test.obj'
scene.import_obj(path,50,'#66ccff')#导入模型，缩放倍率50，洛天依色
scene.check_obj_norm(path)#检查法线
scene.generate_line('#ffffff')#生成边
camera.bgcolor('#000000')#背景色
camera.show_bar = True

ray = turtleGL.ray()
ray.add_pointlight([100,100,100],300)

for i in range(1000):#动画显示
    camera.clear()
    camera.camera_position = [150*math.cos(math.radians(i)),150*math.sin(math.radians(i)),150*math.cos(math.radians(i))]
    camera.to_target([0,0,0])
    camera.draw_from_scene(scene.sort_face_avg(camera.camera_position),ray)
    camera.draw_axis(10)
    camera.update()