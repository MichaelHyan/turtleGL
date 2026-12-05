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

#示例代码 函数绘制
import turtleGL
camera = turtleGL.camera('turtleGL plot3D example')
camera.type = 0 #斜二侧模式
scene = turtleGL.plot3d()
ray = turtleGL.ray()
scene.xlim = [-100,100] #x定义域
scene.ylim = [-100,100] #y定义域
scene.step = 10 #采样步长
def function(x,y): #定义函数
    return 0.01*(x**2-y**2)
scene.generate_face(function) #面采样
scene.generate_line(function,color="#000000") #边采样
camera.draw_from_scene(scene.sort_all_cabin(),ray)
camera.done()