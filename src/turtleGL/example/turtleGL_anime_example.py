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

#示例代码 透视模式 旋转动画
import turtleGL
import math,time
camera = turtleGL.camera('turtleGL anime example')
camera.camera_position = [-101,-121,131]
camera.camera_direction = [1,1,-1]
camera.camera_focal = 300
camera.type = 1 #透视模式
camera.rend = 0
scene = turtleGL.scene()
scene.line = [[[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0]], '#000000'], 
              [[[-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0]], '#000000'], 
              [[[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0]], '#000000'], 
              [[[50.0, -50.0, 0.0], [50.0, 50.0, 0.0]], '#000000'], 
              [[[50.0, 50.0, 100.0], [-50.0, 50.0, 100.0]], '#000000'], 
              [[[-50.0, 50.0, 100.0], [-50.0, -50.0, 100.0]], '#000000'], 
              [[[-50.0, -50.0, 100.0], [50.0, -50.0, 100.0]], '#000000'], 
              [[[50.0, -50.0, 100.0], [50.0, 50.0, 100.0]], '#000000'], 
              [[[50.0, 50.0, 0.0], [50.0, 50.0, 100.0]], '#000000'], 
              [[[-50.0, 50.0, 0.0], [-50.0, 50.0, 100.0]], '#000000'], 
              [[[-50.0, -50.0, 0.0], [-50.0, -50.0, 100.0]], '#000000'], 
              [[[50.0, -50.0, 0.0], [50.0, -50.0, 100.0]], '#000000']]
scene.face = [[[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [50.0, -50.0, 0.0]], '#FF0000'], 
              [[[50.0, 50.0, 0.0], [50.0, 50.0, 100.0], [50.0, -50.0, 100.0], [50.0, -50.0, 0.0]], '#0000FF'], 
              [[[-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [-50.0, -50.0, 100.0], [-50.0, 50.0, 100.0]], '#FFFF00'], 
              [[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, 50.0, 100.0], [50.0, 50.0, 100.0]], '#FF00FF'], 
              [[[50.0, 50.0, 100.0], [-50.0, 50.0, 100.0], [-50.0, -50.0, 100.0], [50.0, -50.0, 100.0]], '#00FF00'], 
              [[[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, -50.0, 100.0], [-50.0, -50.0, 100.0]], '#00FFFF']]

#camera.bgcolor('#000000') #底色

ray = turtleGL.ray()

i = 0
while True:
    camera.clear() #清空画布
    camera.camera_position = [150*math.cos(math.radians(i)),150*math.sin(math.radians(i)),150*math.sin(math.radians(i))] #相机位置
    camera.to_target([0,0,50]) #相机指向
    camera.draw_from_scene(scene.sort_all_avg(camera.camera_position),ray)
    camera.update() #更新画布
    time.sleep(0.001)
    i+=1
