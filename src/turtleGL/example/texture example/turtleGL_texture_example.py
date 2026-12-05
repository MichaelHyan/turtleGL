import os, sys
def _bootstrap():
    """优先使用仓库内 turtleGL 源码，避免误用 site-packages 旧版"""
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(8):
        for rel in ('turtleGL', os.path.join('src', 'turtleGL')):
            pkg = os.path.join(d, rel)
            if os.path.isfile(os.path.join(pkg, '__init__.py')):
                p = os.path.dirname(pkg)
                if p not in sys.path:
                    sys.path.insert(0, p)
                return
        d = os.path.dirname(d)
_bootstrap()

#示例代码 贴图
import turtleGL,cv2,math
camera = turtleGL.camera('turtleGL texture example')
camera.camera_position = [201,201,131]
camera.to_target([0,0,50])
camera.camera_focal = 500
camera.ray = [-1,-1,-1]
camera.type = 1
camera.rend = 1
scene = turtleGL.scene()
'''
scene.face = [[[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [50.0, -50.0, 0.0]], '#FF0000'], 
              [[[50.0, 50.0, 0.0], [50.0, 50.0, 100.0], [50.0, -50.0, 100.0], [50.0, -50.0, 0.0]], '#0000FF'], 
              [[[-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [-50.0, -50.0, 100.0], [-50.0, 50.0, 100.0]], '#FFFF00'], 
              [[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, 50.0, 100.0], [50.0, 50.0, 100.0]], '#FF00FF'], 
              [[[50.0, 50.0, 100.0], [-50.0, 50.0, 100.0], [-50.0, -50.0, 100.0], [50.0, -50.0, 100.0]], '#00FF00'],
              [[[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, -50.0, 100.0], [-50.0, -50.0, 100.0]], '#00FFFF']]
'''
scene.tex = [[[[50.0, 50.0, 100.0], [-50.0, 50.0, 100.0], [-50.0, -50.0, 100.0], [50.0, -50.0, 100.0]], 'grass_up.png'],
             [[[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, -50.0, 100.0],[-50.0, -50.0, 100.0]], 'grass_side.png'],
             [[[-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [-50.0, -50.0, 100.0], [-50.0, 50.0, 100.0]], 'grass_side.png'],
             [[[50.0, -50.0, 0.0], [50.0, 50.0, 0.0], [50.0, 50.0, 100.0], [50.0, -50.0, 100.0]], 'grass_side.png'],
             [[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, 50.0, 100.0], [50.0, 50.0, 100.0]], 'grass_side.png'],
             [[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [50.0, -50.0, 0.0]], 'grass_bottom.png']]

ray = turtleGL.ray()
ray.add_sunlight([-1,-1,-1])

camera.image_size = [700,700]
camera.create_image('#ffffff')
camera.draw_from_scene_cv2(scene.sort_all_avg(camera.camera_position),ray)

camera.imshow()
#camera.done()
'''
for i in range(0):
    camera.create_image('#ffffff')
    camera.camera_position = [200*math.cos(math.radians(i)),200*math.sin(math.radians(i)),130+math.sin(math.radians(i/5))]
    camera.to_target([0,0,50+math.sin(math.radians(i/5))])
    camera.draw_from_scene_cv2(scene.sort_all_avg(camera.camera_position),ray)
    camera.capture('grass_block',i)
    #camera.imshow()
    print(i)
camera.to_video('grass_block')
'''