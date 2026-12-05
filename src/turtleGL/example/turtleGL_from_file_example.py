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

#示例代码 CSV 文件导入导出
import turtleGL
#透视模式需先定义相机
camera = turtleGL.camera('turtleGL from file example')
camera.camera_position = [-101,-121,131]#相机位置
camera.camera_direction = [1,1,-1]#相机方向
camera.camera_focal = 300#焦距
camera.type = 1#透视模式
camera.rend = 1#使用光照阴影

#创建场景
scene = turtleGL.scene()
#边信息自定义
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
#面信息自定义
scene.face = [[[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [50.0, -50.0, 0.0]], '#FF0000'], 
              [[[50.0, 50.0, 0.0], [50.0, 50.0, 100.0], [50.0, -50.0, 100.0], [50.0, -50.0, 0.0]], '#0000FF'], 
              [[[-50.0, 50.0, 0.0], [-50.0, -50.0, 0.0], [-50.0, -50.0, 100.0], [-50.0, 50.0, 100.0]], '#FFFF00'], 
              [[[50.0, 50.0, 0.0], [-50.0, 50.0, 0.0], [-50.0, 50.0, 100.0], [50.0, 50.0, 100.0]], '#FF00FF'], 
              [[[50.0, 50.0, 100.0], [-50.0, 50.0, 100.0], [-50.0, -50.0, 100.0], [50.0, -50.0, 100.0]], '#00FF00'], 
              [[[-50.0, -50.0, 0.0], [50.0, -50.0, 0.0], [50.0, -50.0, 100.0], [-50.0, -50.0, 100.0]], '#00FFFF']]

#导出
scene.export_line('example_line.csv')
scene.export_face('example_face.csv')
#导入
scene.import_line('example_line.csv')
scene.import_face('example_face.csv')


#绘制次序整理
scene.sort_line_avg(camera.camera_position)#仅边
scene.sort_face_avg(camera.camera_position)#仅面
scene.sort_all_avg(camera.camera_position)#全部整理，直接返回结构化数据，不修改对象

ray = turtleGL.ray()
ray.add_sunlight([1, 1.2, -0.85], 2.5)   # 相机侧平行光，亮度 2.5 补偿 get_value 的 -1 基值   # 光源位于相机侧

#绘制 包含边线
camera.draw_from_scene(scene.sort_all_avg(camera.camera_position),ray)

#绘制 仅边
#camera.draw_from_scene(scene.line)

#绘制 仅面
#camera.draw_from_scene(scene.face)

#显示轴
#camera.draw_axis(10)
camera.done()