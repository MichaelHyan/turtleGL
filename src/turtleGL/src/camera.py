import numpy as np
import turtle,math,cv2,os
class _NullRay(object):
    """空光线对象：无光源时安全降级"""
    sunlight = []
    pointlight = []
    ray = []

    def get_value(self, *a, **k):
        return 0.0

    def get_ray(self, *a, **k):
        return []


class camera():
    def __init__(self,title = 'turtleGL-3d'):
        self.title = title
        self.camera_position = [0, 0, 0]
        self.camera_direction = [0, 0, 1]
        self.camera_rotation = 0
        self.camera_focal = 1
        self.point_behind_cam_type = 0
        self.point_behind_cam_allow_count = 0
        self.rend = 0
        self.pensize = 2
        self.pencolor = '#000000'
        self.type = 1
        self.grating_size = [500,400]
        self.grating_length = 1
        self.image_size = [500,400]
        self.image = []
        # ---- v2 扩展属性 ----
        self.cull = True
        self.cull_backface = True
        self.cull_frustum = True
        self.cull_margin = 4.0
        self.field = None
        self.velocity = [0.0, 0.0, 0.0]
        self.tile = 24
        self.ambient = 0.06
        self.gamma = 1.0
        self.bg = None             # 背景色（光栅路径使用，#RRGGBB 或 RGB）
        self.sky = None            # 天空采样函数 f(dirs)->rgb，用于弯曲光线逃逸
        self.bend_step = 0.05      # 弯曲积分步长（按到黑洞距离的比例）
        self.bend_steps = 700      # 弯曲积分最大步数
        self.lens_exhaust = 'black'  # 步数用尽时：'black' 不可观测 / 'sky' 当逃逸
        self.lens_stats = {}         # 上次弯曲渲染的统计（诊断用）
        self._blit_item = None
        self._blit_photo = None
        self._pkey = None

        self.show_bar = False
        turtle.title = title
        turtle.penup()
        turtle.tracer(0)
        turtle.hideturtle()

    def write(self,point,str,move=False,align='left',font=("Arial", 12, "bold")):
        if self.type == 0:
            turtle.goto(self.pointcabinet(point))
        elif self.type == 1:
            turtle.goto(self.pointfocal(point)[0])
        elif self.type == 2:
            turtle.goto(self.pointisometric(point))
        turtle.write(str,move=move,align=align,font=font)

    def dot(self,point,color='#000000'):
        if self.type == 0:
            turtle.goto(self.pointcabinet(point))
        elif self.type == 1:
            turtle.goto(self.pointfocal(point)[0])
        elif self.type == 2:
            turtle.goto(self.pointisometric(point))
        turtle.dot(self.pensize,color)

    def create_image(self,bgcolor='#ffffff'):
        color = bgcolor.lstrip('#')
        color = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
        self.image = np.full((self.image_size[1],self.image_size[0],3),color,dtype=np.uint8)

    def setposition(self,a):
        self.camera_position = a
    
    def setdirection(self,a):
        self.camera_direction = a

    def setfocal(self,a):
        self.camera_focal = a
    
    def settype(self,a):
        a = str(a)
        if a == '1' or a == 'focal':
            self.type = 1
        elif a == '0' or a == 'cabin':
            self.type = 0
        elif a == '2' or a == 'isometric':
            self.type = 2
        else:
            print(f'unknow type: {a}')

    def status(self):
        print('=================================')
        print(f'camera position : {self.camera_position}')
        print(f'camera direction : {self.camera_direction}')
        print(f'camera rotation : {self.camera_rotation}')
        print(f'camera focal : {self.camera_focal}')
        print(f'point behind cam(focal mode): {'do nothing' if self.point_behind_cam_type == 0 else 'reverse uv' if self.point_behind_cam_type == 1 else 'switch to orthografic mode' if self.point_behind_cam_type == 2 else self.point_behind_cam_type}')
        print(f'using rend : {'material preview' if self.rend == 0 else 'shade' if self.rend == 1 else 'normal vector preview' if self.rend == 2 else self.rend}')
        print(f'type : {'focal' if self.type == 1 else 'cabin' if self.type == 0 else 'isometric' if self.type == 2 else 'orthografic' if self.type == -1 else self.type}')
        print('=================================')

    def bar(self,i,total):
        if self.show_bar and i <= total:
            percent = i / total        
            filled_length = int(50 * percent)
            bar = '█' * filled_length + '-' * (50 - filled_length)
            print(f'\r|{bar}| {percent:.2%}', end='', flush=True)

    def tracer(self, t):
        turtle.tracer(t)

    def to_target(self,t):
        self.camera_direction = [t[0]-self.camera_position[0],t[1]-self.camera_position[1],t[2]-self.camera_position[2]]

    def pointfocal(self, point_3d):
        position = [self.camera_position[0],self.camera_position[2],self.camera_position[1]]
        direction = [self.camera_direction[0],self.camera_direction[2],self.camera_direction[1]]
        point = [point_3d[0],point_3d[2],point_3d[1]]
        cam_pos = np.array(position)
        cam_dir = np.array(direction)
        point = np.array(point)
        cam_dir = cam_dir / np.linalg.norm(cam_dir)
        z_axis = cam_dir
        z_axis = z_axis / np.linalg.norm(z_axis)
        up = np.array([0, 1, 0])
        x_axis = np.cross(up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        view_matrix = np.eye(4)
        view_matrix[0, :3] = x_axis
        view_matrix[1, :3] = y_axis
        view_matrix[2, :3] = z_axis
        view_matrix[0, 3] = -np.dot(x_axis, cam_pos)
        view_matrix[1, 3] = -np.dot(y_axis, cam_pos)
        view_matrix[2, 3] = -np.dot(z_axis, cam_pos)
        point_homo = np.append(point, 1)
        point_cam = view_matrix @ point_homo
        if point_cam[2] > 0:
            u = (self.camera_focal * point_cam[0]) / point_cam[2]
            v = (self.camera_focal * point_cam[1]) / point_cam[2]
            allow = True
        else:
            if self.point_behind_cam_type == 0:#直接计算
                u = (self.camera_focal * point_cam[0]) / point_cam[2]
                v = (self.camera_focal * point_cam[1]) / point_cam[2]
            elif self.point_behind_cam_type == 1:#uv取反
                u = (-1 * self.camera_focal * point_cam[0]) / point_cam[2]
                v = (-1 * self.camera_focal * point_cam[1]) / point_cam[2]
            elif self.point_behind_cam_type == 2:#改为正交透视
                u = self.camera_focal * point_cam[0]
                v = self.camera_focal * point_cam[1]
            elif self.point_behind_cam_type == 3:#改为倍数正交透视
                distance = (point_cam[0]-point_3d[0])**2 + (point_cam[1]-point_3d[1])**2 + (point_cam[2]-point_3d[2])**2
                u = self.camera_focal * point_cam[0] * (point_cam[2] * -1 + 0.1 * distance / self.camera_focal)
                v = self.camera_focal * point_cam[1] * (point_cam[2] * -1 + 0.1 * distance / self.camera_focal)
            allow = False
        x = u * math.cos(self.camera_rotation) - v * math.sin(self.camera_rotation)
        y = u * math.sin(self.camera_rotation) + v * math.cos(self.camera_rotation)
        return [[x,y],allow]
    
    def pointfocal_inverse(self, point_2d):
        x, y = point_2d
        u = x * math.cos(-self.camera_rotation) - y * math.sin(-self.camera_rotation)
        v = x * math.sin(-self.camera_rotation) + y * math.cos(-self.camera_rotation)
        position = [self.camera_position[0], self.camera_position[2], self.camera_position[1]]
        direction = [self.camera_direction[0], self.camera_direction[2], self.camera_direction[1]]
        cam_pos = np.array(position)
        cam_dir = np.array(direction)
        cam_dir = cam_dir / np.linalg.norm(cam_dir)
        z_axis = cam_dir
        up = np.array([0, 1, 0])
        x_axis = np.cross(up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        view_matrix_inv = np.eye(4)
        view_matrix_inv[:3, 0] = x_axis
        view_matrix_inv[:3, 1] = y_axis
        view_matrix_inv[:3, 2] = z_axis
        view_matrix_inv[:3, 3] = cam_pos
        #point_cam = np.array([u * self.camera_focal, v * self.camera_focal, self.camera_focal, 1])
        point_cam = np.array([u, v, self.camera_focal, 1])
        point_world = view_matrix_inv @ point_cam
        return [point_world[0], point_world[2], point_world[1]]

    def pointorthografic(self, point_3d):
        scale = self.camera_focal
        position = [self.camera_position[0],self.camera_position[2],self.camera_position[1]]
        direction = [self.camera_direction[0],self.camera_direction[2],self.camera_direction[1]]
        point = [point_3d[0],point_3d[2],point_3d[1]]
        cam_pos = np.array(position)
        cam_dir = np.array(direction)
        point = np.array(point)
        cam_dir = cam_dir / np.linalg.norm(cam_dir)
        z_axis = cam_dir
        z_axis = z_axis / np.linalg.norm(z_axis)
        up = np.array([0, 1, 0])
        x_axis = np.cross(up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        view_matrix = np.eye(4)
        view_matrix[0, :3] = x_axis
        view_matrix[1, :3] = y_axis
        view_matrix[2, :3] = z_axis
        view_matrix[0, 3] = -np.dot(x_axis, cam_pos)
        view_matrix[1, 3] = -np.dot(y_axis, cam_pos)
        view_matrix[2, 3] = -np.dot(z_axis, cam_pos)
        point_homo = np.append(point, 1)
        point_cam = view_matrix @ point_homo
        u = scale * point_cam[0]
        v = scale * point_cam[1]
        x = u * math.cos(self.camera_rotation) - v * math.sin(self.camera_rotation)
        y = u * math.sin(self.camera_rotation) + v * math.cos(self.camera_rotation)
        return [x,y]
    
    def homography(self, src_points, dst_points):
        A = []
        for i in range(4):
            x, y = src_points[i]
            u, v = dst_points[i]
            A.append([-x, -y, -1, 0, 0, 0, x*u, y*u, u])
            A.append([0, 0, 0, -x, -y, -1, x*v, y*v, v])
        A = np.array(A)
        U, S, Vt = np.linalg.svd(A)
        H = Vt[-1].reshape(3, 3)
        H = H / H[2, 2]
        return H

    def homography_point(self, H, point):
        point_homogeneous = np.array([point[0], point[1], 1.0])
        mapped_homogeneous = H @ point_homogeneous        
        mapped_homogeneous /= mapped_homogeneous[2]
        return math.floor(mapped_homogeneous[0]), math.floor(mapped_homogeneous[1])

    def get_points_optimized(self,vertices):
        vertices = np.array(vertices)
        if not np.array_equal(vertices[0], vertices[-1]):
            vertices = np.vstack([vertices, vertices[0:1]])
        x_min, y_min = np.floor(vertices[:-1].min(axis=0)).astype(int)
        x_max, y_max = np.ceil(vertices[:-1].max(axis=0)).astype(int)
        x_vals = np.arange(x_min, x_max + 1)
        y_vals = np.arange(y_min, y_max + 1)
        X, Y = np.meshgrid(x_vals, y_vals)
        points = np.column_stack([X.ravel(), Y.ravel()])
        def is_inside_polygon(points, poly):
            x, y = points[:, 0], points[:, 1]
            n = len(poly) - 1
            inside = np.zeros(len(points), dtype=bool)
            for i in range(n):
                x1, y1 = poly[i]
                x2, y2 = poly[i + 1]
                mask_on_segment = (
                    (np.minimum(x1, x2) <= x) & (x <= np.maximum(x1, x2)) &
                    (np.minimum(y1, y2) <= y) & (y <= np.maximum(y1, y2))
                )
                collinear = (x2 - x1) * (y - y1) == (y2 - y1) * (x - x1)
                on_edge = mask_on_segment & collinear
                intersect = (y1 > y) != (y2 > y)
                with np.errstate(divide='ignore', invalid='ignore'):
                    xinters = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                valid_intersect = intersect & (xinters > x)
                inside[valid_intersect] = ~inside[valid_intersect]
                inside[on_edge] = True
            return inside
        inside_mask = is_inside_polygon(points, vertices)
        interior_points = points[inside_mask]
        return [list(map(int, point)) for point in interior_points]

    def pointcabinet(self, point_3d):
        return [point_3d[0]+0.5*point_3d[1]*math.cos(45), point_3d[2]+0.5*point_3d[1]*math.sin(45)]

    def pointisometric(self,point_3d):
        v3 = 1.73205080756888
        return [point_3d[0]*v3-point_3d[1]*v3,point_3d[0]*0.5+point_3d[1]*0.5+point_3d[2]*v3]

    def draw_axis(self,l):
        if self.type == 1:
            turtle.pensize = self.pensize
            turtle.color('#ff0000')
            turtle.goto(self.pointfocal([0,0,0])[0])
            turtle.pendown()
            turtle.goto(self.pointfocal([l,0,0])[0])
            turtle.penup()
            turtle.color('#00ff00')
            turtle.goto(self.pointfocal([0,0,0])[0])
            turtle.pendown()
            turtle.goto(self.pointfocal([0,l,0])[0])
            turtle.penup()
            turtle.color('#0000ff')
            turtle.goto(self.pointfocal([0,0,0])[0])
            turtle.pendown()
            turtle.goto(self.pointfocal([0,0,l])[0])
            turtle.penup()
        else:
            pass
    
    def done(self):
        turtle.hideturtle()
        turtle.done()

    def drawline(self,l):#l=[[[x,x],[x,x],'#xxxxxx']
        turtle.pensize = self.pensize
        turtle.color(l[1])
        if self.type == 1:
            turtle.goto(self.pointfocal(l[0][0])[0])
            turtle.pendown()
            turtle.goto(self.pointfocal(l[0][1])[0])
            turtle.penup()
        if self.type == -1:
            turtle.goto(self.pointorthografic(l[0][0]))
            turtle.pendown()
            turtle.goto(self.pointorthografic(l[0][1]))
            turtle.penup()
        elif self.type == 0:
            turtle.goto(self.pointcabinet(l[0][0]))
            turtle.pendown()
            turtle.goto(self.pointcabinet(l[0][1]))
            turtle.penup()
        elif self.type == 2:
            turtle.goto(self.pointisometric(l[0][0]))
            turtle.pendown()
            turtle.goto(self.pointisometric(l[0][1]))
            turtle.penup()
        else:
            pass

    def drawface(self,f,ray):
        turtle.pensize = self.pensize
        turtle.color(f[1])
        if self.type == 1:
            if self.rend == 1:
                turtle.color(self.multiply(f[1],ray.get_value(f[0][0],f[0][1],f[0][2])))
            elif self.rend == 2:
                if self.normalvect(self.camera_direction,f[0][0],f[0][1],f[0][2]):
                    turtle.color('#FF0000')
                else:
                    turtle.color('#0000FF')
            turtle.goto(self.pointfocal(f[0][0])[0])
            self.pointfocal(f[0][0])#???
            turtle.begin_fill()
            for i in range(len(f[0])):
                turtle.goto(self.pointfocal(f[0][i])[0])
            turtle.end_fill()
            turtle.penup()
        elif self.type == -1:
            if self.rend == 1:
                turtle.color(self.multiply(f[1],ray.get_value(f[0][0],f[0][1],f[0][2])))
            elif self.rend == 2:
                if self.normalvect(self.camera_direction,f[0][0],f[0][1],f[0][2]) >= 0:
                    turtle.color('#FF0000')
                else:
                    turtle.color('#0000FF')
            turtle.goto(self.pointorthografic(f[0][0]))
            self.pointorthografic(f[0][0])
            turtle.begin_fill()
            for i in range(len(f[0])):
                turtle.goto(self.pointorthografic(f[0][i]))
            turtle.end_fill()
            turtle.penup()
        elif self.type == 0:
            turtle.goto(self.pointcabinet(f[0][0]))
            self.pointcabinet(f[0][0])
            turtle.begin_fill()
            for i in range(len(f[0])):
                turtle.goto(self.pointcabinet(f[0][i]))
            turtle.end_fill()
            turtle.penup()
        elif self.type == 2:
            turtle.goto(self.pointisometric(f[0][0]))
            self.pointisometric(f[0][0])
            turtle.begin_fill()
            for i in range(len(f[0])):
                turtle.goto(self.pointisometric(f[0][i]))
            turtle.end_fill()
            turtle.penup()
        else:
            pass
    
    def drawtex(self,f,ray,skyblock_mode=False):
        if len(f[0]) != 4:
            return
        try:
            image = cv2.imread(f[1],cv2.IMREAD_UNCHANGED)
            height, width, channels = cv2.imread(f[1]).shape
        except:
            return
        if self.type == 1:
            incheck = 0
            reg_src = []
            for i in range(4):
                point = self.pointfocal(f[0][i])
                reg_src.append(point[0])
                if point[1] == True:
                    incheck += 1
            value = ray.get_value(f[0][0],f[0][1],f[0][2])
        if self.type == -1:
            reg_src = [self.pointorthografic(f[0][0]),
                       self.pointorthografic(f[0][1]),
                       self.pointorthografic(f[0][2]),
                       self.pointorthografic(f[0][3])]
        if self.type == 0:
            reg_src = [self.pointcabinet(f[0][0]),
                       self.pointcabinet(f[0][1]),
                       self.pointcabinet(f[0][2]),
                       self.pointcabinet(f[0][3])]
        if self.type == 2:
            reg_src = [self.pointisometric(f[0][0]),
                       self.pointisometric(f[0][1]),
                       self.pointisometric(f[0][2]),
                       self.pointisometric(f[0][3])]
        reg_src = reg_src[::-1]
        reg_dst = [[0,0],[width,0],[width,height],[0,height]]
        H = self.homography(reg_src,reg_dst)
        verticles = self.get_points_optimized(reg_src)
        def rgb_to_hex(rgb):
            return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])
        if incheck <= 4 - self.point_behind_cam_allow_count and self.type in [1,-1]:
            return
        if self.type in [1,-1] and self.rend == 1 and not skyblock_mode:
            for i in verticles:
                try:
                    turtle.goto(i)
                    color = image[self.homography_point(H,i)[::-1]]
                    if color[3] != 0:
                        turtle.dot(2,self.multiply(rgb_to_hex([color[2],color[1],color[0]]),value))
                except:
                    pass
        else:
            for i in verticles:
                try:
                    turtle.goto(i)
                    color = image[self.homography_point(H,i)[::-1]]
                    if color[3] != 0:
                        turtle.dot(2,rgb_to_hex([color[2],color[1],color[0]]))
                except:
                    pass

    def draw_from_scene(self, *args, **kwargs):
        """[0]sce [1]ray [2]field [3]position，后两者可省"""
        sce, ray, field, position = self._parse_draw_args(args, kwargs)
        if sce is None:
            return self
        ray = self._ensure_ray(ray)
        restore = self._enter_context(field, position)
        try:
            sce = self._cull(sce)
            total = len(sce)
            j = 0
            for i in sce:
                if len(i[0]) == 2:
                    self.drawline(i)
                elif '#' in i[1]:
                    self.drawface(i, ray)
                else:
                    self.drawtex(i, ray)
                j += 1
                self.bar(j, total)
        finally:
            restore()
        return self

    def hex_to_bgr(self,hex_color):
            hex_color = hex_color.lstrip('#')
            rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
            return (rgb[2], rgb[1], rgb[0])
    
    def drawline_cv2(self,l):#l=[[[x,x],[x,x],'#xxxxxx']
        if self.type == 1:
            point1 = list(map(int,self.pointfocal(l[0][0])[0]))
            point2 = list(map(int,self.pointfocal(l[0][1])[0]))
            point1[0] = point1[0] + self.image_size[0]//2
            point1[1] = -1*point1[1] + self.image_size[1]//2
            point2[0] = point2[0] + self.image_size[0]//2
            point2[1] = -1*point2[1] + self.image_size[1]//2
        if self.type == -1:
            point1 = list(map(int,self.pointorthografic(l[0][0])))
            point2 = list(map(int,self.pointorthografic(l[0][1])))
            point1[0] = point1[0] + self.image_size[0]//2
            point1[1] = -1*point1[1] + self.image_size[1]//2
            point2[0] = point2[0] + self.image_size[0]//2
            point2[1] = -1*point2[1] + self.image_size[1]//2
        elif self.type == 0:
            point1 = list(map(int,self.pointcabinet(l[0][0])))
            point2 = list(map(int,self.pointcabinet(l[0][1])))
            point1[0] = point1[0] + self.image_size[0]//2
            point1[1] = -1*point1[1] + self.image_size[1]//2
            point2[0] = point2[0] + self.image_size[0]//2
            point2[1] = -1*point2[1] + self.image_size[1]//2
        elif self.type == 2:
            point1 = list(map(int,self.pointisometric(l[0][0])))
            point2 = list(map(int,self.pointisometric(l[0][1])))
            point1[0] = point1[0] + self.image_size[0]//2
            point1[1] = -1*point1[1] + self.image_size[1]//2
            point2[0] = point2[0] + self.image_size[0]//2
            point2[1] = -1*point2[1] + self.image_size[1]//2
        else:
            pass
        cv2.line(self.image,
                     point1,
                     point2,
                     self.hex_to_bgr(l[1]),
                     self.pensize)

    def drawface_cv2(self,f,ray):
        color = f[1]
        if self.type == 1:
            if self.rend == 1:
                color = self.multiply(f[1],ray.get_value(f[0][0],f[0][1],f[0][2]))
            elif self.rend == 2:
                if self.normalvect(self.camera_direction,f[0][0],f[0][1],f[0][2]) >= 0:
                    color = '#FF0000'
                else:
                    color = '#0000FF'
            m = []
            self.pointfocal(f[0][0])#???
            for i in range(len(f[0])):
                m.append(self.pointfocal(f[0][i])[0])
            m = np.array(m,np.int32)
            m *= [1,-1]
            m += [self.image_size[0]//2,self.image_size[1]//2]
            cv2.fillPoly(self.image,[m],self.hex_to_bgr(color))
        if self.type == -1:
            if self.rend == 1:
                color = self.multiply(f[1],ray.get_value(f[0][0],f[0][1],f[0][2]))
            elif self.rend == 2:
                if self.normalvect(self.camera_direction,f[0][0],f[0][1],f[0][2]) >= 0:
                    color = '#FF0000'
                else:
                    color = '#0000FF'
            m = []
            self.pointorthografic(f[0][0])#???
            for i in range(len(f[0])):
                m.append(self.pointorthografic(f[0][i]))
            m = np.array(m,np.int32)
            m *= [1,-1]
            m += [self.image_size[0]//2,self.image_size[1]//2]
            cv2.fillPoly(self.image,[m],self.hex_to_bgr(color))
        elif self.type == 0:
            m = []
            self.pointcabinet(f[0][0])
            for i in range(len(f[0])):
                m.append(self.pointcabinet(f[0][i]))
            m = np.array(m,np.int32)
            m *= [1,-1]
            m += [self.image_size[0]//2,self.image_size[1]//2]
            cv2.fillPoly(self.image,[m],self.hex_to_bgr(color))
        elif self.type == 2:
            m = []
            self.pointisometric(f[0][0])
            for i in range(len(f[0])):
                m.append(self.pointisometric(f[0][i]))
            m = np.array(m,np.int32)
            m *= [1,-1]
            m += [self.image_size[0]//2,self.image_size[1]//2]
            cv2.fillPoly(self.image,[m],self.hex_to_bgr(color))
        else:
            pass

    def drawtex_cv2(self,f,ray,skyblock_mode=False):
        if len(f[0]) != 4:
            return
        try:
            image = cv2.imread(f[1],cv2.IMREAD_UNCHANGED)
            height, width, channels = cv2.imread(f[1]).shape
        except:
            return
        if self.type == 1:
            incheck = 0
            reg_src = []
            for i in range(4):
                point = self.pointfocal(f[0][i])
                reg_src.append(point[0])
                if point[1] == True:
                    incheck += 1
            value = ray.get_value(f[0][0],f[0][1],f[0][2])
        if self.type == -1:
            reg_src = [self.pointorthografic(f[0][0]),
                       self.pointorthografic(f[0][1]),
                       self.pointorthografic(f[0][2]),
                       self.pointorthografic(f[0][3])]
        if self.type == 0:
            reg_src = [self.pointcabinet(f[0][0]),
                       self.pointcabinet(f[0][1]),
                       self.pointcabinet(f[0][2]),
                       self.pointcabinet(f[0][3])]
        if self.type == 2:
            reg_src = [self.pointisometric(f[0][0]),
                       self.pointisometric(f[0][1]),
                       self.pointisometric(f[0][2]),
                       self.pointisometric(f[0][3])]
        reg_src = reg_src[::-1]
        reg_dst = [[0,0],[width,0],[width,height],[0,height]]
        H = self.homography(reg_src,reg_dst)
        verticles = self.get_points_optimized(reg_src)
        def rgb_to_hex(rgb):
            return '#{:02x}{:02x}{:02x}'.format(rgb[0], rgb[1], rgb[2])
        if incheck == 0 or incheck < 4 - self.point_behind_cam_allow_count and self.type in [1,-1]:
            return
        if self.type in [1,-1] and self.rend == 1 and not skyblock_mode:
            for i in verticles:
                try:
                    color = image[self.homography_point(H,i)[::-1]]
                    if color[3] != 0:
                        self.image[-i[1]-self.image_size[1]//2,i[0]+self.image_size[0]//2]=self.hex_to_bgr(self.multiply(rgb_to_hex([color[2],color[1],color[0]]),value))
                except:
                    pass
        else:
            for i in verticles:
                try:
                    color = image[self.homography_point(H,i)[::-1]]
                    if color[3] != 0:
                        self.image[-i[1]-self.image_size[1]//2,i[0]+self.image_size[0]//2]=self.hex_to_bgr(rgb_to_hex([color[2],color[1],color[0]]))
                except:
                    pass

    def draw_from_scene_cv2(self, *args, **kwargs):
        """[0]sce [1]ray [2]field [3]position，后两者可省"""
        sce, ray, field, position = self._parse_draw_args(args, kwargs)
        if sce is None:
            return self.image
        ray = self._ensure_ray(ray)
        restore = self._enter_context(field, position)
        try:
            sce = self._cull(sce)
            total = len(sce)
            j = 0
            for i in sce:
                if len(i[0]) == 2:
                    self.drawline_cv2(i)
                elif '#' in i[1]:
                    self.drawface_cv2(i, ray)
                else:
                    self.drawtex_cv2(i, ray)
                j += 1
                self.bar(j, total)
        finally:
            restore()
        return self.image

    def imshow(self):
        cv2.imshow(self.title,self.image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def imwrite(self,path):
        cv2.imwrite(path,self.image)

    def capture(self,path,i):
        cv2.imwrite(f'{path}/{i:08d}.png',self.image)

    def to_video(self,path,fps=30):
        images = [img for img in os.listdir(path) if img.endswith(".png")]
        if not images:
            return
        first_image = cv2.imread(os.path.join(path, images[0]))
        height, width, layers = first_image.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(f'{path}.mp4', fourcc, fps, (width, height))
        images.sort()
        for image in images:
            image_path = os.path.join(path, image)
            frame = cv2.imread(image_path)
            video.write(frame)
        video.release()
        cv2.destroyAllWindows()
        print('save complete')

    def ray_triangle_intersect(self,point,ray,triangle_vertices):
        epsilon = 1e-6
        v0 = np.array([triangle_vertices[0][0], triangle_vertices[0][2], triangle_vertices[0][1]])
        v1 = np.array([triangle_vertices[1][0], triangle_vertices[1][2], triangle_vertices[1][1]])
        v2 = np.array([triangle_vertices[2][0], triangle_vertices[2][2], triangle_vertices[2][1]])
        edge1 = v1 - v0
        edge2 = v2 - v0
        ray_direction = np.array([ray[0], ray[2], ray[1]])
        ray_origin = np.array([point[0], point[2], point[1]])
        pvec = np.cross(ray_direction, edge2)
        det = np.dot(edge1, pvec)
        if abs(det) < epsilon:
            return False, None, None, None
        inv_det = 1.0 / det
        tvec = ray_origin - v0
        u = np.dot(tvec, pvec) * inv_det
        if u < 0.0 or u > 1.0:
            return False, None, None, None
        qvec = np.cross(tvec, edge1)
        v = np.dot(ray_direction, qvec) * inv_det
        if v < 0.0 or u + v > 1.0:
            return False, None, None, None
        t = np.dot(edge2, qvec) * inv_det
        if t < epsilon:
            return False, None, None, None
        intersection_point = ray_origin + t * ray_direction
        return True, intersection_point[0], intersection_point[2], intersection_point[1]

    def _grating_legacy(self, face, ray_object):
        if self.rend == 0:
            total = (self.grating_size[0]//self.grating_length)*(self.grating_size[1]//self.grating_length)
            c = 0
            for i in range(-1*self.grating_size[0]//2,self.grating_size[0]//2,self.grating_length):
                for j in range(-1*self.grating_size[1]//2,self.grating_size[1]//2,self.grating_length):
                    [x,y,z] = self.pointfocal_inverse([i,j])
                    ray = [x-self.camera_position[0],y-self.camera_position[1],z-self.camera_position[2]]
                    for k in face:
                        a,t,u,v = self.ray_triangle_intersect(self.camera_position,ray,k[0])
                        if a:
                            for xi in range(self.grating_length):
                                for yi in range(self.grating_length):
                                    turtle.goto(i+xi,j+yi)
                                    turtle.dot(2,k[1])
                            continue
                        else:
                            pass
                    c += 1
                    self.bar(c,total)
        elif self.rend == 1:
            total = (self.grating_size[0]//self.grating_length)*(self.grating_size[1]//self.grating_length)
            c = 0
            for i in range(-1*self.grating_size[0]//2,self.grating_size[0]//2,self.grating_length):
                for j in range(-1*self.grating_size[1]//2,self.grating_size[1]//2,self.grating_length):
                    [x,y,z] = self.pointfocal_inverse([i,j])
                    ray = [x-self.camera_position[0],y-self.camera_position[1],z-self.camera_position[2]]
                    for k in face:
                        a,t,u,v = self.ray_triangle_intersect(self.camera_position,ray,k[0])
                        if a:
                            factor = -1
                            rays = ray_object.get_ray([t,u,v])
                            for rayl in rays:
                                raylight = rayl[0]
                                rect_r = [x for x in raylight]
                                for m in face:
                                    b,o,p,q = self.ray_triangle_intersect([t,u,v],rect_r,m[0])
                                    if b and (m != k):
                                        factor += rayl[1]
                                        continue
                                color = self.multiply(k[1],factor if factor <= 1 else 1)
                                for xi in range(self.grating_length):
                                    for yi in range(self.grating_length):
                                        turtle.goto(i+xi,j+yi)
                                        turtle.dot(2,color)
                        else:
                            pass
                    c += 1
                    self.bar(c,total)
    
    def _grating_cv2_legacy(self, face, ray_object):
        if self.rend == 0:
            total = (self.grating_size[0]//self.grating_length)*(self.grating_size[1]//self.grating_length)
            c = 0
            for i in range(-1*self.image_size[0]//2,self.image_size[0]//2,self.grating_length):
                for j in range(-1*self.image_size[1]//2,self.image_size[1]//2,self.grating_length):
                    [x,y,z] = self.pointfocal_inverse([i,j])
                    ray = [x-self.camera_position[0],y-self.camera_position[1],z-self.camera_position[2]]
                    for k in face:
                        a,t,u,v = self.ray_triangle_intersect(self.camera_position,ray,k[0])
                        if a:
                            for xi in range(self.grating_length):
                                for yi in range(self.grating_length):
                                    self.image[-j+self.image_size[1]//2+xi,
                                               i+self.image_size[0]//2+yi] = self.hex_to_bgr(k[1])
                            continue
                        else:
                            pass
                    c += 1
                    self.bar(c,total)
        elif self.rend == 1:
            total = (self.grating_size[0]//self.grating_length)*(self.grating_size[1]//self.grating_length)
            c = 0
            for i in range(-1*self.image_size[0]//2,self.image_size[0]//2,self.grating_length):
                for j in range(-1*self.image_size[1]//2,self.image_size[1]//2,self.grating_length):
                    [x,y,z] = self.pointfocal_inverse([i,j])
                    ray = [x-self.camera_position[0],y-self.camera_position[1],z-self.camera_position[2]]
                    for k in face:
                        a,t,u,v = self.ray_triangle_intersect(self.camera_position,ray,k[0])
                        if a:
                            factor = -1
                            rays = ray_object.get_ray([t,u,v])
                            for rayl in rays:
                                raylight = rayl[0]
                                rect_r = [-x for x in raylight]
                                for m in face:
                                    b,o,p,q = self.ray_triangle_intersect([t,u,v],rect_r,m[0])
                                    if b and (m != k):
                                        factor += rayl[1]
                                        continue
                                color = self.multiply(k[1],factor if factor <= 1 else 1)
                                for xi in range(self.grating_length):
                                    for yi in range(self.grating_length):
                                        self.image[-j+self.image_size[1]//2+xi,                                                   
                                                   i+self.image_size[0]//2+yi] = self.hex_to_bgr(color)
                        else:
                            pass
                    c += 1
                    self.bar(c,total)

    def show_grating_limit(self,c='#000000'):
        turtle.pencolor(c)
        turtle.goto(self.grating_size[0]//2,self.grating_size[1]//2)
        turtle.pendown()
        turtle.goto(-1*self.grating_size[0]//2,self.grating_size[1]//2)
        turtle.goto(-1*self.grating_size[0]//2,-1*self.grating_size[1]//2)
        turtle.goto(self.grating_size[0]//2,-1*self.grating_size[1]//2)
        turtle.goto(self.grating_size[0]//2,self.grating_size[1]//2)
        turtle.penup()

    def normalvect(self, vector, point1, point2, point3):
        vector1 = (
            point2[0] - point1[0],
            point2[1] - point1[1], 
            point2[2] - point1[2]
        )
        vector2 = (
            point3[0] - point2[0],
            point3[1] - point2[1],
            point3[2] - point2[2]
        )
        cross_product = (
            vector1[1] * vector2[2] - vector1[2] * vector2[1],
            vector1[2] * vector2[0] - vector1[0] * vector2[2],
            vector1[0] * vector2[1] - vector1[1] * vector2[0]
        )
        dot_product = (
            cross_product[0] * vector[0] +
            cross_product[1] * vector[1] +
            cross_product[2] * vector[2]
        )
        
        length_cross = math.sqrt(
            cross_product[0] ** 2 + 
            cross_product[1] ** 2 + 
            cross_product[2] ** 2
        )
        length_vector = math.sqrt(
            vector[0] ** 2 + 
            vector[1] ** 2 + 
            vector[2] ** 2
        )
        
        if length_cross == 0 or length_vector == 0:
            return 0.0
        cosine_value = dot_product / (length_cross * length_vector)
        return cosine_value
        
    def multiply(self,color,value=0.02):
        shade_value = (value+1)*127.5
        def hex_to_rgb(hex_color):
            hex_color = hex_color.lstrip('#')
            return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        def rgb_to_hex(rgb):
            return '#{:02x}{:02x}{:02x}'.format(round(rgb[0]), round(rgb[1]), round(rgb[2]))
        r, g, b = hex_to_rgb(color)
        new_r = (r * shade_value) // 255
        new_g = (g * shade_value) // 255
        new_b = (b * shade_value) // 255
        return rgb_to_hex((new_r, new_g, new_b))
    
    def delay(self,time):
        turtle.delay(time)
    
    def clear(self):
        turtle.clear()

    def bgcolor(self,color):
        turtle.bgcolor(color)

    def update(self):
        turtle.update()

    # ==================================================================
    #  v2：批量投影 / 可见性剔除 / 可变参数绘制入口 / 光栅新后端
    # ==================================================================
    def _project_matrix(self):
        key = (tuple(self.camera_position), tuple(self.camera_direction),
               float(self.camera_rotation), float(self.camera_focal), int(self.type))
        if getattr(self, '_pkey', None) == key:
            return self._W, self._t, self._R2, self._focal
        pos = np.array([self.camera_position[0], self.camera_position[2],
                        self.camera_position[1]], float)
        d = np.array([self.camera_direction[0], self.camera_direction[2],
                      self.camera_direction[1]], float)
        nd = np.linalg.norm(d)
        d = d / (nd if nd > 1e-12 else 1.0)
        # up 轴退化兜底
        up = np.array([0.0, 1.0, 0.0])
        if abs(float(d @ up)) > 0.999:
            up = np.array([0.0, 0.0, 1.0])
            if abs(float(d @ up)) > 0.999:
                up = np.array([1.0, 0.0, 0.0])
        xa = np.cross(up, d)
        nx = np.linalg.norm(xa)
        xa = xa / (nx if nx > 1e-12 else 1.0)
        ya = np.cross(d, xa)
        self._W = np.stack([xa, ya, d])
        self._t = -self._W.dot(pos)
        c = math.cos(self.camera_rotation)
        s = math.sin(self.camera_rotation)
        self._R2 = np.array([[c, -s], [s, c]])
        self._focal = float(self.camera_focal) or 1.0
        self._pkey = key
        return self._W, self._t, self._R2, self._focal

    def project_many(self, pts):
        """(N,3) turtle 坐标 -> ((N,2) 屏幕uv, (N,) 是否在相机前方)"""
        W, t, R2, f = self._project_matrix()
        P = np.asarray(pts, float)
        if P.ndim == 1:
            P = P[None, :]
        P = P[:, [0, 2, 1]]
        pc = P.dot(W.T) + t
        z = pc[:, 2]
        if self.type == 1:
            safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
            uv = np.stack([f * pc[:, 0] / safe, f * pc[:, 1] / safe], 1)
            ok = z > 1e-9
        else:
            uv = np.stack([f * pc[:, 0], f * pc[:, 1]], 1)
            ok = np.ones(z.shape, dtype=bool)
        return uv.dot(R2.T), ok

    def _cull(self, sce):
        """非光栅路径的可见性剔除，返回新列表，原对象不动"""
        if not getattr(self, 'cull', True) or not sce:
            return sce
        try:
            n = len(sce)
            counts = np.fromiter((len(it[0]) for it in sce), np.int32, n)
            faces = np.nonzero(counts >= 3)[0]
            lines = np.nonzero(counts == 2)[0]
            kill = np.zeros(n, dtype=bool)
            cam = np.asarray(self.camera_position, float)

            if len(faces) and getattr(self, 'cull_backface', True) and self.type in (1, -1):
                c = counts[faces].astype(np.int64)
                flat = np.concatenate([np.asarray(sce[i][0], float) for i in faces])
                starts = np.concatenate(([0], np.cumsum(c)[:-1]))
                p0 = flat[starts]
                p1 = flat[starts + 1]
                p2 = flat[starts + 2]
                nrm = np.cross(p1 - p0, p2 - p0)
                centres = np.add.reduceat(flat, starts, axis=0) / c[:, None]
                if self.type == 1:
                    view = centres - cam
                else:
                    d = np.asarray(self.camera_direction, float)
                    view = np.broadcast_to(d, centres.shape)
                kill[faces[np.einsum('ij,ij->i', nrm, view) > 0]] = True

            if getattr(self, 'cull_frustum', True) and self.type in (1, -1):
                half_w = self.image_size[0] * 0.5 + self.cull_margin
                half_h = self.image_size[1] * 0.5 + self.cull_margin
                if len(faces):
                    c = counts[faces].astype(np.int64)
                    flat = np.concatenate([np.asarray(sce[i][0], float) for i in faces])
                    starts = np.concatenate(([0], np.cumsum(c)[:-1]))
                    uv, ok = self.project_many(flat)
                    inside = ok & (np.abs(uv[:, 0]) <= half_w) & (np.abs(uv[:, 1]) <= half_h)
                    vis = np.add.reduceat(inside.astype(np.int32), starts)
                    kill[faces[vis <= 0]] = True
                if len(lines):
                    m = np.concatenate([np.asarray(sce[i][0], float) for i in lines])
                    uv, ok = self.project_many(m)
                    uv = uv.reshape(-1, 2, 2)
                    ok = ok.reshape(-1, 2)
                    off = ((np.abs(uv[:, :, 0]) > half_w) | (np.abs(uv[:, :, 1]) > half_h))
                    kill[lines[np.all(off | (~ok), axis=1)]] = True

            if not kill.any():
                return sce
            return [it for it, k in zip(sce, kill.tolist()) if not k]
        except Exception:
            return sce

    # ---------------- 可变参数解析 ----------------
    def _parse_draw_args(self, args, kwargs):
        g = kwargs.get
        sce = args[0] if len(args) > 0 else g('sce', g('scene', None))
        ray = args[1] if len(args) > 1 else g('ray', g('ray_object', None))
        field = args[2] if len(args) > 2 else g('field', None)
        position = args[3] if len(args) > 3 else g('position', None)
        return sce, ray, field, position

    def _ensure_ray(self, r):
        return r if r is not None else _NullRay()

    def _enter_context(self, field, position):
        old_field = getattr(self, 'field', None)
        old_pos = self.camera_position
        old_key = getattr(self, '_pkey', None)
        if field is not None:
            self.field = field
        if position is not None:
            self.camera_position = list(position)
            self._pkey = None

        def restore():
            self.field = old_field
            self.camera_position = old_pos
            self._pkey = old_key
        return restore

    # ---------------- 力场快捷接口 ----------------
    def use_field(self, field):
        self.field = field
        return self

    def set_c(self, c):
        """快速设置全局光速（等价 force_field.c0）"""
        from .force import force_field
        if self.field is None:
            self.field = force_field(c0=c)
        self.field.c0 = float(c)
        return self

    # ---------------- 光栅：反向光线追踪 ----------------
    def grating(self, *args, **kwargs):
        """[0]face [1]ray_object [2]field [3]position，后三者可省"""
        face, ray_object, field, position = self._parse_draw_args(args, kwargs)
        if face is None:
            return self.image
        restore = self._enter_context(field, position)
        try:
            from .raster import tracer
            img = tracer(self).prepare(face).render(ray_object)
            rgb = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            self.image = rgb[:, :, ::-1]
            self._blit(rgb)
        finally:
            restore()
        return self.image

    def grating_cv2(self, *args, **kwargs):
        """[0]face [1]ray_object [2]field [3]position，后三者可省"""
        face, ray_object, field, position = self._parse_draw_args(args, kwargs)
        if face is None:
            return self.image
        restore = self._enter_context(field, position)
        try:
            from .raster import tracer
            img = tracer(self).prepare(face).render(ray_object)
            rgb = (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
            self.image = rgb[:, :, ::-1]
        finally:
            restore()
        return self.image

    def _blit(self, rgb):
        """把整帧贴回 turtle 画布中心。

        turtle 的画布坐标原点就是世界原点 (0,0)，所以锚在 (0,0) 即画面正中。
        raster 渲染时已把屏幕行号翻成 +y 朝上，与 turtle 世界坐标一致，无需再翻转。
        """
        try:
            import turtle as _t
            from PIL import Image, ImageTk
            cv = _t.getscreen().getcanvas()
            photo = ImageTk.PhotoImage(
                Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8)))
            if self._blit_item is None:
                self._blit_item = cv.create_image(0, 0, anchor='center',
                                                  image=photo)
            else:
                cv.itemconfig(self._blit_item, image=photo)
            cv.coords(self._blit_item, 0, 0)
            cv.tag_raise(self._blit_item)
            self._blit_photo = photo
            cv.update_idletasks()
        except Exception as e:
            print('[turtleGL] blit skipped: %s' % e)

