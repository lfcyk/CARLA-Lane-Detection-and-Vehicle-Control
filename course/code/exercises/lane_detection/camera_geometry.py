import numpy as np

def get_intrinsic_matrix(field_of_view_deg, image_width, image_height):
    """
    Returns intrinsic matrix K.
    """
    # For our Carla camera alpha_u = alpha_v = alpha
    # alpha can be computed given the cameras field of view via
    field_of_view_rad = field_of_view_deg * np.pi/180
    alpha = (image_width / 2.0) / np.tan(field_of_view_rad / 2.)
    # TODO step 1: Complete this function
    K = np.zeros((3,3))
    K[0,0] = K[1,1] = alpha
    K[0,2] = image_width/2
    K[1,2] = image_height/2
    K[2,2] = 1
    return K

def project_polyline(polyline_world, trafo_world_to_cam, K):
    """
    Returns array uv which contains the pixel coordinates of the polyline.

    Parameters
    ----------
    polyline_world : array_like, shape (M,3)
        Each row of this array is a vertex (x,y,z) of the polyline.
    trafo_world_to_cam : array_like, shape (4,4)
        Transformation matrix, that maps vectors (x_world, y_world, z_world, 1) 
        to vectors (x_cam, y_cam, z_cam, 1).
    K: array_like, shape (3,3)
        Intrinsic matrix of  the camera.   
    
    Returns:
    --------
    uv : ndarray, shape (M,2)
        Pixel coordinates of the projected polyline
        First column is u, second column is v
    """
    # TODO step 1: Write this function
    M = polyline_world.shape[0]
    h = np.ones((M, 1))
    polyline_world_h = np.hstack((polyline_world,h))
    polyline_cam = (trafo_world_to_cam @ polyline_world_h.T).T 
    xyz_cam = polyline_cam[:,:3]
    uv = (K @ xyz_cam.T).T
    z = uv[:,2:3]
    uv = uv[:,:2] / z
    return uv
                                      


class CameraGeometry(object):
    def __init__(self, height=1.3, yaw_deg=0, pitch_deg=-5, roll_deg=0, image_width=1024, image_height=512, field_of_view_deg=45):
        # scalar constants
        self.height = height
        self.pitch_deg = pitch_deg
        self.roll_deg = roll_deg
        self.yaw_deg = yaw_deg
        self.image_width = image_width
        self.image_height = image_height
        self.field_of_view_deg = field_of_view_deg
        # camera intriniscs and extrinsics
        self.intrinsic_matrix = get_intrinsic_matrix(field_of_view_deg, image_width, image_height)
        self.inverse_intrinsic_matrix = np.linalg.inv(self.intrinsic_matrix)
        ## Note that "rotation_cam_to_road" has the math symbol R_{rc} in the book
        yaw = np.deg2rad(yaw_deg)
        pitch = np.deg2rad(pitch_deg)
        roll = np.deg2rad(roll_deg)
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        rotation_road_to_cam = np.array([[cr*cy+sp*sr*sy, cr*sp*sy-cy*sr, -cp*sy],
                                            [cp*sr, cp*cr, sp],
                                            [cr*sy-cy*sp*sr, -cr*cy*sp -sr*sy, cp*cy]])
        self.rotation_cam_to_road = rotation_road_to_cam.T # for rotation matrices, taking the transpose is the same as inversion

        # TODO step 2: replace the 'None' values in the following code with correct expressions
        
        # The camera sits `height` meters above the road. Road frame y points down,
        # so the camera origin is at y = -height in the road frame.
        self.translation_cam_to_road = np.array([0, -self.height, 0])
        self.trafo_cam_to_road = np.eye(4)
        self.trafo_cam_to_road[0:3, 0:3] = self.rotation_cam_to_road
        self.trafo_cam_to_road[0:3, 3] = self.translation_cam_to_road
        # compute vector nc. Note that R_{rc}^T = R_{cr}
        # The road normal is the y axis of the road frame, expressed in camera coordinates.
        self.road_normal_camframe = self.rotation_cam_to_road.T @ np.array([0, 1, 0])


    def camframe_to_roadframe(self,vec_in_cam_frame):
        return self.rotation_cam_to_road @ vec_in_cam_frame + self.translation_cam_to_road

    def uv_to_roadXYZ_camframe(self,u,v):
        """
        Inverse perspective mapping from pixel coordinates to 3d coordinates.
        
        Parameters
        ----------
        u,v: Both float
            Pixel coordinates of some part of the road.
        
        Returns:
        --------
        XYZ: array_like, shape(3,)
            Three dimensional point in the camera reference frame that lies on the road
            and was mapped by the camera to pixel coordinates u,v
        """
        # Back-project the pixel to a viewing ray, then scale it so that it
        # hits the road plane n^T r = h (camera is h above the road).
        uv_hom = np.array([u, v, 1])
        Kinv_uv = self.inverse_intrinsic_matrix @ uv_hom
        denominator = self.road_normal_camframe.dot(Kinv_uv)
        return self.height * Kinv_uv / denominator
    
    def uv_to_roadXYZ_roadframe(self,u,v):
        r_camframe = self.uv_to_roadXYZ_camframe(u,v)
        return self.camframe_to_roadframe(r_camframe)

    def uv_to_roadXYZ_roadframe_iso8855(self,u,v):
        X,Y,Z = self.uv_to_roadXYZ_roadframe(u,v)
        return np.array([Z,-X,-Y]) # read book section on coordinate systems to understand this

    def precompute_grid(self,dist=60):
        """
        Precomputes a grid that will be used for polynomial fitting at a later stage.

        Parameters
        ----------
        dist : float
            Distance thereshold in meters. For the grid, only pixel coordinates [u,v]
            are considered that depict parts of the road plane that are no more than
            a distance `dist` away along the road.
        
        Returns:
        --------
        cut_v: float
            Threshold for the pixel coordinate v, that corresponds to the `dist`input.

        grid: array_like, shape (M,2)
            A list of x,y coordinates. Each element corresponds to the x-y coordinates
            of one pixel [u,v] (v>cut_v).
        """
        cut_v = int(self.compute_minimum_v(dist=dist)+1)
        # Map every pixel below cut_v to its (x, y) position on the road in ISO 8855 coordinates.
        xy = []
        for v in range(cut_v, self.image_height):
            for u in range(self.image_width):
                X, Y, Z = self.uv_to_roadXYZ_roadframe_iso8855(u, v)
                xy.append(np.array([X, Y]))
        grid = np.array(xy)
        return cut_v, grid

    def compute_minimum_v(self, dist):
        """
        Find cut_v such that pixels with v<cut_v are irrelevant for polynomial fitting.
        Everything that is further than `dist` along the road is considered irrelevant.
        """        
        trafo_road_to_cam = np.linalg.inv(self.trafo_cam_to_road)
        point_far_away_on_road = trafo_road_to_cam @ np.array([0,0,dist,1])
        uv_vec = self.intrinsic_matrix @ point_far_away_on_road[:3]
        uv_vec /= uv_vec[2]
        cut_v = uv_vec[1]
        return cut_v