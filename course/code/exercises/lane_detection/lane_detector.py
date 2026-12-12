from .camera_geometry import CameraGeometry
import numpy as np
import cv2
import torch


class LaneDetector():
    # Argument order matches CalibratedLaneDetector, which calls super().__init__(cam_geom, model_path)
    def __init__(self, cam_geom=CameraGeometry(), model_path='./fastai_model.pth', prob_thresh=0.3):
        self.cg = cam_geom
        self.cut_v, self.grid = self.cg.precompute_grid()
        self.prob_thresh = prob_thresh
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # The training notebook saves the whole model object, so weights_only must be False
        self.model = torch.load(model_path, map_location=self.device, weights_only=False).to(self.device)
        self.model.eval()

    def read_imagefile_to_array(self, filename):
        image = cv2.imread(filename)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
    
    def detect_from_file(self, filename):
        img_array = self.read_imagefile_to_array(filename)
        return self.detect(img_array)

    def detect(self, img_array):
        """
        Detects which pixels are part of a lane boundary.

        Parameters
        ----------
        img_array : array_like, shape (image_height,image_width)
            Image as a numpy array

        Returns:
        --------
        background, prob_left, prob_right: Each one array_like, shape (image_height,image_width)
            Probability maps. For example
            prob_left[v,u] = probability(pixel (u,v) is part of left lane boundary)
        """
        with torch.no_grad():
            x = img_array.transpose(2, 0, 1).astype("float32") / 255
            x = torch.from_numpy(x).unsqueeze(0).to(self.device)
            probs = torch.softmax(self.model(x), dim=1)[0].cpu().numpy()
        background, left, right = probs[0], probs[1], probs[2]
        return background, left, right

    def fit_poly(self, probs):
        """ 
        Fits a polynomial of order 3 to the lane boundary.
        
        Parameters
        ----------
        probs : array_like, shape (image_height,image_width)
            Probability for each pixel that it shows a lane boundary

        Returns:
        --------
        poly: numpy.poly1d
            numpy poly1d object representing the lane boundary as a polynomial.
            The polynomial is y(x)=c0+c1*x+c2*x**2+c3*x**3, where x is the forward
            direction along the road in meters and y is the sideways direction.
            Hint:
            You will want to use self.grid here. 
            self.grid[:,0] contains all x values
            self.grid[:,1] contains all y values
            np.ravel(probs[self.cut_v:, :]) contains all probability values.
        """
        # Only pixels below cut_v are in the grid (closer than the grid distance).
        probs_flat = np.ravel(probs[self.cut_v:, :])
        mask = probs_flat > self.prob_thresh
        if mask.sum() < 4:
            # Not enough lane pixels for a cubic fit: return a zero polynomial
            return np.poly1d(np.zeros(4))
        # Weighted least squares: confident pixels count more
        coeffs = np.polyfit(self.grid[:, 0][mask], self.grid[:, 1][mask], deg=3, w=probs_flat[mask])
        return np.poly1d(coeffs)

    def __call__(self, image):
        if isinstance(image, str):
            image = self.read_imagefile_to_array(image)
        left_poly, right_poly, _, _ = self.get_fit_and_probs(image)
        return left_poly, right_poly

    def get_fit_and_probs(self, img):
        _, left, right = self.detect(img)
        left_poly = self.fit_poly(left)
        right_poly = self.fit_poly(right)
        return left_poly, right_poly, left, right

    
