"""Regenerate results/lane_detection/lane_detection.png and print the lateral error.

Run from the `course/code` folder:
    python -m tests.lane_detection.make_results_figure [path/to/model.pth]
Defaults to the model trained in exercises/lane_detection/lane_segmentation.ipynb.
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from exercises.lane_detection.lane_detector import LaneDetector

model_path = sys.argv[1] if len(sys.argv) > 1 else "exercises/lane_detection/fastai_model.pth"
base = "../data/Town04_Clear_Noon_09_09_2020_14_57_22_frame_625_validation_set"
out = "../../results/lane_detection/lane_detection.png"

ld = LaneDetector(model_path=model_path)
img = ld.read_imagefile_to_array(base + ".png")
left_poly, right_poly, prob_left, prob_right = ld.get_fit_and_probs(img)

# Ground truth boundaries, world frame -> road frame
boundary = np.loadtxt(base + "_boundary.txt")
trafo_world_to_road = ld.cg.trafo_cam_to_road @ np.loadtxt(base + "_trafo.txt")
def to_road(points):
    return (trafo_world_to_road @ np.c_[points, np.ones(len(points))].T).T
gt_left, gt_right = to_road(boundary[:, :3]), to_road(boundary[:, 3:])

for name, gt, poly in [("left", gt_left, left_poly), ("right", gt_right, right_poly)]:
    x, y = gt[:, 2], -gt[:, 0]
    near = (x > 3) & (x < 40)
    print(f"{name}: mean abs lateral error 3-40 m = {np.abs(poly(x[near]) - y[near]).mean():.3f} m")

fig, ax = plt.subplots(1, 3, figsize=(18, 4))
ax[0].imshow(img); ax[0].set_title("Camera image"); ax[0].axis("off")
ax[1].imshow(prob_left + prob_right); ax[1].set_title("Predicted lane boundary probability"); ax[1].axis("off")
xs = np.arange(0, 60, 1)
ax[2].plot(gt_left[:, 2], -gt_left[:, 0], c="C0", label="ground truth left")
ax[2].plot(gt_right[:, 2], -gt_right[:, 0], c="C1", label="ground truth right")
ax[2].plot(xs, left_poly(xs), "--", c="C0", label="detected left")
ax[2].plot(xs, right_poly(xs), "--", c="C1", label="detected right")
ax[2].set_xlim(0, 60); ax[2].set_ylim(-5, 5)
ax[2].set_xlabel("x forward (m)"); ax[2].set_ylabel("y left (m)")
ax[2].set_title("Fitted lane polynomials (road frame)"); ax[2].legend(fontsize=8)
plt.tight_layout()
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=110)
print("saved", out)
