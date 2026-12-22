import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Exact axial distances
# ---------------------------------------------------------
thicknesses_mm = [
    # put thicknesses here
]
PATH = "tools/input.png"
ROT = 0  # degrees

total_vertex_length_mm = sum(thicknesses_mm)  # 158.876 mm
print(f"Total axial length: {total_vertex_length_mm:.3f} mm")

# ---------------------------------------------------------
# 2. Load image & locate optical axis
# ---------------------------------------------------------
img_raw = cv2.imread(PATH, cv2.IMREAD_GRAYSCALE)
h, w = img_raw.shape[:2]
mat = cv2.getRotationMatrix2D((w // 2, h // 2), ROT, 1.0)
img = cv2.warpAffine(img_raw, mat, (w, h))
if img is None:
    raise FileNotFoundError("Place image in the working directory.")

# Binary inverted mask (dark ink = 255, white background = 0)
_, bw = cv2.threshold(img, 200, 255, cv2.THRESH_BINARY_INV)

# The optical axis is the row with the highest number of dark pixels
row_counts = bw.sum(axis=1)
y_axis = int(np.argmax(row_counts))
print(f"Detected optical axis at y = {y_axis} px")

# ---------------------------------------------------------
# 3. Interactive calibration & diameter measurement
# ---------------------------------------------------------
# Click order:
#   1) Front vertex (where the first surface hits the optical axis)
#   2) Rear vertex (where the last surface hits the optical axis)
#   Then pairs of clicks (top edge, bottom edge) for each element/group.
fig, ax = plt.subplots(figsize=(12, 5))
ax.imshow(img, cmap="gray")
ax.axhline(y_axis, color="cyan", linestyle="--", linewidth=0.8, label="Optical axis")
ax.set_title(
    "Click: (1) Front vertex, (2) Rear vertex, then top/bottom pairs per element.\n"
    "Press Enter when done."
)
ax.legend()

pts = plt.ginput(n=-1, timeout=0)
plt.close(fig)

if len(pts) < 4:
    raise ValueError("Need at least 2 calibration clicks and 1 top/bottom pair.")

# Horizontal pixel distance between front and rear vertices
px_span = abs(pts[1][0] - pts[0][0])
mm_per_px = total_vertex_length_mm / px_span
print(f"Scale: {px_span:.2f} px = {total_vertex_length_mm:.3f} mm -> {mm_per_px:.4f} mm/px\n")

# Measure each element from pairs of (top, bottom) clicks
element_pts = pts[2:]
print(f"{'Element':<10} {'Height (px)':>12} {'Diameter (mm)':>15}")
print("-" * 39)
for i in range(0, len(element_pts) - 1, 2):
    y1, y2 = element_pts[i][1], element_pts[i + 1][1]
    h_px = abs(y2 - y1)
    d_mm = h_px * mm_per_px
    print(f"E{i//2 + 1:<9} {h_px:>12.2f} {d_mm:>15.2f}")
