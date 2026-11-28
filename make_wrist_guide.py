"""Printable wrist angle guide (US Letter, 300 dpi) -> wrist_angle_guide.png"""
import cv2
import numpy as np

W, H, MM = 2550, 3300, 300 / 25.4          # page size in pixels, pixels per mm
img = np.full((H, W, 3), 255, np.uint8)
font = cv2.FONT_HERSHEY_SIMPLEX
# wrist dot, 55 mm above the bottom edge
cx, cy = W // 2, H - int(55 * MM)

# forearm line from the dot to the bottom of the page
cv2.line(img, (cx, cy), (cx, H), (0, 0, 0), 10)
for a in (-30, -20, -10, 0, 10, 20, 30):
    # end point of a 180 mm line at angle a (0 = straight up)
    r = np.radians(a)
    end = (int(cx + 180 * MM * np.sin(r)), int(cy - 180 * MM * np.cos(r)))
    cv2.line(img, (cx, cy), end, (0, 0, 0), 10 if a == 0 else 5, cv2.LINE_AA)
    label = "0" if a == 0 else f"{abs(a)}{'R' if a > 0 else 'L'}"
    cv2.putText(img, label, (end[0] - 50, end[1] - 25), font, 2.5, (0, 0, 0), 6, cv2.LINE_AA)
cv2.circle(img, (cx, cy), 30, (0, 0, 255), -1)

# reference line at the top, to line the paper up with the keyboard
y = int(12 * MM)
cv2.line(img, (int(15 * MM), y), (W - int(15 * MM), y), (0, 0, 0), 6)
cv2.putText(img, "keep this line parallel to the keyboard's front edge", (int(15 * MM), y + 90), font, 1.8, (0, 0, 0), 4, cv2.LINE_AA)
cv2.putText(img, "wrist center on red dot", (cx + 60, cy + 110), font, 1.6, (0, 0, 0), 4, cv2.LINE_AA)
cv2.putText(img, "forearm along this line", (cx + 60, cy + 190), font, 1.6, (0, 0, 0), 4, cv2.LINE_AA)
cv2.imwrite("wrist_angle_guide.png", img)
