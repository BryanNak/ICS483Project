# draws the printable wrist angle guide (lines at 0, 10, 20 and 30 degrees), saves wrist_angle_guide.png

import cv2
import numpy as np

# US Letter page (8.5 x 11 inches) at 300 pixels per inch
W = 2550
H = 3300
# pixels per mm (300 pixels per inch, 25.4 mm per inch)
MM = 300 / 25.4
# white page, 3 color channels
img = np.full((H, W, 3), 255, np.uint8)
font = cv2.FONT_HERSHEY_SIMPLEX
# wrist dot, 55 mm above the bottom edge
cx = W // 2
cy = H - int(55 * MM)

# forearm line from the dot to the bottom of the page
cv2.line(img, (cx, cy), (cx, H), (0, 0, 0), 10)
for a in [-30, -20, -10, 0, 10, 20, 30]:
    # end point of a 180 mm line at angle a (0 = straight up)
    r = np.radians(a)
    # sin is the sideways part and cos the upward part, minus because image y grows downward
    end_x = int(cx + 180 * MM * np.sin(r))
    end_y = int(cy - 180 * MM * np.cos(r))
    end = (end_x, end_y)
    # the 0 line is thicker than the others
    if a == 0:
        thickness = 10
    else:
        thickness = 5
    # LINE_AA draws smooth edges
    cv2.line(img, (cx, cy), end, (0, 0, 0), thickness, cv2.LINE_AA)
    # labels look like "0", "10R" or "20L"
    if a == 0:
        label = "0"
    elif a > 0:
        label = f"{a}R"
    else:
        label = f"{-a}L"
    cv2.putText(img, label, (end[0] - 50, end[1] - 25), font, 2.5, (0, 0, 0), 6, cv2.LINE_AA)
# red wrist dot (OpenCV colors are BGR, thickness -1 fills the circle)
cv2.circle(img, (cx, cy), 30, (0, 0, 255), -1)

# reference line at the top, to line the paper up with the keyboard
y = int(12 * MM)
cv2.line(img, (int(15 * MM), y), (W - int(15 * MM), y), (0, 0, 0), 6)
cv2.putText(img, "keep this line parallel to the keyboard's front edge", (int(15 * MM), y + 90), font, 1.8, (0, 0, 0), 4, cv2.LINE_AA)
cv2.putText(img, "wrist center on red dot", (cx + 60, cy + 110), font, 1.6, (0, 0, 0), 4, cv2.LINE_AA)
cv2.putText(img, "forearm along this line", (cx + 60, cy + 190), font, 1.6, (0, 0, 0), 4, cv2.LINE_AA)
cv2.imwrite("wrist_angle_guide.png", img)
