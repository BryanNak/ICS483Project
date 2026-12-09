"""Key positions in mm, the key logger, and the one-time keyboard registration.

    python keyboard_layout.py register    click 9 keys -> keyboard_calib.json

Markers: 4x4 ArUco IDs 0-3 from https://chev.me/arucogen/, taped around the keyboard.

Simplified after recording and never run; the version that recorded the data is in backup_old_code/.
"""
import json
import sys

import cv2
import depthai as dai
import numpy as np
from pynput import keyboard

import camera

UNIT = 19.05            # mm between neighboring keys
FINGERS = ["L_pinky", "L_ring", "L_middle", "L_index", "L_thumb",
           "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky"]


def add_row(row, keys, start=0.0):
    """"tab:1.5" = key 1.5 units wide, "_" = empty gap."""
    x = start
    for item in keys.split():
        name, _, width = item.partition(":")
        width = float(width or 1)
        if name != "_":
            LAYOUT[name] = {"cx": (x + width / 2) * UNIT, "cy": (row + 0.5) * UNIT,
                            "w": width * UNIT, "h": UNIT}
        x += width


# US ANSI keyboard in mm: (0, 0) = top-left of the ` key, x right, y toward me
LAYOUT = {}
add_row(-1.5, "esc _ f1 f2 f3 f4 _:0.5 f5 f6 f7 f8 _:0.5 f9 f10 f11 f12")
add_row(0, "` 1 2 3 4 5 6 7 8 9 0 - = backspace:2")
add_row(1, "tab:1.5 q w e r t y u i o p [ ] \\:1.5")
add_row(2, "caps_lock:1.75 a s d f g h j k l ; ' enter:2.25")
add_row(3, "shift:2.25 z x c v b n m , . / shift_r:2.75")
add_row(4, "ctrl:1.25 cmd:1.25 alt:1.25 space:6.25 alt_r:1.25 cmd_r:1.25 menu:1.25 ctrl_r:1.25")
add_row(0, "insert home page_up", start=15.25)
add_row(1, "delete end page_down", start=15.25)
add_row(3, "up", start=16.25)
add_row(4, "left down right", start=15.25)


def key_corners(name):
    k = LAYOUT[name]
    x0, x1 = k["cx"] - k["w"] / 2, k["cx"] + k["w"] / 2
    y0, y1 = k["cy"] - k["h"] / 2, k["cy"] + k["h"] / 2
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def mm_to_pixels(H, points):
    """Apply homography H to (N, 2) points."""
    # homogeneous coordinates: append 1, multiply by H, divide by the 3rd value
    points = np.column_stack([points, np.ones(len(points))]) @ H.T
    return points[:, :2] / points[:, 2:]


def pixels_to_mm(H, points):
    return mm_to_pixels(np.linalg.inv(H), points)


def draw_key(image, H, name, color=(0, 0, 255)):
    corners = mm_to_pixels(H, key_corners(name)).astype(np.int32)
    cv2.polylines(image, [corners], True, color, 2)


# ----------------------------------------------------------------------------- key logger

# macOS key codes -> key names; using the physical key means Shift+1 is still "1"
MAC_KEY_CODES = {
    0x00: "a", 0x01: "s", 0x02: "d", 0x03: "f", 0x04: "h", 0x05: "g", 0x06: "z", 0x07: "x",
    0x08: "c", 0x09: "v", 0x0B: "b", 0x0C: "q", 0x0D: "w", 0x0E: "e", 0x0F: "r", 0x10: "y",
    0x11: "t", 0x12: "1", 0x13: "2", 0x14: "3", 0x15: "4", 0x16: "6", 0x17: "5", 0x18: "=",
    0x19: "9", 0x1A: "7", 0x1B: "-", 0x1C: "8", 0x1D: "0", 0x1E: "]", 0x1F: "o", 0x20: "u",
    0x21: "[", 0x22: "i", 0x23: "p", 0x24: "enter", 0x25: "l", 0x26: "j", 0x27: "'", 0x28: "k",
    0x29: ";", 0x2A: "\\", 0x2B: ",", 0x2C: "/", 0x2D: "n", 0x2E: "m", 0x2F: ".", 0x30: "tab",
    0x31: "space", 0x32: "`", 0x33: "backspace", 0x35: "esc", 0x36: "cmd_r", 0x37: "cmd",
    0x38: "shift", 0x39: "caps_lock", 0x3A: "alt", 0x3B: "ctrl", 0x3C: "shift_r", 0x3D: "alt_r",
    0x3E: "ctrl_r", 0x7B: "left", 0x7C: "right", 0x7D: "down", 0x7E: "up",
}


def key_name(key):
    # special keys (shift, space, ...) keep their key code in .value
    if isinstance(key, keyboard.Key):
        key = key.value
    return MAC_KEY_CODES.get(key.vk, f"code_{key.vk}")


class KeyLogger:
    """Logs key presses/releases in the background, timed with the camera's clock (dai.Clock).
    macOS: the terminal needs Input Monitoring permission."""

    def __init__(self):
        self.events = []        # (time, "down" or "up", key name)
        self.held = set()
        keyboard.Listener(on_press=self.on_press, on_release=self.on_release).start()

    def on_press(self, key):
        name = key_name(key)
        # holding a key auto-repeats; only keep the first press
        if name not in self.held:
            self.held.add(name)
            self.events.append((dai.Clock.now().total_seconds(), "down", name))

    def on_release(self, key):
        name = key_name(key)
        self.held.discard(name)
        self.events.append((dai.Clock.now().total_seconds(), "up", name))


# ----------------------------------------------------------------------------- markers

ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR = cv2.aruco.ArucoDetector(ARUCO)


def find_markers(image):
    """{marker id: 4 corner pixels}"""
    corners, ids, _ = DETECTOR.detectMarkers(image)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def homography_from_markers(image, calib):
    """Refit H from the markers, so it follows the keyboard if it moved."""
    # match each detected corner (pixels) with its saved position (mm)
    points_mm, points_px = [], []
    for marker_id, corners in find_markers(image).items():
        points_mm.extend(calib["marker_corners_mm"][str(marker_id)])
        points_px.extend(corners)
    H, _ = cv2.findHomography(np.array(points_mm), np.array(points_px))
    return H


# ----------------------------------------------------------------------------- registration

CLICK_KEYS = ["`", "backspace", "q", "p", "a", "enter", "shift", "/", "space"]


def register():
    # 1. grab a frame with the hands off the keyboard (space to take it)
    with dai.Pipeline() as pipeline:
        queue = camera.start_camera(pipeline)
        while True:
            image, _, _ = camera.read_frame(queue)
            cv2.imshow("register", image)
            if cv2.waitKey(1) == ord(" "):
                break

    # 2. click the center of each key in CLICK_KEYS (name shown in the title bar)
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.setMouseCallback("register", on_mouse)
    while len(clicks) < len(CLICK_KEYS):
        cv2.setWindowTitle("register", f"click the center of: {CLICK_KEYS[len(clicks)]}")
        cv2.waitKey(20)

    # 3. fit H from key centers (mm) -> clicks (pixels), then save the marker corners in mm
    centers = [[LAYOUT[k]["cx"], LAYOUT[k]["cy"]] for k in CLICK_KEYS]
    H, _ = cv2.findHomography(np.array(centers), np.array(clicks, dtype=float))
    markers = {str(i): pixels_to_mm(H, c).tolist() for i, c in find_markers(image).items()}
    with open("keyboard_calib.json", "w") as f:
        json.dump({"marker_corners_mm": markers}, f, indent=1)

    # 4. outline every key to check by eye
    for name in LAYOUT:
        draw_key(image, H, name, (0, 255, 255))
    cv2.imwrite("keyboard_calib.jpg", image)
    print("Saved keyboard_calib.json; check keyboard_calib.jpg")


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        print(__doc__)
