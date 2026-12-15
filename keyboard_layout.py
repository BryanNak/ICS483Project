# key positions in mm, the key logger, and the one-time keyboard registration
# markers: 4x4 ArUco IDs 0-3 from https://chev.me/arucogen/, taped around the keyboard
# run once with: python keyboard_layout.py register (click 9 keys, saves keyboard_calib.json)

import json
import sys

import cv2
import depthai as dai
import numpy as np
from pynput import keyboard

import camera

# mm between neighboring keys (0.75 inch, the standard key spacing)
UNIT = 19.05
# finger numbers used everywhere: 0 = L_pinky up to 9 = R_pinky, left to right across the keyboard
FINGERS = ["L_pinky", "L_ring", "L_middle", "L_index", "L_thumb", "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky"]


# adds one row of keys to LAYOUT, from left to right
# "tab:1.5" = a key 1.5 keys wide, a key without ":" is 1 key wide, "_" = empty gap
def add_row(row, keys, start=0.0):
    # x = left edge of the next key, in key widths
    x = start
    for item in keys.split():
        # "tab:1.5" splits into name "tab" and width "1.5", "q" into name "q" and width ""
        name, _, width = item.partition(":")
        if width == "":
            width = 1.0
        else:
            width = float(width)
        if name != "_":
            # cx, cy = key center, w, h = key size, all in mm (row r spans r to r + 1 key units)
            LAYOUT[name] = {"cx": (x + width / 2) * UNIT, "cy": (row + 0.5) * UNIT, "w": width * UNIT, "h": UNIT}
        x += width


# US ANSI keyboard in mm: (0, 0) = top-left of the ` key, x right, y toward me
LAYOUT = {}
add_row(0, "` 1 2 3 4 5 6 7 8 9 0 - = backspace:2")
add_row(1, "tab:1.5 q w e r t y u i o p [ ] \\:1.5")
add_row(2, "caps_lock:1.75 a s d f g h j k l ; ' enter:2.25")
add_row(3, "shift:2.25 z x c v b n m , . / shift_r:2.75")
add_row(4, "ctrl:1.25 cmd:1.25 alt:1.25 space:6.25 alt_r:1.25 cmd_r:1.25 menu:1.25 ctrl_r:1.25")


# the 4 corners of a key in mm, going around: top-left, top-right, bottom-right, bottom-left
def key_corners(name):
    k = LAYOUT[name]
    x0 = k["cx"] - k["w"] / 2
    x1 = k["cx"] + k["w"] / 2
    y0 = k["cy"] - k["h"] / 2
    y1 = k["cy"] + k["h"] / 2
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


# apply homography H to (N, 2) points, keyboard mm in, image pixels out
def mm_to_pixels(H, points):
    # turn each (x, y) into (x, y, 1), "homogeneous coordinates"
    points = np.column_stack([points, np.ones(len(points))])
    # multiply every point by H (points as rows, so times H transposed)
    points = points @ H.T
    # divide x and y by the 3rd value (2: keeps it a column so it divides both)
    return points[:, :2] / points[:, 2:]


# the inverse of H goes the other way, image pixels in, keyboard mm out
def pixels_to_mm(H, points):
    return mm_to_pixels(np.linalg.inv(H), points)


# outline a key on the image (red by default, OpenCV colors are BGR)
def draw_key(image, H, name, color=(0, 0, 255)):
    # polylines needs whole pixel numbers
    corners = mm_to_pixels(H, key_corners(name)).astype(np.int32)
    # True closes the shape (last corner back to the first), 2 = line thickness
    cv2.polylines(image, [corners], True, color, 2)


# key logger

# macOS key code of each key, using the physical key means Shift+1 is still "1"
# codes from Apple's Carbon Events.h (like kVK_ANSI_A = 0x00 and kVK_Return = 0x24)
MAC_KEY_CODES = {
    0x00: "a",
    0x01: "s",
    0x02: "d",
    0x03: "f",
    0x04: "h",
    0x05: "g",
    0x06: "z",
    0x07: "x",
    0x08: "c",
    0x09: "v",
    0x0B: "b",
    0x0C: "q",
    0x0D: "w",
    0x0E: "e",
    0x0F: "r",
    0x10: "y",
    0x11: "t",
    0x12: "1",
    0x13: "2",
    0x14: "3",
    0x15: "4",
    0x16: "6",
    0x17: "5",
    0x18: "=",
    0x19: "9",
    0x1A: "7",
    0x1B: "-",
    0x1C: "8",
    0x1D: "0",
    0x1E: "]",
    0x1F: "o",
    0x20: "u",
    0x21: "[",
    0x22: "i",
    0x23: "p",
    0x24: "enter",
    0x25: "l",
    0x26: "j",
    0x27: "'",
    0x28: "k",
    0x29: ";",
    0x2A: "\\",
    0x2B: ",",
    0x2C: "/",
    0x2D: "n",
    0x2E: "m",
    0x2F: ".",
    0x30: "tab",
    0x31: "space",
    0x32: "`",
    0x33: "backspace",
    0x35: "esc",
    0x36: "cmd_r",
    0x37: "cmd",
    0x38: "shift",
    0x39: "caps_lock",
    0x3A: "alt",
    0x3B: "ctrl",
    0x3C: "shift_r",
    0x3D: "alt_r",
    0x3E: "ctrl_r",
}


# pynput gives a key object, this turns it into a name from MAC_KEY_CODES
def key_name(key):
    # special keys like shift and space keep their key code in .value
    if isinstance(key, keyboard.Key):
        key = key.value
    # .vk is the key code, a key missing from the table gets a name like "code_96"
    return MAC_KEY_CODES.get(key.vk, f"code_{key.vk}")


# logs key presses and releases in the background, timed with the camera's clock (dai.Clock)
class KeyLogger:
    def __init__(self):
        # one (time, "down" or "up", key name) per event
        self.events = []
        # keys that are down right now
        self.held = set()
        # the listener runs in its own thread and calls on_press / on_release for every key
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release)
        listener.start()

    def on_press(self, key):
        name = key_name(key)
        # holding a key auto-repeats, only keep the first press
        if name not in self.held:
            self.held.add(name)
            self.events.append((dai.Clock.now().total_seconds(), "down", name))

    def on_release(self, key):
        name = key_name(key)
        self.held.discard(name)
        self.events.append((dai.Clock.now().total_seconds(), "up", name))


# define aruco dictionary and detector
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR = cv2.aruco.ArucoDetector(ARUCO)


# returns {marker id: (4, 2) corner pixels} for every marker found in the image
def find_markers(image):
    # the 3rd output is the rejected candidates, not needed
    corners, ids, _ = DETECTOR.detectMarkers(image)
    markers = {}
    # ids is None when no marker was found
    if ids is None:
        return markers
    for i in range(len(ids)):
        # ids is an (N, 1) array, so ids[i][0] is the i-th marker's number
        marker_id = int(ids[i][0])
        # corners come as a (1, 4, 2) array per marker
        markers[marker_id] = corners[i].reshape(4, 2)
    return markers


# refit H from the markers, so it follows the keyboard if it moved
def homography_from_markers(image, calib):
    # match each detected corner (pixels) with its saved position (mm)
    points_mm = []
    points_px = []
    for marker_id, corners in find_markers(image).items():
        points_mm.extend(calib["marker_corners_mm"][str(marker_id)])
        points_px.extend(corners)
    # the 2nd output marks which points fit well, not needed
    H, _ = cv2.findHomography(np.array(points_mm), np.array(points_px))
    return H


# keyboard registration

# keys spread over the whole keyboard (corners and middle) so the fit is good everywhere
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

    # OpenCV calls this for every mouse event in the window, only left clicks are kept
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.setMouseCallback("register", on_mouse)
    while len(clicks) < len(CLICK_KEYS):
        cv2.setWindowTitle("register", f"click the center of: {CLICK_KEYS[len(clicks)]}")
        # waitKey also lets the window handle the clicks
        cv2.waitKey(20)

    # 3. fit H from key centers (mm) to clicks (pixels), then save the marker corners in mm
    centers = []
    for name in CLICK_KEYS:
        centers.append([LAYOUT[name]["cx"], LAYOUT[name]["cy"]])
    # findHomography needs float arrays, the clicks are whole pixels
    H, _ = cv2.findHomography(np.array(centers), np.array(clicks, dtype=float))
    markers = {}
    for marker_id, corners in find_markers(image).items():
        # JSON needs string keys and plain lists
        markers[str(marker_id)] = pixels_to_mm(H, corners).tolist()
    with open("keyboard_calib.json", "w") as f:
        json.dump({"marker_corners_mm": markers}, f, indent=1)

    # 4. outline every key to check by eye
    for name in LAYOUT:
        draw_key(image, H, name, (0, 255, 255))
    cv2.imwrite("keyboard_calib.jpg", image)
    print("Saved keyboard_calib.json, check keyboard_calib.jpg")


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        print("usage: python keyboard_layout.py register")
