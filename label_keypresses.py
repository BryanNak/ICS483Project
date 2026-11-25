"""
label_keypresses.py - label by hand which finger pressed each key (the answer key).

    python label_keypresses.py sessions/s01
    python label_keypresses.py sessions/c01 colemak     (Colemak sessions: run ONCE before labeling)

For every press in keys.csv it shows the video frame of the press, with the pressed key outlined
in red and MediaPipe's fingertips numbered 0 (left pinky) ... 9 (right pinky). The numbers are only
a reading aid: label the finger you SEE pressing the key.
Keys: 0-9 = finger (then the next press), a / d = one frame earlier / later, b = previous press,
q = quit. labels.csv is saved after every label; running again continues where you stopped.

Colemak: kanata (the remapping program) sends a different key than the one under my finger
(physical E sends "f"), and the key logger records what is sent. `colemak` copies keys.csv to
keys_logged.csv and rewrites keys.csv with the PHYSICAL keys. The mapping is the colemakDH layer
of my kanata config (ANSI "angle mod": physical z x c v b n m send x c d v z k h).
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hands import detect_hands, fingertips, load_hand_detector
from keyboard_layout import FINGERS, draw_key

PHYSICAL = "q w e r t y u i o p a s d f g h j k l ; ' z x c v b n m , . /".split()
SENT     = "q w f p b j l u y ; a r s t g m n e i o ' x c d v z k h , . /".split()
SENT_TO_PHYSICAL = dict(zip(SENT, PHYSICAL))


def colemak_to_physical(folder):
    if not (folder / "keys_logged.csv").exists():
        shutil.copy(folder / "keys.csv", folder / "keys_logged.csv")
    keys = pd.read_csv(folder / "keys_logged.csv", dtype={"time": str, "key": str}, keep_default_na=False)
    keys["key"] = [SENT_TO_PHYSICAL.get(key, key) for key in keys["key"]]
    keys.to_csv(folder / "keys.csv", index=False)


def main():
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["colemak"]:
        colemak_to_physical(folder)
        return

    H = np.array(json.load(open(folder / "meta.json"))["keyboard_H"])
    keys = pd.read_csv(folder / "keys.csv", dtype={"time": str, "key": str}, keep_default_na=False)
    presses = keys[keys["type"] == "down"].reset_index(drop=True)
    labels_path = folder / "labels.csv"
    labels = pd.read_csv(labels_path)["finger"].tolist() if labels_path.exists() else []
    detector = load_hand_detector()

    current, offset = len(labels), 0           # start at the first unlabeled press
    while current < len(presses):
        press = presses.loc[current]
        image = cv2.imread(str(folder / "rgb" / f"{max(press['frame'] + offset, 0):06d}.jpg"))
        draw_key(image, H, press["key"])
        for finger, (x, y) in enumerate(fingertips(detect_hands(detector, image))):
            if not np.isnan(x):
                cv2.putText(image, str(finger), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(image, f"press {current}/{len(presses)}  key {press['key']}  frame offset {offset:+d}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("label", image)

        k = chr(cv2.waitKey(0) & 0xFF)
        if k.isdigit():
            if current < len(labels):                      # relabel (after going back with b)
                labels[current] = int(k)
            else:
                labels.append(int(k))
            current, offset = current + 1, 0
            table = presses.loc[:len(labels) - 1, ["time", "key", "frame"]].assign(finger=labels)
            table["finger_name"] = [FINGERS[f] for f in labels]
            table.rename_axis("press").to_csv(labels_path)
        elif k == "a":
            offset -= 1
        elif k == "d":
            offset += 1
        elif k == "b":
            current, offset = max(current - 1, 0), 0
        elif k == "q":
            break


if __name__ == "__main__":
    main()
