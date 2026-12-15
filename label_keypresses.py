# hand-label which finger pressed each key
# usage: python label_keypresses.py sessions/s01
# Colemak sessions need this once first: python label_keypresses.py sessions/c01 colemak
# keys: 0-9 = finger, a/d = frame back/forward, b = previous press, q = quit
# saves after every label and picks up where you left off

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hands import detect_hands, fingertips, load_hand_detector
from keyboard_layout import FINGERS, draw_key

# my kanata Colemak-DH layer, the logger records the sent key and not the physical one
# the two lists line up, so pressing the physical "e" key sends "f"
PHYSICAL = "q w e r t y u i o p a s d f g h j k l ; ' z x c v b n m , . /".split()
SENT = "q w f p b j l u y ; a r s t g m n e i o ' x c d v z k h , . /".split()
SENT_TO_PHYSICAL = {}
for i in range(len(SENT)):
    SENT_TO_PHYSICAL[SENT[i]] = PHYSICAL[i]


# rewrite keys.csv with physical keys (the original is kept as keys_logged.csv)
def colemak_to_physical(folder):
    # only copy the first time, so running it twice doesn't overwrite the original log
    if not (folder / "keys_logged.csv").exists():
        shutil.copy(folder / "keys.csv", folder / "keys_logged.csv")
    # read everything as text, so times keep all their digits and no key name becomes NaN
    keys = pd.read_csv(folder / "keys_logged.csv", dtype={"time": str, "key": str}, keep_default_na=False)
    physical_keys = []
    for key in keys["key"]:
        # keys outside the letter area (space, shift, numbers) are the same in both layouts
        physical_keys.append(SENT_TO_PHYSICAL.get(key, key))
    keys["key"] = physical_keys
    keys.to_csv(folder / "keys.csv", index=False)


def main():
    folder = Path(sys.argv[1])
    if sys.argv[2:] == ["colemak"]:
        colemak_to_physical(folder)
        return

    with open(folder / "meta.json") as f:
        H = np.array(json.load(f)["keyboard_H"])
    keys = pd.read_csv(folder / "keys.csv", dtype={"time": str, "key": str}, keep_default_na=False)
    # only key presses, not releases, numbered from 0
    presses = keys[keys["type"] == "down"].reset_index(drop=True)
    labels_path = folder / "labels.csv"
    # labels = list of finger numbers so far, one per press
    if labels_path.exists():
        labels = pd.read_csv(labels_path)["finger"].tolist()
    else:
        labels = []
    detector = load_hand_detector()

    # start at the first unlabeled press
    current = len(labels)
    # how many frames before (-) or after (+) the press frame I'm looking at
    offset = 0
    while current < len(presses):
        press = presses.loc[current]
        # max with 0 so stepping back from the first frames doesn't ask for a negative frame number
        frame = max(press["frame"] + offset, 0)
        image = cv2.imread(str(folder / "rgb" / f"{frame:06d}.jpg"))
        # outline the pressed key in red
        draw_key(image, H, press["key"])
        # number the fingertips as a reading aid (label what you actually see)
        tips = fingertips(detect_hands(detector, image))
        for finger in range(10):
            x, y = tips[finger]
            # NaN when MediaPipe didn't find that hand
            if not np.isnan(x):
                cv2.putText(image, str(finger), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(image, f"press {current}/{len(presses)}  key {press['key']}  frame offset {offset:+d}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("label", image)

        # waitKey(0) waits until I press a key, & 0xFF keeps its character code, chr turns that into a letter
        k = chr(cv2.waitKey(0) & 0xFF)
        if k.isdigit():
            # relabel if we went back with b, otherwise add a new label
            if current < len(labels):
                labels[current] = int(k)
            else:
                labels.append(int(k))
            current = current + 1
            offset = 0
            # save every press labeled so far (.loc includes the end row, hence the - 1)
            table = presses.loc[:len(labels) - 1, ["time", "key", "frame"]]
            table = table.assign(finger=labels)
            finger_names = []
            for finger in labels:
                finger_names.append(FINGERS[finger])
            table["finger_name"] = finger_names
            # the row numbers are saved as the first column, named "press"
            table.rename_axis("press").to_csv(labels_path)
        elif k == "a":
            offset -= 1
        elif k == "d":
            offset += 1
        elif k == "b":
            current = max(current - 1, 0)
            offset = 0
        elif k == "q":
            break


if __name__ == "__main__":
    main()
