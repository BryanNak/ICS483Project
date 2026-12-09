"""Record a 30 s typing session: color + depth frames and every key press.

    python record_session.py s01 qwerty prose        (name, layout, prompts/<text>.txt)

Click the window during the 5 s countdown so typing doesn't go to the terminal. Esc stops early.
Simplified after recording and never run; the version that recorded the data is in backup_old_code/.
"""
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path

import cv2
import depthai as dai
import numpy as np
import pandas as pd

import camera
from keyboard_layout import KeyLogger, homography_from_markers

DURATION = 30


def save_images(images, folder):
    """Writes frames in a background thread so the camera loop doesn't drop frames."""
    while True:
        item = images.get()
        # None = recording is done
        if item is None:
            return
        index, rgb, depth = item
        cv2.imwrite(str(folder / "rgb" / f"{index:06d}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(folder / "depth" / f"{index:06d}.png"), depth)


def show(rgb, lines, status):
    preview = cv2.resize(rgb, (800, 500))
    for i, text in enumerate([status] + lines):
        cv2.putText(preview, text, (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("recording", preview)
    cv2.waitKey(1)


def main():
    name, layout, text = sys.argv[1:4]
    folder = Path("sessions") / name
    (folder / "rgb").mkdir(parents=True)
    (folder / "depth").mkdir()
    calib = json.load(open("keyboard_calib.json"))
    lines = open(f"prompts/{text}.txt").read().splitlines()
    random.shuffle(lines)

    images = queue.Queue()
    saver = threading.Thread(target=save_images, args=(images, folder))
    saver.start()
    logger = KeyLogger()
    frames = []                                  # (frame number, time)

    with dai.Pipeline() as pipeline:
        cam = camera.start_camera(pipeline)
        countdown_end = time.time() + 5
        while time.time() < countdown_end:
            rgb, _, _ = camera.read_frame(cam)
            show(rgb, lines[:5], "starting soon - click this window")
        # find the keyboard from the markers in the last countdown frame
        H = homography_from_markers(rgb, calib)

        # ignore keys typed during the countdown
        start_events = len(logger.events)
        while True:
            rgb, depth, t = camera.read_frame(cam)
            frames.append((len(frames), t))
            images.put((len(frames) - 1, rgb, depth))
            # only redraw every other frame, drawing every frame is too slow
            if len(frames) % 2 == 0:
                show(rgb, lines[:5], f"REC {t - frames[0][1]:.0f} s")
            esc = any(key == "esc" for _, _, key in logger.events[start_events:])
            if esc or t - frames[0][1] >= DURATION:
                break
    events = logger.events[start_events:]
    images.put(None)
    saver.join()

    # camera and key logger share dai.Clock, so each key event gets the closest frame in time
    frames = pd.DataFrame(frames, columns=["frame", "time"])
    keys = pd.DataFrame(events, columns=["time", "type", "key"])
    keys = keys[keys["key"] != "esc"]
    keys["frame"] = [int(np.argmin(abs(frames["time"] - t))) for t in keys["time"]]
    frames.to_csv(folder / "frames.csv", index=False)
    keys.to_csv(folder / "keys.csv", index=False)
    meta = {"layout": layout, "text": text, "fps": camera.FPS, "num_frames": len(frames), "keyboard_H": H.tolist()}
    json.dump(meta, open(folder / "meta.json", "w"), indent=1)
    print(f"Saved {folder}: {len(frames)} frames, {(keys['type'] == 'down').sum()} key presses")


if __name__ == "__main__":
    main()
