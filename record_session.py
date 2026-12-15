# record a 30 s typing session: color + depth frames and every key press
# usage: python record_session.py s01 qwerty prose   (name, layout, prompts/<text>.txt)
# click the window during the 5 s countdown so typing doesn't go to the terminal, esc stops early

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


# writes frames in a background thread so the camera loop doesn't drop frames
def save_images(images, folder):
    while True:
        item = images.get()
        # None = recording is done
        if item is None:
            return
        index, rgb, depth = item
        # file names like 000123.jpg, JPEG quality 92 (out of 100) keeps the files small
        cv2.imwrite(str(folder / "rgb" / f"{index:06d}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 92])
        # depth goes in a PNG because it keeps the exact 16-bit mm values (JPEG is 8-bit and lossy)
        cv2.imwrite(str(folder / "depth" / f"{index:06d}.png"), depth)


# small preview window with the status on top and the lines to type below it
def show(rgb, lines, status):
    preview = cv2.resize(rgb, (800, 500))
    texts = [status] + lines
    for i in range(len(texts)):
        # each line 30 pixels below the one before
        cv2.putText(preview, texts[i], (10, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("recording", preview)
    # waitKey(1) gives the window 1 ms to redraw
    cv2.waitKey(1)


def main():
    # for example "python record_session.py s01 qwerty prose" gives name s01, layout qwerty, text prose
    name = sys.argv[1]
    layout = sys.argv[2]
    text = sys.argv[3]
    folder = Path("sessions") / name
    # mkdir fails if the folder already exists, so an old session can't be overwritten by accident
    (folder / "rgb").mkdir(parents=True)
    (folder / "depth").mkdir()
    # the marker corners in mm saved by "python keyboard_layout.py register"
    with open("keyboard_calib.json") as f:
        calib = json.load(f)
    with open(f"prompts/{text}.txt") as f:
        lines = f.read().splitlines()
    random.shuffle(lines)

    # the camera loop puts frames in this queue and the saver thread writes them to disk
    images = queue.Queue()
    saver = threading.Thread(target=save_images, args=(images, folder))
    saver.start()
    logger = KeyLogger()
    # (frame number, time)
    frames = []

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
            index = len(frames)
            frames.append((index, t))
            images.put((index, rgb, depth))
            # only redraw every other frame, drawing every frame is too slow
            if len(frames) % 2 == 0:
                show(rgb, lines[:5], f"REC {t - frames[0][1]:.0f} s")
            # stop if esc was pressed since the countdown, or after 30 s
            esc = False
            for _, _, key in logger.events[start_events:]:
                if key == "esc":
                    esc = True
            if esc or t - frames[0][1] >= DURATION:
                break
    events = logger.events[start_events:]
    # tell the saver thread to stop, then wait until it has written every frame
    images.put(None)
    saver.join()

    # camera and key logger share dai.Clock, so each key event gets the closest frame in time
    frames = pd.DataFrame(frames, columns=["frame", "time"])
    keys = pd.DataFrame(events, columns=["time", "type", "key"])
    keys = keys[keys["key"] != "esc"]
    nearest_frames = []
    for t in keys["time"]:
        # argmin gives the position of the smallest time difference, which is the frame number
        nearest_frames.append(int(np.argmin(abs(frames["time"] - t))))
    keys["frame"] = nearest_frames
    frames.to_csv(folder / "frames.csv", index=False)
    keys.to_csv(folder / "keys.csv", index=False)
    meta = {
        "layout": layout,
        "text": text,
        "fps": camera.FPS,
        "num_frames": len(frames),
        # H as plain lists, since JSON can't store a numpy array
        "keyboard_H": H.tolist(),
    }
    with open(folder / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Saved {folder}: {len(frames)} frames, {(keys['type'] == 'down').sum()} key presses")


if __name__ == "__main__":
    main()
