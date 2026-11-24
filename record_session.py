"""
record_session.py - record one 30 s typing session: color + depth frames and every key press.

    python record_session.py s01 qwerty prose        (name, layout, prompt file prompts/<text>.txt)

The window shows the camera and a few lines of the prompt text to type. Click the window during
the 5 s countdown so the typing does not go into the terminal. Esc stops early.

Saves sessions/<name>/:
    rgb/000123.jpg     color frame 123
    depth/000123.png   depth frame 123 (16-bit, mm, 0 = no depth)
    frames.csv         frame, time
    keys.csv           time, type (down/up), key, frame
    meta.json          layout, text, fps, number of frames, keyboard_H (keyboard mm -> pixels)
The camera and the key logger use the same clock (dai.Clock), so every key event simply goes to
the frame with the closest timestamp.

NOTE: simplified on 2026-12-06 after all data was recorded (the camera is taken down, so this
version was never run). The exact code that recorded the data is in backup_old_code/.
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
    """Runs in a second thread: writes frames to disk, so the recording loop never waits for the
    disk (otherwise frames get dropped). None means "done"."""
    while True:
        item = images.get()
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
        H = homography_from_markers(rgb, calib)

        start_events = len(logger.events)        # ignore keys typed during the countdown
        while True:
            rgb, depth, t = camera.read_frame(cam)
            frames.append((len(frames), t))
            images.put((len(frames) - 1, rgb, depth))
            if len(frames) % 2 == 0:             # updating the window every frame is too slow
                show(rgb, lines[:5], f"REC {t - frames[0][1]:.0f} s")
            esc = any(key == "esc" for _, _, key in logger.events[start_events:])
            if esc or t - frames[0][1] >= DURATION:
                break
    events = logger.events[start_events:]        # stop here, so keys typed after the end are left out
    images.put(None)
    saver.join()

    # Every key event (except Esc) gets the frame with the closest timestamp.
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
