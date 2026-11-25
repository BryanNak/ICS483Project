"""
hands.py - MediaPipe hand landmarks, and the 10 fingertips.

Follows Google's MediaPipe Hand Landmarker Python guide (Tasks API, IMAGE mode, 2 hands). Model
file: models/hand_landmarker.task. Landmarks used: 0 = wrist, 9 = middle-finger knuckle,
4 / 8 / 12 / 16 / 20 = thumb / index / middle / ring / pinky tip.
Fingers are numbered 0 = left pinky ... 9 = right pinky (keyboard_layout.FINGERS).
"""
import os

os.environ.setdefault("GLOG_minloglevel", "2")   # hide MediaPipe's info messages

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

WRIST, MIDDLE_KNUCKLE = 0, 9
TIP_LANDMARKS = [20, 16, 12, 8, 4, 4, 8, 12, 16, 20]   # fingertip landmark of finger 0..9


def load_hand_detector():
    options = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
                                           running_mode=vision.RunningMode.IMAGE, num_hands=2)
    return vision.HandLandmarker.create_from_options(options)


def detect_hands(detector, bgr):
    """{"L": (21, 2) landmark pixels, "R": ...}; a hand that was not found is left out."""
    height, width = bgr.shape[:2]
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    hands = []
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name[0]                      # "Left" -> "L"
        hands.append([side, np.array([[p.x * width, p.y * height] for p in landmarks])])
    # MediaPipe sometimes calls both hands "Left" (or both "Right"): then the hand whose wrist is
    # further left in the image is the left hand.
    if len(hands) == 2 and hands[0][0] == hands[1][0]:
        hands.sort(key=lambda hand: hand[1][WRIST, 0])
        hands[0][0], hands[1][0] = "L", "R"
    return {side: points for side, points in hands}


def fingertips(hands):
    """(10, 2) fingertip pixels in finger order; NaN for fingers of a hand that was not found."""
    tips = np.full((10, 2), np.nan)
    for finger in range(10):
        side = "L" if finger < 5 else "R"
        if side in hands:
            tips[finger] = hands[side][TIP_LANDMARKS[finger]]
    return tips
