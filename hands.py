"""MediaPipe hand landmarks and the 10 fingertips (0 = left pinky ... 9 = right pinky)."""

import os

# hide MediaPipe's info messages
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions

WRIST, MIDDLE_KNUCKLE = 0, 9
# MediaPipe landmark of each finger's tip, in finger order 0..9
TIP_LANDMARKS = [20, 16, 12, 8, 4, 4, 8, 12, 16, 20]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def load_hand_detector():
    options = HandLandmarkerOptions(base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"), running_mode=VisionRunningMode.IMAGE, num_hands=2)
    return HandLandmarker.create_from_options(options)


def detect_hands(detector, bgr):
    """{"L": (21, 2) landmark pixels, "R": ...}, missing hands left out."""
    height, width = bgr.shape[:2]
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    hands = []
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        side = handedness[0].category_name[0]  # "Left" -> "L"
        # landmarks come back as 0-1 fractions of the image size
        hands.append([side, np.array([[p.x * width, p.y * height] for p in landmarks])])
    # if both hands get the same label, call the one further left in the image "L"
    if len(hands) == 2 and hands[0][0] == hands[1][0]:
        hands.sort(key=lambda hand: hand[1][WRIST, 0])
        hands[0][0], hands[1][0] = "L", "R"
    return {side: points for side, points in hands}


def fingertips(hands):
    """(10, 2) fingertip pixels, NaN for a hand that wasn't found."""
    tips = np.full((10, 2), np.nan)
    for finger in range(10):
        side = "L" if finger < 5 else "R"
        if side in hands:
            tips[finger] = hands[side][TIP_LANDMARKS[finger]]
    return tips
