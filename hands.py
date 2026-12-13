# MediaPipe hand landmarks and the 10 fingertips (0 = left pinky ... 9 = right pinky)

import cv2
import mediapipe as mp
import numpy as np

WRIST, MIDDLE_KNUCKLE = 0, 9
# MediaPipe landmark of each finger's tip, in finger order 0..9
TIP_LANDMARKS = [20, 16, 12, 8, 4, 4, 8, 12, 16, 20]

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def load_hand_detector():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )
    return HandLandmarker.create_from_options(options)


# detector = the HandLandmarker from load_hand_detector, bgr = color image from cv2.imread (height, width, 3)
# returns {"L": (21, 2) landmark pixels, "R": ...}, a missing hand is left out
def detect_hands(detector, bgr):
    height, width = bgr.shape[:2]
    rgb_image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
    result = detector.detect(mp_image)

    hands = []
    for landmarks, handedness in zip(result.hand_landmarks, result.handedness):
        # handedness[0] = MediaPipe's best guess, its name is "Left" or "Right", [0] keeps "L" or "R"
        side = handedness[0].category_name[0]
        points = []
        for p in landmarks:
            # landmarks come back as 0-1 fractions of the image size
            points.append([p.x * width, p.y * height])
        hands.append([side, np.array(points)])

    # if both hands get the same label, call the one further left in the image "L"
    if len(hands) == 2 and hands[0][0] == hands[1][0]:
        # sort the two hands by their wrist's x pixel, smallest (leftmost) first
        hands.sort(key=lambda hand: hand[1][WRIST, 0])
        hands[0][0] = "L"
        hands[1][0] = "R"

    hands_by_side = {}
    for side, points in hands:
        hands_by_side[side] = points
    return hands_by_side


# returns (10, 2) fingertip pixels in finger order 0..9, NaN for a hand that wasn't found
def fingertips(hands):
    # start with every finger missing (NaN), then fill in the hands that were found
    tips = np.full((10, 2), np.nan)
    for finger in range(10):
        side = "L" if finger < 5 else "R"
        if side in hands:
            # e.g. finger 7 (R_middle): hands["R"][12] = right hand's middle fingertip
            tips[finger] = hands[side][TIP_LANDMARKS[finger]]
    return tips
