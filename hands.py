# MediaPipe hand landmarks and the 10 fingertips (0 = left pinky up to 9 = right pinky)

import cv2
import mediapipe as mp
import numpy as np

# MediaPipe numbers 21 points per hand, 0 is the wrist and 9 the middle finger's base knuckle
WRIST = 0
MIDDLE_KNUCKLE = 9
# MediaPipe landmark of each finger's tip, in finger order 0 to 9
# (pinky 20, ring 16, middle 12, index 8, thumb 4, then the same backwards for the right hand)
TIP_LANDMARKS = [20, 16, 12, 8, 4, 4, 8, 12, 16, 20]

# short names, the same ones the MediaPipe Hand Landmarker guide uses
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def load_hand_detector():
    # IMAGE mode treats every frame on its own (no tracking from one frame to the next)
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="models/hand_landmarker.task"),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
    )
    return HandLandmarker.create_from_options(options)


# detector = the HandLandmarker from load_hand_detector, bgr = color image from cv2.imread (height, width, 3)
# returns a dict with "L" and "R", each a (21, 2) array of landmark pixels, a missing hand is left out
def detect_hands(detector, bgr):
    height, width = bgr.shape[:2]
    # OpenCV loads images as BGR but MediaPipe wants RGB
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
        # swap the two hands if the first one's wrist is further right in the image
        if hands[0][1][WRIST, 0] > hands[1][1][WRIST, 0]:
            hands[0], hands[1] = hands[1], hands[0]
        hands[0][0] = "L"
        hands[1][0] = "R"

    hands_by_side = {}
    for side, points in hands:
        hands_by_side[side] = points
    return hands_by_side


# returns (10, 2) fingertip pixels in finger order 0 to 9, NaN for a hand that wasn't found
def fingertips(hands):
    # start with every finger missing (NaN), then fill in the hands that were found
    tips = np.full((10, 2), np.nan)
    for finger in range(10):
        if finger < 5:
            side = "L"
        else:
            side = "R"
        if side in hands:
            # for example finger 7 (R_middle) is hands["R"][12], the right hand's middle fingertip
            tips[finger] = hands[side][TIP_LANDMARKS[finger]]
    return tips
