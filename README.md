# Finger attribution and wrist posture for keyboard typing

ICS 483 final project. An overhead OAK-D S2 stereo camera films me typing while a key logger records
every key press on the same clock. The camera is used to figure out which finger pressed each key
and how the wrist is angled.

## Setup

```
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Only `opencv-contrib-python` should be installed (mediapipe can pull in a second OpenCV, uninstall it).
Download the MediaPipe hand model to `models/hand_landmarker.task`
(https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).

## Running

Recording (needs the camera). The ArUco markers (4x4 dictionary, IDs 0-3) were made with
https://chev.me/arucogen/ and printed.

```
python make_wrist_guide.py             # printable wrist angle guide
python keyboard_layout.py register     # click 9 keys once
python record_session.py s01 qwerty prose
python label_keypresses.py sessions/s01
```

Analysis (needs the `sessions/` folder):

```
python fingers.py extract     # MediaPipe fingertips -> results/fingertips.csv (slow, once)
python fingers.py             # lookup table, nearest fingertip, logistic regression
python fingers.py ablation    # feature ablation, random forest, 67 ms timing check
python fingers.py parallax    # how far the homography puts fingertips off, 3D positions vs. homography
python wrist.py guide         # wrist angle vs. the printed angle guide
python wrist.py               # wrist angle at every key press
python make_figures.py        # figures -> results/figures/
```

`camera.py` is based on the depthai-core example `examples/python/ImageAlign/depth_align.py`, and
`hands.py` follows the MediaPipe Hand Landmarker Python guide.
