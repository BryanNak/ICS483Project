"""Which finger pressed each key? Three methods, scored against my hand labels.

    python fingers.py extract   run MediaPipe on the press frames -> results/fingertips.csv (slow)
    python fingers.py           run the three methods -> results/predictions.csv

lookup:  each key's most common finger in the training sessions (no camera)
nearest: fingertip closest to the key's center
lr:      logistic regression on two per-finger features, edge and drop
"""
import json
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hands import detect_hands, fingertips, load_hand_detector
from keyboard_layout import LAYOUT, pixels_to_mm

QWERTY = [f"s{i:02d}" for i in range(1, 12)]
COLEMAK = [f"c{i:02d}" for i in range(1, 6)]
SESSIONS = QWERTY + COLEMAK
KEYS = pd.DataFrame(LAYOUT).T            # one row per key: cx, cy, w, h (mm)


def load_labels():
    tables = [pd.read_csv(f"sessions/{s}/labels.csv").assign(session=s) for s in SESSIONS]
    labels = pd.concat(tables, ignore_index=True)
    labels["layout"] = np.where(labels["session"].isin(QWERTY), "QWERTY", "Colemak")
    return labels


def keyboard_H(session):
    """Homography keyboard mm -> pixels for this session."""
    return np.array(json.load(open(f"sessions/{session}/meta.json"))["keyboard_H"])


# ----------------------------------------------------------------------------- extract

def depth_at(depth, u, v):
    """Median depth (mm) in a 5x5 patch around color pixel (u, v), ignoring zeros."""
    # depth image is half the size of the color image
    x, y = int(u) // 2, int(v) // 2
    patch = depth[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
    return np.median(patch[patch > 0]) if (patch > 0).any() else np.nan


def extract():
    """One row per fingertip found: session, frame, candidate finger, x, y (mm), depth (mm)."""
    detector = load_hand_detector()
    rows = []
    for session, presses in load_labels().groupby("session"):
        print(session)
        H = keyboard_H(session)
        # the press frame and the frame 2 before it (needed for "drop")
        frames = set(presses["frame"]) | set(presses["frame"] - 2)
        for frame in sorted(f for f in frames if f >= 0):
            image = cv2.imread(f"sessions/{session}/rgb/{frame:06d}.jpg")
            depth = cv2.imread(f"sessions/{session}/depth/{frame:06d}.png", cv2.IMREAD_UNCHANGED)
            tips_px = fingertips(detect_hands(detector, image))
            tips_mm = pixels_to_mm(H, tips_px)
            for finger in range(10):
                u, v = tips_px[finger]
                if not np.isnan(u):
                    rows.append({"session": session, "frame": frame, "candidate": finger,
                                 "x": tips_mm[finger, 0], "y": tips_mm[finger, 1],
                                 "depth": depth_at(depth, u, v)})
    pd.DataFrame(rows).to_csv("results/fingertips.csv", index=False)


# ----------------------------------------------------------------------------- methods

def make_candidates(labels):
    """One row per (press, fingertip found), with the features."""
    tips = pd.read_csv("results/fingertips.csv")
    rows = labels.merge(tips, on=["session", "frame"]).join(KEYS, on="key")
    # shift the earlier frames by +2 so they line up with their press frame
    before = tips.assign(frame=tips["frame"] + 2)[["session", "frame", "candidate", "depth"]]
    rows = rows.merge(before, on=["session", "frame", "candidate"], how="left", suffixes=("", "_before"))

    rows["center"] = np.hypot(rows["x"] - rows["cx"], rows["y"] - rows["cy"])
    # edge = distance from the fingertip to the key's rectangle (0 if it's over the key)
    outside_x = (abs(rows["x"] - rows["cx"]) - rows["w"] / 2).clip(lower=0)
    outside_y = (abs(rows["y"] - rows["cy"]) - rows["h"] / 2).clip(lower=0)
    rows["edge"] = np.hypot(outside_x, outside_y)
    # drop = how far the fingertip moved away from the camera (+ = down); missing -> 0
    rows["drop"] = (rows["depth"] - rows["depth_before"]).fillna(0)
    rows["pressed"] = (rows["candidate"] == rows["finger"]).astype(int)
    return rows


def nearest(candidates):
    best = candidates.loc[candidates.groupby(["session", "press"])["center"].idxmin()]
    return best.set_index(["session", "press"])["candidate"]


def lookup(labels, train, test):
    train_rows = labels[labels["session"].isin(train)]
    test_rows = labels[labels["session"].isin(test)]
    # most common finger for each key in the training sessions
    table = train_rows.groupby("key")["finger"].agg(lambda fingers: fingers.value_counts().idxmax())
    return pd.Series(test_rows["key"].map(table).to_numpy(),
                     index=pd.MultiIndex.from_frame(test_rows[["session", "press"]]))


def logistic_regression(candidates, train, test):
    train_rows = candidates[candidates["session"].isin(train)]
    test_rows = candidates[candidates["session"].isin(test)].copy()
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train_rows[["edge", "drop"]], train_rows["pressed"])
    # pick the finger with the highest "did this finger press it" probability
    test_rows["probability"] = model.predict_proba(test_rows[["edge", "drop"]])[:, 1]
    best = test_rows.loc[test_rows.groupby(["session", "press"])["probability"].idxmax()]
    return best.set_index(["session", "press"])["candidate"]


def others(sessions, test):
    return [s for s in sessions if s != test]


def accuracy(presses, column):
    return round(100 * (presses[column] == presses["finger"]).mean(), 1)


def main():
    labels = load_labels()
    candidates = make_candidates(labels)

    # leave one session out (lookup only trains within the same layout)
    presses = labels.set_index(["session", "press"])
    presses["lookup"] = pd.concat([lookup(labels, others(group, s), [s]) for group in (QWERTY, COLEMAK) for s in group])
    presses["nearest"] = nearest(candidates)
    presses["lr"] = pd.concat([logistic_regression(candidates, others(SESSIONS, s), [s]) for s in SESSIONS])
    # train on QWERTY, test on Colemak
    presses["lookup_cross"] = lookup(labels, QWERTY, COLEMAK)
    presses["lr_cross"] = logistic_regression(candidates, QWERTY, COLEMAK)
    presses.to_csv("results/predictions.csv")

    space = presses["key"] == "space"
    groups = {"all": presses, "QWERTY": presses[presses["layout"] == "QWERTY"],
              "Colemak": presses[presses["layout"] == "Colemak"], "space": presses[space], "other keys": presses[~space]}
    table = pd.DataFrame({m: {name: accuracy(rows, m) for name, rows in groups.items()} for m in ["lookup", "nearest", "lr"]})
    table["n"] = {name: len(rows) for name, rows in groups.items()}
    print("Accuracy (%), leave one session out:")
    print(table.to_string())

    colemak = groups["Colemak"]
    print(f"\nColemak presses, trained on QWERTY only: lookup {accuracy(colemak, 'lookup_cross')}%, "
          f"lr {accuracy(colemak, 'lr_cross')}%  (nearest needs no training: {accuracy(colemak, 'nearest')}%)")
    both_wrong = (presses["lookup"] != presses["finger"]) & (presses["lr"] != presses["finger"])
    print(f"Presses that lookup AND lr got wrong: {both_wrong.sum()} of {len(presses)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    else:
        main()
