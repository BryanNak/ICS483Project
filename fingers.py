# which finger pressed each key? three methods, scored against my hand labels
# run "python fingers.py extract" once (slow, saves results/fingertips.csv), then "python fingers.py"
# "python fingers.py ablation" prints the feature ablation and timing check from the report
# "python fingers.py parallax" measures how far the homography puts fingertips off (they are above the keys)
# lookup = each key's most common finger in the training sessions (no camera)
# nearest = the fingertip closest to the key's center
# lr = logistic regression on two features per finger, edge and drop

import json
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hands import detect_hands, fingertips, load_hand_detector
from keyboard_layout import LAYOUT, mm_to_pixels, pixels_to_mm

QWERTY = ["s01", "s02", "s03", "s04", "s05", "s06", "s07", "s08", "s09", "s10", "s11"]
COLEMAK = ["c01", "c02", "c03", "c04", "c05"]
SESSIONS = QWERTY + COLEMAK
# LAYOUT has the center and size of every key, .T flips the table so each key is a row
# for example the row for the backtick key is cx 9.5, cy 9.5, w 19.05, h 19.05 (all mm)
KEYS = pd.DataFrame(LAYOUT).T


# one row per key press from every session's labels.csv (2974 presses in total)
# columns: press, time, key, frame, finger, finger_name, session, layout
# for example press 1 of s01 is key "h" at camera frame 18, pressed with finger 6 (R_index)
def load_labels():
    tables = []
    for session in SESSIONS:
        table = pd.read_csv(f"sessions/{session}/labels.csv")
        table["session"] = session
        tables.append(table)
    # stack the 16 tables into one and renumber the rows from 0
    labels = pd.concat(tables, ignore_index=True)
    # np.where works like an if/else on every row at once
    labels["layout"] = np.where(labels["session"].isin(QWERTY), "QWERTY", "Colemak")
    return labels


# homography from keyboard mm to pixels for this session (a 3x3 numpy array)
def keyboard_H(session):
    with open(f"sessions/{session}/meta.json") as f:
        meta = json.load(f)
    return np.array(meta["keyboard_H"])


# median depth (mm) in a 5x5 patch around color pixel (u, v), ignoring zeros
def depth_at(depth, u, v):
    # depth image is half the size of the color image
    x = int(u) // 2
    y = int(v) // 2
    # rows y-2 to y+2 and columns x-2 to x+2 (the end of a slice is left out, so +3)
    # max with 0 stops a negative start at the image edge, since negative indexes wrap around
    patch = depth[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3]
    # 0 means the camera had no depth for that pixel, so keep only the real values
    valid = patch[patch > 0]
    # no depth anywhere in the patch
    if len(valid) == 0:
        return np.nan
    return np.median(valid)


# one row per fingertip found: session, frame, candidate finger, x, y (mm), depth (mm)
# for example c01, frame 9, candidate 0 (L_pinky), x 27.5, y 63.7, depth 522
def extract():
    detector = load_hand_detector()
    rows = []
    # groupby gives (session name, that session's rows) one session at a time
    for session, presses in load_labels().groupby("session"):
        print(session)
        H = keyboard_H(session)
        # the press frame and the frame 2 before it (needed for "drop")
        frames = set()
        for frame in presses["frame"]:
            frames.add(frame)
            if frame - 2 >= 0:
                frames.add(frame - 2)
        for frame in sorted(frames):
            image = cv2.imread(f"sessions/{session}/rgb/{frame:06d}.jpg")
            # IMREAD_UNCHANGED keeps the 16-bit mm values instead of turning them into 8-bit gray
            depth = cv2.imread(f"sessions/{session}/depth/{frame:06d}.png", cv2.IMREAD_UNCHANGED)
            # (10, 2) array of fingertip pixels, a row is NaN if that finger's hand wasn't found
            tips_px = fingertips(detect_hands(detector, image))
            # the same 10 fingertips moved onto the keyboard, in mm
            tips_mm = pixels_to_mm(H, tips_px)
            for finger in range(10):
                u, v = tips_px[finger]
                # skip fingers on a hand MediaPipe didn't find
                if np.isnan(u):
                    continue
                row = {
                    "session": session,
                    "frame": frame,
                    "candidate": finger,
                    "x": tips_mm[finger, 0],
                    "y": tips_mm[finger, 1],
                    "depth": depth_at(depth, u, v),
                }
                rows.append(row)
    pd.DataFrame(rows).to_csv("results/fingertips.csv", index=False)


# one row per (press, fingertip found), with the features, so usually 10 rows per press
# for example press 0 of s01 (shift, pressed by finger 0) gets one row for each of the 10 fingers
# candidate 0 is 0.9 mm from the key center (edge 0) and really pressed it, so pressed = 1
# candidate 1 is 32.9 mm away (edge 10.3) and didn't press it, so pressed = 0, same for the other 8
def make_candidates(labels):
    tips = pd.read_csv("results/fingertips.csv")
    # merge works like a database join: each press is paired with every fingertip in its session and frame
    rows = labels.merge(tips, on=["session", "frame"])
    # add the pressed key's center and size (cx, cy, w, h) by looking its name up in KEYS
    rows = rows.join(KEYS, on="key")
    # shift the earlier frames by +2 so they line up with their press frame
    before = tips[["session", "frame", "candidate", "depth"]].copy()
    before["frame"] = before["frame"] + 2
    # add each fingertip's depth from 2 frames earlier as "depth_before"
    # how="left" keeps the row even when there is no earlier fingertip (depth_before is NaN then)
    rows = rows.merge(before, on=["session", "frame", "candidate"], how="left", suffixes=("", "_before"))

    # center = straight-line distance from the fingertip to the key's center (np.hypot is the Pythagorean theorem)
    rows["center"] = np.hypot(rows["x"] - rows["cx"], rows["y"] - rows["cy"])
    # edge = distance from the fingertip to the key's rectangle (0 if it's over the key)
    # how far past the key's left/right side, clip turns negative (inside the key) into 0
    outside_x = (abs(rows["x"] - rows["cx"]) - rows["w"] / 2).clip(lower=0)
    # same for the top/bottom side
    outside_y = (abs(rows["y"] - rows["cy"]) - rows["h"] / 2).clip(lower=0)
    rows["edge"] = np.hypot(outside_x, outside_y)
    # drop = how far the fingertip moved away from the camera (+ = down), 0 if a depth is missing
    rows["drop"] = (rows["depth"] - rows["depth_before"]).fillna(0)
    # 1 if this fingertip is the one that really pressed the key (this is what lr learns to predict)
    rows["pressed"] = (rows["candidate"] == rows["finger"]).astype(int)
    return rows


# returns the guessed finger for every press, indexed by (session, press)
# for example press 0 of c01 gets finger 0, press 1 gets finger 2, press 2 gets finger 6
def nearest(candidates):
    # groupby makes one group per press, idxmin gives the row number with the smallest center in each
    # for press 0 of c01 that is row 19120, the closest fingertip for that press
    closest = candidates.groupby(["session", "press"])["center"].idxmin()
    # .loc picks out those rows, one per press
    best = candidates.loc[closest]
    # keep only the candidate finger, labeled by (session, press) so it lines up with the labels later
    return best.set_index(["session", "press"])["candidate"]


# value_counts counts each finger, idxmax gives the finger with the biggest count
# for example space was pressed with finger 4 (L_thumb) 282 times in training, so this returns 4
def most_common(fingers):
    return fingers.value_counts().idxmax()


# returns the guessed finger for every test press, indexed by (session, press)
def lookup(labels, train, test):
    # isin keeps only the rows whose session is in the list
    train_rows = labels[labels["session"].isin(train)]
    test_rows = labels[labels["session"].isin(test)]
    # most common finger for each key in the training sessions, like "e" = 2 and "space" = 4
    table = train_rows.groupby("key")["finger"].agg(most_common)
    # the key name of every test press, labeled by (session, press)
    test_keys = test_rows.set_index(["session", "press"])["key"]
    # map swaps each key name for its finger in the table (a key never seen in training becomes NaN)
    return test_keys.map(table)


# returns the guessed finger for every test press, indexed by (session, press)
# columns = the features to use, seed = shuffle the rows first so a tie goes to a random fingertip
# forest=True swaps the logistic regression for a random forest (only used in the ablation)
def logistic_regression(candidates, train, test, columns=["edge", "drop"], seed=None, forest=False):
    train_rows = candidates[candidates["session"].isin(train)]
    # .copy() so adding the probability column below doesn't change candidates itself
    test_rows = candidates[candidates["session"].isin(test)].copy()
    # StandardScaler rescales edge and drop to mean 0, std 1 before the logistic regression
    model = make_pipeline(StandardScaler(), LogisticRegression())
    # 100 trees, each leaf needs at least 20 rows so the trees can't memorize single presses
    if forest:
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=20, random_state=0)
    # learn from every training candidate: inputs edge and drop, answer pressed (0 or 1)
    model.fit(train_rows[columns], train_rows["pressed"])
    # predict_proba gives 2 columns, chance of 0 and chance of 1
    # column 1 = probability that this fingertip pressed the key
    test_rows["probability"] = model.predict_proba(test_rows[columns])[:, 1]
    # without a seed, idxmax picks the first row in a tie, which is the lower finger number
    if seed is not None:
        test_rows = test_rows.sample(frac=1, random_state=seed)
    # pick the fingertip with the highest probability, for each press (same idea as nearest)
    highest = test_rows.groupby(["session", "press"])["probability"].idxmax()
    best = test_rows.loc[highest]
    return best.set_index(["session", "press"])["candidate"]


# every session in the list except the test one
def others(sessions, test):
    result = []
    for session in sessions:
        if session != test:
            result.append(session)
    return result


# percent of presses where the guess in this column matches my label
def accuracy(presses, column):
    # == gives True/False for each press, and the mean of True/False is the fraction that are True
    return round(100 * (presses[column] == presses["finger"]).mean(), 1)


def main():
    labels = load_labels()
    candidates = make_candidates(labels)
    # label each row by (session, press), so the guesses below land on the right rows
    presses = labels.set_index(["session", "press"])

    # leave one session out: train on all the other sessions, test on this one
    # lookup only trains within the same layout
    lookup_guesses = []
    for group in [QWERTY, COLEMAK]:
        for session in group:
            lookup_guesses.append(lookup(labels, others(group, session), [session]))
    # concat stacks the 16 per-session guesses into one, and they line up by (session, press)
    presses["lookup"] = pd.concat(lookup_guesses)

    presses["nearest"] = nearest(candidates)

    lr_guesses = []
    for session in SESSIONS:
        lr_guesses.append(logistic_regression(candidates, others(SESSIONS, session), [session]))
    presses["lr"] = pd.concat(lr_guesses)

    # train on QWERTY, test on Colemak
    presses["lookup_cross"] = lookup(labels, QWERTY, COLEMAK)
    presses["lr_cross"] = logistic_regression(candidates, QWERTY, COLEMAK)
    presses.to_csv("results/predictions.csv")

    # True for every space bar press (~space below flips it to every other key)
    space = presses["key"] == "space"
    groups = {
        "all": presses,
        "QWERTY": presses[presses["layout"] == "QWERTY"],
        "Colemak": presses[presses["layout"] == "Colemak"],
        "space": presses[space],
        "other keys": presses[~space],
    }
    # accuracy of each method on each group of presses, like 65.1 for nearest on the space bar
    results = {}
    for method in ["lookup", "nearest", "lr"]:
        results[method] = {}
        for name, rows in groups.items():
            results[method][name] = accuracy(rows, method)
    # each method becomes a column and each group a row
    table = pd.DataFrame(results)
    counts = {}
    for name, rows in groups.items():
        counts[name] = len(rows)
    table["n"] = counts
    print("Accuracy (%), leave one session out:")
    print(table.to_string())

    colemak = groups["Colemak"]
    print(f"\nColemak presses, trained on QWERTY only: lookup {accuracy(colemak, 'lookup_cross')}%, "
          f"lr {accuracy(colemak, 'lr_cross')}%  (nearest needs no training: {accuracy(colemak, 'nearest')}%)")
    # & is "and" for every row, then sum counts the Trues
    both_wrong = (presses["lookup"] != presses["finger"]) & (presses["lr"] != presses["finger"])
    print(f"Presses that lookup AND lr got wrong: {both_wrong.sum()} of {len(presses)}")


# which features matter, with ties between fingertips broken at random (average of 10 shuffles)
def ablation():
    labels = load_labels()
    candidates = make_candidates(labels)
    presses = labels.set_index(["session", "press"])
    space = presses["key"] == "space"
    print("Logistic regression, leave one session out, ties at random (all / space / other keys):")
    for columns in [["edge"], ["drop"], ["center", "drop"], ["edge", "drop"]]:
        scores = []
        for seed in range(10):
            guesses = []
            for session in SESSIONS:
                guesses.append(logistic_regression(candidates, others(SESSIONS, session), [session], columns, seed))
            right = presses["finger"] == pd.concat(guesses)
            scores.append([right.mean(), right[space].mean(), right[~space].mean()])
        all_keys, space_bar, other_keys = 100 * np.mean(scores, axis=0)
        print(f"  {' + '.join(columns):14s} {all_keys:.1f} / {space_bar:.1f} / {other_keys:.1f}")

    # same two features, but a random forest instead of the logistic regression
    scores = []
    for seed in range(10):
        guesses = []
        for session in SESSIONS:
            guesses.append(logistic_regression(candidates, others(SESSIONS, session), [session], seed=seed, forest=True))
        right = presses["finger"] == pd.concat(guesses)
        scores.append([right.mean(), right[space].mean(), right[~space].mean()])
    all_keys, space_bar, other_keys = 100 * np.mean(scores, axis=0)
    print(f"Random forest, edge + drop: {all_keys:.1f} / {space_bar:.1f} / {other_keys:.1f}")

    # timing check: nearest fingertip, but with the fingertips from 2 frames (67 ms) before the press
    early = labels.copy()
    early["frame"] = early["frame"] - 2
    early_guesses = nearest(make_candidates(early))
    print(f"Nearest fingertip with frames 67 ms too early: {accuracy(presses.assign(early=early_guesses), 'early')}%")


# the homography assumes every point is on the keycap surface, but fingertips are above it,
# so they land a little off (parallax). This measures how much, by putting each fingertip in 3D:
# solvePnP gives the keyboard's pose (R, t) from the key centers, the camera matrix K and H,
# then pixel + stereo depth gives the 3D point, and R.T @ (point - t) puts it in keyboard mm,
# straight above or below the spot on the keys (z = height above the keycaps)
def parallax():
    labels = load_labels()
    tips = pd.read_csv("results/fingertips.csv").dropna(subset=["depth"])
    keys = KEYS[["cx", "cy"]].values.astype(float)
    # the key centers in 3D, on the keycap surface (z = 0)
    keys_3d = np.column_stack([keys, np.zeros(len(keys))])
    lifted = []
    for session in SESSIONS:
        with open(f"sessions/{session}/meta.json") as f:
            K = np.array(json.load(f)["camera_matrix"])
        H = keyboard_H(session)
        ok, rotation, t = cv2.solvePnP(keys_3d, mm_to_pixels(H, keys), K, None)
        R, _ = cv2.Rodrigues(rotation)
        rows = tips[tips["session"] == session].copy()
        # back to pixels, then each pixel's ray (z = 1) times its depth is the 3D point in camera mm
        pixels = mm_to_pixels(H, rows[["x", "y"]].values)
        rays = np.linalg.inv(K) @ np.column_stack([pixels, np.ones(len(pixels))]).T
        points = R.T @ (rays * rows["depth"].values - t)
        rows["x3"], rows["y3"] = points[0], points[1]
        lifted.append(rows)
    tips = pd.concat(lifted)
    tips["shift"] = np.hypot(tips["x3"] - tips["x"], tips["y3"] - tips["y"])

    # the pressing fingertip at each press frame
    pressing = labels.rename(columns={"finger": "candidate"}).merge(tips, on=["session", "frame", "candidate"])
    print(f"Pressing fingertip, homography vs. 3D position (mm), {len(pressing)} presses:")
    print(f"  median {pressing['shift'].median():.1f}, 90th percentile {pressing['shift'].quantile(0.9):.1f}")
    print(pressing.groupby("finger_name")["shift"].median().round(1).to_string())

    # nearest fingertip again, but with the 3D positions
    presses = labels.set_index(["session", "press"])
    candidates = make_candidates(labels).merge(tips[["session", "frame", "candidate", "x3", "y3"]],
                                               on=["session", "frame", "candidate"], how="left")
    candidates["center"] = np.hypot(candidates["x3"] - candidates["cx"], candidates["y3"] - candidates["cy"])
    presses["nearest_3d"] = nearest(candidates)
    print(f"Nearest fingertip: {accuracy(presses.assign(n=nearest(make_candidates(labels))), 'n')}% with the homography, "
          f"{accuracy(presses, 'nearest_3d')}% with the 3D positions")


if __name__ == "__main__":
    if sys.argv[1:] == ["extract"]:
        extract()
    elif sys.argv[1:] == ["ablation"]:
        ablation()
    elif sys.argv[1:] == ["parallax"]:
        parallax()
    else:
        main()
