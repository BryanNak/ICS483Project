# wrist angle seen from above (wrist to middle knuckle, on the keyboard plane)
# "python wrist.py guide" compares with the printed angle guide (saves results/wrist_guide_check.csv)
# "python wrist.py" measures the angle at every key press (saves results/wrist.csv)

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from fingers import COLEMAK, QWERTY, keyboard_H, load_labels
from hands import MIDDLE_KNUCKLE, WRIST, detect_hands, load_hand_detector
from keyboard_layout import pixels_to_mm

# MediaPipe landmark number of the middle fingertip
MIDDLE_TIP = 12
# bent01 = typing with my right wrist bent on purpose, bent02 = left wrist bent (no finger labels)
SESSIONS = QWERTY + COLEMAK + ["bent01", "bent02"]
# groups of keys, any key not listed here counts as "other letters"
ZONES = {
    "home": "a s d f j k l ;",
    "outer reach": "shift enter backspace ' [ ] \\ - =",
    "number row": "` 1 2 3 4 5 6 7 8 9 0",
    "space": "space",
}
# flip ZONES around so each key points to its zone, like ZONE_OF_KEY["enter"] = "outer reach"
ZONE_OF_KEY = {}
for zone, keys in ZONES.items():
    for key in keys.split():
        ZONE_OF_KEY[key] = zone


# degrees from straight ahead, + = turned to my right
# landmarks = one hand's (21, 2) MediaPipe pixels, point = the landmark the line goes to
def hand_angle(landmarks, H, point=MIDDLE_KNUCKLE):
    # pick out the wrist and the end point, and move both onto the keyboard in mm
    wrist, end = pixels_to_mm(H, landmarks[[WRIST, point]])
    # how far the end point is from the wrist, sideways (dx) and toward or away from me (dy)
    dx, dy = end - wrist
    # straight ahead is -y (away from me)
    # arctan2(sideways, forward) is the angle away from straight ahead, in radians
    return np.degrees(np.arctan2(dx, -dy))


# for each clip of my hand lying on the printed guide, compare the measured angle to the printed one
def guide_check():
    detector = load_hand_detector()
    rows = []
    for folder in sorted(Path("sessions").glob("wrist2_*_*")):
        # folder names look like wrist2_right_10R
        _, side, pose = folder.name.split("_")
        # wrist2_guide_empty has no hand in it
        if side == "guide":
            continue
        if side == "right":
            hand = "R"
        else:
            hand = "L"
        # "10R" means 10, "20L" means -20
        if pose == "0":
            printed = 0
        elif pose[-1] == "R":
            printed = int(pose[:-1])
        else:
            printed = -int(pose[:-1])
        H = keyboard_H(folder.name)
        # the angle in every frame of the clip, once to the middle knuckle and once to the middle fingertip
        knuckle = []
        tip = []
        for path in sorted((folder / "rgb").glob("*.jpg")):
            image = cv2.imread(str(path))
            hands = detect_hands(detector, image)
            if hand in hands:
                knuckle.append(hand_angle(hands[hand], H))
                tip.append(hand_angle(hands[hand], H, MIDDLE_TIP))
        row = {
            "hand": hand,
            "printed": printed,
            # median over the clip's frames, so a few bad MediaPipe frames don't matter
            "knuckle": np.median(knuckle),
            "fingertip": np.median(tip),
            "frames": len(knuckle),
        }
        rows.append(row)
    table = pd.DataFrame(rows).round(1)
    table.to_csv("results/wrist_guide_check.csv", index=False)
    print(table.to_string(index=False))

    # fit a straight line through (printed, measured) for each hand
    # slope 1 = matches the guide exactly, the offset is a constant bias
    print("\nmeasured = slope * printed + offset:")
    for hand, rows in table.groupby("hand"):
        for column in ["knuckle", "fingertip"]:
            # np.polyfit with 1 fits a line and gives back its slope and offset
            slope, offset = np.polyfit(rows["printed"], rows[column], 1)
            print(f"  {hand} {column:9s} slope {slope:.2f}, offset {offset:+.1f} degrees")


# both hands' ulnar angle at every key press
# one row per press, for example s01 press 0: key shift, frame 13, ulnar_L -7.0, ulnar_R -29.3
def measure_presses():
    detector = load_hand_detector()
    tables = []
    for session in SESSIONS:
        print(session)
        # keep_default_na=False so keys like "nan" or an empty name aren't read as missing values
        keys = pd.read_csv(f"sessions/{session}/keys.csv", dtype={"key": str}, keep_default_na=False)
        # only key presses, not releases, renumbered from 0
        presses = keys[keys["type"] == "down"].reset_index(drop=True)
        # press numbers starting from 0 in their own column, the same numbering labels.csv uses
        presses.insert(0, "press", range(len(presses)))
        presses["session"] = session
        H = keyboard_H(session)
        # stays NaN if MediaPipe misses the hand
        presses["ulnar_L"] = np.nan
        presses["ulnar_R"] = np.nan
        for i, frame in enumerate(presses["frame"]):
            image = cv2.imread(f"sessions/{session}/rgb/{frame:06d}.jpg")
            hands = detect_hands(detector, image)
            # flip the left hand so + is toward the little finger for both
            if "L" in hands:
                presses.loc[i, "ulnar_L"] = -hand_angle(hands["L"], H)
            if "R" in hands:
                presses.loc[i, "ulnar_R"] = hand_angle(hands["R"], H)
        tables.append(presses)
    return pd.concat(tables, ignore_index=True)


def main():
    df = measure_presses()
    # the session name's first letter gives the layout: s01 = QWERTY, c01 = Colemak, bent01 = bent
    df["layout"] = df["session"].str[0].map({"s": "QWERTY", "c": "Colemak", "b": "bent"})
    # what I typed in each session, "prose" or "code", from its meta.json
    texts = {}
    for session in SESSIONS:
        with open(f"sessions/{session}/meta.json") as f:
            texts[session] = json.load(f)["text"]
    df["text"] = df["session"].map(texts)
    # keys missing from ZONE_OF_KEY come back NaN, fillna puts them in "other letters"
    df["zone"] = df["key"].map(ZONE_OF_KEY).fillna("other letters")

    # which hand pressed the key comes from the finger labels (bent sessions have none)
    labels = load_labels()
    # how="left" keeps every press, finger is NaN for the bent sessions
    df = df.merge(labels[["session", "press", "finger"]], on=["session", "press"], how="left")
    # fingers 0-4 are on the left hand, 5-9 on the right
    df["hand"] = np.where(df["finger"] < 5, "L", "R")
    df.loc[df["finger"].isna(), "hand"] = ""
    # the angle of the hand that pressed the key
    df["ulnar"] = np.where(df["hand"] == "L", df["ulnar_L"], df["ulnar_R"])
    # resting angle drifts about 10 degrees between sessions, so compare to that session's home-row median
    home_rows = df[df["zone"] == "home"]
    # median angle on the home row for each (session, hand), named "home" so it becomes the column name
    home = home_rows.groupby(["session", "hand"])["ulnar"].median().rename("home")
    # give every press the home value of its own session and hand
    df = df.join(home, on=["session", "hand"])
    # + means the hand turned further toward the little finger than it sits on the home row
    df["relative"] = df["ulnar"] - df["home"]
    df.to_csv("results/wrist.csv", index=False)

    print("\n1. Median ulnar angle per session (degrees), all presses:")
    medians = df.groupby("session")[["ulnar_L", "ulnar_R"]].median()
    # .loc[SESSIONS] puts the sessions back in my order instead of alphabetical
    print(medians.loc[SESSIONS].round(1).to_string())

    print("\n2. Pressing hand's angle minus its home-row angle (median degrees, n presses):")
    # only presses with a finger label (drops the bent sessions)
    labeled = df[df["hand"] != ""]
    # rows = hand and zone, columns = layout, cells = median and count of "relative"
    table = labeled.pivot_table(index=["hand", "zone"], columns="layout", values="relative", aggfunc=["median", "count"])
    print(table.round(1).to_string())

    # prose sessions only, since every Colemak session is prose
    prose = labeled[labeled["text"] == "prose"].copy()
    # how far from the home-row angle, in either direction
    prose["distance"] = prose["relative"].abs()
    # one value per session, so each session counts once in the test
    per_session = prose.groupby(["hand", "layout", "session"])["distance"].mean()
    print("\n3. QWERTY vs. Colemak, prose sessions: mean |relative| per session (degrees)")
    for hand in ["L", "R"]:
        qwerty = per_session[hand]["QWERTY"]
        colemak = per_session[hand]["Colemak"]
        # Mann-Whitney tests if one group's values tend to be bigger, without assuming a normal distribution
        p = mannwhitneyu(qwerty, colemak).pvalue
        print(f"  {hand}: QWERTY median {qwerty.median():.2f}, Colemak median {colemak.median():.2f}, "
              f"Mann-Whitney p = {p:.2f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["guide"]:
        guide_check()
    else:
        main()
