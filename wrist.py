"""
wrist.py - wrist angle seen from above: a check against a printed angle guide, and the angle at
every key press.

    python wrist.py guide    check against the printed guide -> results/wrist_guide_check.csv
    python wrist.py          every key press -> results/wrist.csv + tables

Angle: the line from the wrist (MediaPipe landmark 0) to the middle-finger knuckle (landmark 9),
both converted to keyboard mm with the homography, measured from "straight ahead" (toward the
screen), + = turned to my right. For the key presses it is turned into ulnar deviation
(+ = toward the little finger), which means flipping the sign for the left hand.
This is the hand's angle to the KEYBOARD, not to the forearm, and a top view cannot see the
wrist bending up or down.

Guide check (sessions/wrist2_<hand>_<pose>): wrist_angle_guide.png was printed and taped in front
of the keyboard, with lines at 0, 10 and 20 degrees left and right. In each 5 s clip one hand lies
along one line. The median angle over the clip is compared with the printed angle, for the
knuckle and for the middle fingertip (landmark 12).

Key presses: sessions s01-s11 (QWERTY), c01-c05 (Colemak) and bent01 / bent02 (right / left wrist
bent toward the little finger on purpose, not labeled).
  1. Each hand's median angle per session: do the bent sessions stand out?
  2. Key zones: the pressing hand (from the labels) compared with that hand's median angle at
     home-row presses in the same session ("relative"), because the resting angle changes by
     about 10 degrees between sessions.
  3. QWERTY vs. Colemak: per session, the mean |relative|; prose sessions only (all Colemak
     sessions are prose); Mann-Whitney U test (a rank test, fine for 7 vs. 5 sessions).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from fingers import keyboard_H
from hands import MIDDLE_KNUCKLE, WRIST, detect_hands, load_hand_detector
from keyboard_layout import pixels_to_mm

MIDDLE_TIP = 12
SESSIONS = [f"s{i:02d}" for i in range(1, 12)] + [f"c{i:02d}" for i in range(1, 6)] + ["bent01", "bent02"]
ZONES = {"home": "a s d f j k l ;",
         "outer reach": "shift enter backspace ' [ ] \\ - =",     # stretches of the pinkies / ring
         "number row": "` 1 2 3 4 5 6 7 8 9 0",
         "space": "space"}
ZONE_OF_KEY = {key: zone for zone, keys in ZONES.items() for key in keys.split()}


def hand_angle(landmarks, H, point=MIDDLE_KNUCKLE):
    """Angle (degrees) of the line wrist -> point on the keyboard. 0 = straight ahead, + = to my right."""
    wrist, end = pixels_to_mm(H, landmarks[[WRIST, point]])
    dx, dy = end - wrist
    return np.degrees(np.arctan2(dx, -dy))      # straight ahead is -y (away from me)


def guide_check():
    detector = load_hand_detector()
    rows = []
    for folder in sorted(Path("sessions").glob("wrist2_*_*")):
        _, side, pose = folder.name.split("_")          # e.g. wrist2_right_10R
        if side == "guide":                             # wrist2_guide_empty has no hand
            continue
        hand = "R" if side == "right" else "L"
        printed = 0 if pose == "0" else int(pose[:-1]) * (1 if pose[-1] == "R" else -1)
        H = keyboard_H(folder.name)
        knuckle, tip = [], []
        for path in sorted((folder / "rgb").glob("*.jpg")):
            hands = detect_hands(detector, cv2.imread(str(path)))
            if hand in hands:
                knuckle.append(hand_angle(hands[hand], H))
                tip.append(hand_angle(hands[hand], H, MIDDLE_TIP))
        rows.append({"hand": hand, "printed": printed, "knuckle": np.median(knuckle),
                     "fingertip": np.median(tip), "frames": len(knuckle)})
    table = pd.DataFrame(rows).round(1)
    table.to_csv("results/wrist_guide_check.csv", index=False)
    print(table.to_string(index=False))

    # Straight line measured = slope * printed + offset. Slope 1 = follows the guide exactly; the
    # offset is a constant bias, which cancels when angles are compared within a session.
    print("\nmeasured = slope * printed + offset:")
    for hand, rows in table.groupby("hand"):
        for column in ["knuckle", "fingertip"]:
            slope, offset = np.polyfit(rows["printed"], rows[column], 1)
            print(f"  {hand} {column:9s} slope {slope:.2f}, offset {offset:+.1f} degrees")


def measure_presses():
    """One row per key press of every session, with both hands' ulnar angles."""
    detector = load_hand_detector()
    tables = []
    for session in SESSIONS:
        print(session)
        keys = pd.read_csv(f"sessions/{session}/keys.csv", dtype={"key": str}, keep_default_na=False)
        presses = keys[keys["type"] == "down"].reset_index(drop=True).rename_axis("press").reset_index()
        presses["session"] = session
        H = keyboard_H(session)
        presses["ulnar_L"] = np.nan                     # stays NaN if MediaPipe misses the hand
        presses["ulnar_R"] = np.nan
        for i, frame in enumerate(presses["frame"]):
            hands = detect_hands(detector, cv2.imread(f"sessions/{session}/rgb/{frame:06d}.jpg"))
            for hand, sign in [("L", -1), ("R", 1)]:    # flip the left hand so + = ulnar
                if hand in hands:
                    presses.loc[i, f"ulnar_{hand}"] = sign * hand_angle(hands[hand], H)
        tables.append(presses)
    return pd.concat(tables, ignore_index=True)


def main():
    df = measure_presses()
    df["layout"] = df["session"].str[0].map({"s": "QWERTY", "c": "Colemak", "b": "bent"})
    df["text"] = [json.load(open(f"sessions/{s}/meta.json"))["text"] for s in df["session"]]
    df["zone"] = df["key"].map(ZONE_OF_KEY).fillna("other letters")

    # The pressing hand comes from the finger labels (the bent sessions have none).
    labels = pd.concat([pd.read_csv(f"sessions/{s}/labels.csv").assign(session=s)
                        for s in SESSIONS if Path(f"sessions/{s}/labels.csv").exists()])
    df = df.merge(labels[["session", "press", "finger"]], on=["session", "press"], how="left")
    df["hand"] = np.where(df["finger"] < 5, "L", "R")
    df.loc[df["finger"].isna(), "hand"] = ""
    df["ulnar"] = np.where(df["hand"] == "L", df["ulnar_L"], df["ulnar_R"])
    home = df[df["zone"] == "home"].groupby(["session", "hand"])["ulnar"].median().rename("home")
    df = df.join(home, on=["session", "hand"])
    df["relative"] = df["ulnar"] - df["home"]
    df.to_csv("results/wrist.csv", index=False)

    print("\n1. Median ulnar angle per session (degrees), all presses:")
    print(df.groupby("session")[["ulnar_L", "ulnar_R"]].median().loc[SESSIONS].round(1).to_string())

    print("\n2. Pressing hand's angle minus its home-row angle (median degrees, n presses):")
    labeled = df[df["hand"] != ""]
    print(labeled.pivot_table(index=["hand", "zone"], columns="layout", values="relative",
                              aggfunc=["median", "count"]).round(1).to_string())

    prose = labeled[labeled["text"] == "prose"]
    per_session = prose.assign(distance=prose["relative"].abs()).groupby(["hand", "layout", "session"])["distance"].mean()
    print("\n3. QWERTY vs. Colemak, prose sessions: mean |relative| per session (degrees)")
    for hand in ["L", "R"]:
        qwerty, colemak = per_session[hand]["QWERTY"], per_session[hand]["Colemak"]
        print(f"  {hand}: QWERTY median {qwerty.median():.2f}, Colemak median {colemak.median():.2f}, "
              f"Mann-Whitney p = {mannwhitneyu(qwerty, colemak).pvalue:.2f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["guide"]:
        guide_check()
    else:
        main()
