# report figures from results/predictions.csv and results/wrist.csv, saved in results/figures/

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from fingers import keyboard_H
from keyboard_layout import FINGERS, draw_key, find_markers, mm_to_pixels
from wrist import SESSIONS

# one row per press with my label (finger) and each method's guess (lookup, nearest, lr and the cross-layout ones)
presses = pd.read_csv("results/predictions.csv")
# one row per press with both hands' wrist angles, the zone and the angle relative to the home row
wrist = pd.read_csv("results/wrist.csv")


# percent of these rows where the guess in this column matches my label
def accuracy(rows, column):
    return 100 * (rows[column] == rows["finger"]).mean()


# 1. accuracy of each method (last group: trained on QWERTY, tested on Colemak)
space = presses["key"] == "space"
colemak = presses[presses["layout"] == "Colemak"]
methods = ["lookup", "nearest", "lr"]
all_presses = []
space_bar = []
other_keys = []
for method in methods:
    all_presses.append(accuracy(presses, method))
    space_bar.append(accuracy(presses[space], method))
    other_keys.append(accuracy(presses[~space], method))
# nearest has no training, so it's the same column in the cross-layout test
colemak_cross = []
for method in ["lookup_cross", "nearest", "lr_cross"]:
    colemak_cross.append(accuracy(colemak, method))
table = pd.DataFrame({
    "all presses": all_presses,
    "space bar": space_bar,
    "other keys": other_keys,
    "Colemak, trained on QWERTY": colemak_cross,
}, index=["lookup table (no camera)", "nearest fingertip (2D)", "logistic regression"])
# .T flips the table so each group of presses is one cluster of 3 bars (one bar per method)
ax = table.T.plot.bar(figsize=(9, 4), rot=0, ylim=(60, 100))
ax.set_ylabel("accuracy (%)")
ax.legend(loc="lower left")
ax.set_title("Which finger pressed the key: accuracy (leave one session out)")
# bbox_inches="tight" trims the empty border around the figure
plt.savefig("results/figures/accuracy.png", dpi=200, bbox_inches="tight")

# 2. confusion matrices
# rows = the finger that really pressed, columns = the guessed finger, so right answers are on the diagonal
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
columns = ["nearest", "lr"]
titles = ["nearest fingertip (2D)", "logistic regression"]
for i in range(2):
    ax = axes[i]
    # labels=range(10) keeps all 10 fingers even if one never shows up (I never pressed space with my right thumb)
    ConfusionMatrixDisplay.from_predictions(presses["finger"], presses[columns[i]], labels=range(10),
                                            display_labels=FINGERS, ax=ax, colorbar=False,
                                            xticks_rotation=90)
    ax.set_title(f"{titles[i]}: {accuracy(presses, columns[i]):.1f}%")
plt.savefig("results/figures/confusion.png", dpi=200, bbox_inches="tight")

# 3. wrist angle by key zone, relative to the home row
# sharey=True gives both plots the same y axis so the hands can be compared
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
hands = ["L", "R"]
names = ["left", "right"]
for i in range(2):
    ax = axes[i]
    # presses made by this hand, without the ones where MediaPipe missed it
    rows = wrist[wrist["hand"] == hands[i]].dropna(subset=["relative"])
    # one box for each (zone, layout) pair, showfliers=False hides the outlier dots
    rows.boxplot(column="relative", by=["zone", "layout"], ax=ax, showfliers=False, rot=90)
    ax.set_title(f"{names[i]} hand")
    ax.set_xlabel("")
axes[0].set_ylabel("angle vs. home row (degrees, + = toward little finger)")
fig.suptitle("Wrist angle when pressing keys in each zone")
plt.savefig("results/figures/wrist_zones.png", dpi=200, bbox_inches="tight")

# 4. median wrist angle per session (the bent sessions should stand out)
medians = wrist.groupby("session")[["ulnar_L", "ulnar_R"]].median()
# put the sessions in my order instead of alphabetical
medians = medians.loc[SESSIONS]
# style="o" draws dots without lines, one color per hand
ax = medians.plot(style="o", figsize=(10, 4), rot=90)
# label every session on the x axis, not just some of them
ax.set_xticks(range(len(medians)), medians.index)
ax.set_ylabel("median angle (degrees, + = toward little finger)")
ax.legend(["left hand", "right hand"])
ax.set_title("Wrist angle per session (bent01 = right wrist bent, bent02 = left wrist bent)")
plt.savefig("results/figures/wrist_sessions.png", dpi=200, bbox_inches="tight")

# 5. one space bar press (s01, press 19) where nearest picks the wrong thumb and lr the right one
press = presses[(presses["session"] == "s01") & (presses["press"] == 19)].iloc[0]
frame = press["frame"]
image = cv2.imread(f"sessions/s01/rgb/{frame:06d}.jpg")
H = keyboard_H("s01")
# outline the pressed key in white
draw_key(image, H, press["key"], (255, 255, 255))
all_tips = pd.read_csv("results/fingertips.csv")
tips = all_tips[(all_tips["session"] == "s01") & (all_tips["frame"] == frame)].set_index("candidate")
before = all_tips[(all_tips["session"] == "s01") & (all_tips["frame"] == frame - 2)].set_index("candidate")
# fingertips are saved in keyboard mm, so move them back to pixels to draw them
tips_px = mm_to_pixels(H, tips[["x", "y"]].to_numpy())
fig, ax = plt.subplots(figsize=(8, 4))
# OpenCV images are BGR but matplotlib wants RGB
ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
ax.scatter(tips_px[:, 0], tips_px[:, 1], s=20, color="yellow", label="MediaPipe fingertips")
# the guess of each method, found by the fingertip's row number in tips
nearest_px = tips_px[list(tips.index).index(press["nearest"])]
lr_px = tips_px[list(tips.index).index(press["lr"])]
ax.scatter(nearest_px[0], nearest_px[1], s=250, marker="x", linewidths=3, color="orange", label="nearest (2D) guess")
ax.scatter(lr_px[0], lr_px[1], s=400, facecolors="none", edgecolors="deepskyblue", linewidths=3, label="logistic regression guess")
# write each thumb's depth drop (depth now minus 2 frames before) next to it
for thumb in [4, 5]:
    drop = tips.loc[thumb, "depth"] - before.loc[thumb, "depth"]
    x, y = tips_px[list(tips.index).index(thumb)]
    ax.text(x - 40, y + 45, f"drop {drop:+.0f} mm", color="white", fontsize=9, fontweight="bold")
# zoom in on the 4 ArUco markers taped around the keyboard, with a margin around them
xs = []
ys = []
for corners in find_markers(image).values():
    xs.extend(corners[:, 0])
    ys.extend(corners[:, 1])
ax.set_xlim(min(xs) - 20, max(xs) + 20)
# image y grows downward, so the bottom limit comes first
ax.set_ylim(max(ys) + 20, min(ys) - 20)
ax.axis("off")
ax.legend(loc="upper center", fontsize=8)
plt.savefig("results/figures/example_press.png", dpi=200, bbox_inches="tight")
print("Saved results/figures/accuracy.png, confusion.png, wrist_zones.png, wrist_sessions.png, example_press.png")
