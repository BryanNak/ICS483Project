# report figures from results/predictions.csv and results/wrist.csv, saved in results/figures/

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import confusion_matrix

from fingers import keyboard_H, load_labels, make_candidates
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
# sized for the full page width of the report, so the numbers stay readable when printed
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
columns = ["nearest", "lr"]
titles = ["nearest fingertip (2D)", "logistic regression"]
# "L_pinky" -> "L pinky"
names = [name.replace("_", " ") for name in FINGERS]
for i in range(2):
    ax = axes[i]
    # labels=range(10) keeps all 10 fingers even if one never shows up (I never pressed space with my right thumb)
    counts = confusion_matrix(presses["finger"], presses[columns[i]], labels=range(10))
    # color = share of that row's presses, so a big mistake shows up even on a finger with few presses
    row_totals = counts.sum(axis=1, keepdims=True)
    shares = counts / np.maximum(row_totals, 1)
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row in range(10):
        for col in range(10):
            # leave zeros blank so the few mistakes stand out
            if counts[row, col] == 0:
                continue
            # white text on dark cells, black on light ones
            color = "white" if shares[row, col] > 0.5 else "black"
            # red for mistakes (off the diagonal)
            if row != col:
                color = "firebrick"
            ax.text(col, row, counts[row, col], ha="center", va="center", fontsize=10, color=color)
    ax.set_xticks(range(10), names, rotation=90, fontsize=10)
    ax.set_yticks(range(10), names, fontsize=10)
    ax.set_xlabel("guessed finger", fontsize=11)
    ax.set_ylabel("labeled finger", fontsize=11)
    ax.set_title(f"{titles[i]}: {accuracy(presses, columns[i]):.1f}%", fontsize=12)
plt.tight_layout()
plt.savefig("results/figures/confusion.png", dpi=200, bbox_inches="tight")

# 3. wrist angle by key zone, relative to the home row
# sharey=True gives both plots the same y axis so the hands can be compared
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
hands = ["L", "R"]
names = ["left", "right"]
zones = ["home", "number row", "other letters", "outer reach", "space"]
layouts = ["QWERTY", "Colemak"]
colors = ["#257de0", "#f47230"]
for i in range(2):
    ax = axes[i]
    # presses made by this hand, without the ones where MediaPipe missed it
    rows = wrist[wrist["hand"] == hands[i]].dropna(subset=["relative"])
    # zones this hand pressed keys in (the right hand never pressed space)
    hand_zones = [zone for zone in zones if (rows["zone"] == zone).any()]
    for z in range(len(hand_zones)):
        for l in range(2):
            angles = rows[(rows["zone"] == hand_zones[z]) & (rows["layout"] == layouts[l])]["relative"]
            # QWERTY box just left of the zone's tick, Colemak just right, showfliers=False hides the outlier dots
            ax.boxplot(angles, positions=[z - 0.2 + 0.4 * l], widths=0.35, showfliers=False, patch_artist=True,
                       boxprops={"facecolor": colors[l], "alpha": 0.7}, medianprops={"color": "black"})
    ax.set_xticks(range(len(hand_zones)), [zone.replace(" ", "\n") for zone in hand_zones])
    # 0 = the same angle as this hand's home row presses in the same session
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_title(f"{names[i]} hand")
axes[0].set_ylabel("wrist angle compared with home row (degrees)")
axes[0].text(-0.4, 28, "above 0 = hand turned more toward the little finger", fontsize=9, color="dimgray")
axes[1].legend([Patch(facecolor=colors[0], alpha=0.7), Patch(facecolor=colors[1], alpha=0.7)], layouts, loc="upper left")
plt.savefig("results/figures/wrist_zones.png", dpi=200, bbox_inches="tight")

# 4. median wrist angle per session (the bent sessions should stand out)
medians = wrist.groupby("session")[["ulnar_L", "ulnar_R"]].median()
# put the sessions in my order instead of alphabetical
medians = medians.loc[SESSIONS]
normal = medians.drop(["bent01", "bent02"])
fig, ax = plt.subplots(figsize=(10, 4.5))
columns = ["ulnar_L", "ulnar_R"]
names = ["left hand", "right hand"]
colors = ["#257de0", "#f47230"]
for i in range(2):
    # shaded band from the lowest to the highest median of my normal sessions = my usual range
    low = normal[columns[i]].min()
    high = normal[columns[i]].max()
    ax.axhspan(low, high, color=colors[i], alpha=0.15)
    ax.plot(range(len(medians)), medians[columns[i]], "o", color=colors[i], label=names[i])
    ax.text(len(normal) - 0.6, high + 0.8, f"{names[i]}, usual range", color=colors[i], ha="right", fontsize=9)
# dotted line between the normal sessions and the two where I bent a wrist on purpose (bent01 = right, bent02 = left)
ax.axvline(len(normal) - 0.5, color="gray", linestyle=":", linewidth=1)
labels = list(normal.index) + ["bent\nright", "bent\nleft"]
ax.set_xticks(range(len(medians)), labels, fontsize=9)
ax.set_ylabel("hand angle vs. keyboard (degrees)")
ax.text(-0.4, 13.5, "above = hand turned more toward the little finger", fontsize=9, color="dimgray")
ax.set_ylim(-33, 16)
ax.legend(loc="upper center", bbox_to_anchor=(0.65, 1))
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
ax.scatter(tips_px[:, 0], tips_px[:, 1], s=10, color="yellow", label="MediaPipe fingertips")
# the guess of each method, found by the fingertip's row number in tips
nearest_px = tips_px[list(tips.index).index(press["nearest"])]
lr_px = tips_px[list(tips.index).index(press["lr"])]
ax.scatter(nearest_px[0], nearest_px[1], s=60, marker="x", linewidths=1.5, color="orange", label="nearest (2D) guess")
ax.scatter(lr_px[0], lr_px[1], s=120, facecolors="none", edgecolors="deepskyblue", linewidths=1.5, label="logistic regression guess")
# write each thumb's depth drop (depth now minus 2 frames before) next to it, left thumb to the left and right thumb to the right
for thumb in [4, 5]:
    drop = tips.loc[thumb, "depth"] - before.loc[thumb, "depth"]
    x, y = tips_px[list(tips.index).index(thumb)]
    shift = -20 if thumb == 4 else 25
    align = "right" if thumb == 4 else "left"
    # replace "-" with a real minus sign so it's easier to read
    text = f"drop {drop:+.0f} mm".replace("-", "\u2212")
    ax.text(x + shift, y, text, color="white", fontsize=7, ha=align, va="center",
            bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none", "pad": 2})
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
# legend under the picture in one row so it doesn't cover the keyboard
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3, fontsize=8, frameon=False)
plt.savefig("results/figures/example_press.png", dpi=200, bbox_inches="tight")

# 6. drop of the pressing thumb vs. the resting thumb on every space press
candidates = make_candidates(load_labels())
thumbs = candidates[(candidates["key"] == "space") & candidates["candidate"].isin([4, 5])]
pressing = thumbs[thumbs["candidate"] == thumbs["finger"]]["drop"]
resting = thumbs[thumbs["candidate"] != thumbs["finger"]]["drop"]
plt.figure(figsize=(8, 4))
# 1 mm wide bins from -10 to 20 mm, giving hist a list puts the two thumbs' bars side by side
bins = np.arange(-10, 21, 1)
plt.hist([pressing, resting], bins=bins, label=["pressing thumb", "resting thumb"])
plt.axvline(0, color="gray", linestyle="--")
plt.xlabel("drop in the 67 ms before the press (mm, above 0 = moved down)")
plt.ylabel("space bar presses (482 in total)")
plt.legend()
plt.savefig("results/figures/thumb_drop.png", dpi=200, bbox_inches="tight")
print("Saved results/figures/accuracy.png, confusion.png, wrist_zones.png, wrist_sessions.png, example_press.png, thumb_drop.png")
