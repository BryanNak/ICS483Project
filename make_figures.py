"""
make_figures.py - the report figures, from results/predictions.csv and results/wrist.csv.

    python make_figures.py      -> results/figures/accuracy.png, confusion.png, wrist_zones.png,
                                   wrist_sessions.png
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from keyboard_layout import FINGERS
from wrist import SESSIONS

presses = pd.read_csv("results/predictions.csv")
wrist = pd.read_csv("results/wrist.csv")


def accuracy(rows, column):
    return 100 * (rows[column] == rows["finger"]).mean()


# 1. Accuracy of every method: all presses, space bar, other keys, and Colemak presses with the
#    models trained on QWERTY only (nearest needs no training, so it uses its normal guess).
space = presses["key"] == "space"
colemak = presses[presses["layout"] == "Colemak"]
table = pd.DataFrame({
    "all presses": [accuracy(presses, m) for m in ["lookup", "nearest", "lr"]],
    "space bar": [accuracy(presses[space], m) for m in ["lookup", "nearest", "lr"]],
    "other keys": [accuracy(presses[~space], m) for m in ["lookup", "nearest", "lr"]],
    "Colemak, trained on QWERTY": [accuracy(colemak, m) for m in ["lookup_cross", "nearest", "lr_cross"]],
}, index=["lookup table (no camera)", "nearest fingertip (2D)", "logistic regression"])
ax = table.T.plot.bar(figsize=(9, 4), rot=0, ylim=(60, 100))
ax.set_ylabel("accuracy (%)")
ax.legend(loc="lower left")
ax.set_title("Which finger pressed the key: accuracy (leave one session out)")
plt.savefig("results/figures/accuracy.png", dpi=200, bbox_inches="tight")

# 2. Confusion matrices: true finger vs. guessed finger.
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, column, title in [(axes[0], "nearest", "nearest fingertip (2D)"), (axes[1], "lr", "logistic regression")]:
    ConfusionMatrixDisplay.from_predictions(presses["finger"], presses[column], labels=range(10),
                                            display_labels=FINGERS, ax=ax, colorbar=False,
                                            xticks_rotation=90)
    ax.set_title(f"{title}: {accuracy(presses, column):.1f}%")
plt.savefig("results/figures/confusion.png", dpi=200, bbox_inches="tight")

# 3. Wrist angle by key zone, relative to the home row, per hand and layout.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, hand in zip(axes, ["L", "R"]):
    rows = wrist[wrist["hand"] == hand].dropna(subset=["relative"])
    rows.boxplot(column="relative", by=["zone", "layout"], ax=ax, showfliers=False, rot=90)
    ax.set_title(f"{'left' if hand == 'L' else 'right'} hand")
    ax.set_xlabel("")
axes[0].set_ylabel("angle vs. home row (degrees, + = toward little finger)")
fig.suptitle("Wrist angle when pressing keys in each zone")
plt.savefig("results/figures/wrist_zones.png", dpi=200, bbox_inches="tight")

# 4. Each hand's median angle per session: the bent sessions (wrist bent on purpose) should stand out.
medians = wrist.groupby("session")[["ulnar_L", "ulnar_R"]].median().loc[SESSIONS]   # s01.., c01.., bent
ax = medians.plot(style="o", figsize=(10, 4), rot=90)
ax.set_xticks(range(len(medians)), medians.index)
ax.set_ylabel("median angle (degrees, + = toward little finger)")
ax.legend(["left hand", "right hand"])
ax.set_title("Wrist angle per session (bent01 = right wrist bent, bent02 = left wrist bent)")
plt.savefig("results/figures/wrist_sessions.png", dpi=200, bbox_inches="tight")
print("Saved results/figures/accuracy.png, confusion.png, wrist_zones.png, wrist_sessions.png")
