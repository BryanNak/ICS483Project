# Fig 3 of the report: s01 frame 134 with the finger/wrist overlays (left half of figures/frame_depth.jpg)
# next to its depth image on a fixed 500-600 mm scale, black = no depth
# run from code/:  python report/make_frame_depth.py  ->  report/figures/frame_depth.png
import cv2, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig_old = cv2.imread('report/figures/frame_depth.jpg')
left = cv2.cvtColor(fig_old[50:, :800], cv2.COLOR_BGR2RGB)  # color panel, top 90 of 500 rows cut (desk and cable)
depth = cv2.imread('sessions/s01/depth/000134.png', cv2.IMREAD_UNCHANGED).astype(float)
depth = depth[72:]  # same 90 rows at half size
depth[depth == 0] = np.nan
cmap = matplotlib.colormaps['turbo'].copy(); cmap.set_bad('black')
fig, axes = plt.subplots(1, 2, figsize=(10, 2.65), gridspec_kw={'wspace': 0.02})
axes[0].imshow(left); axes[0].axis('off')
im = axes[1].imshow(depth, cmap=cmap, vmin=500, vmax=600, interpolation='nearest'); axes[1].axis('off')
cb = fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.015)
cb.set_label('depth (mm)', fontsize=22); cb.set_ticks([500, 550, 600]); cb.ax.tick_params(labelsize=20)
plt.savefig('report/figures/frame_depth.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
