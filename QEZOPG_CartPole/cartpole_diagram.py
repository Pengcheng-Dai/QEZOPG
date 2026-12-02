import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc, FancyArrowPatch

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 14})
fig, ax = plt.subplots(figsize=(5.2, 3.2))

# track
ax.plot([-3.2, 3.2], [0, 0], color="k", lw=1.5)
for xt in np.arange(-3.1, 3.2, 0.25):
    ax.plot([xt, xt - 0.15], [0, -0.15], color="k", lw=0.8)

# cart
cx, cw, ch, wy = 0.6, 1.2, 0.5, 0.12
ax.add_patch(FancyBboxPatch((cx - cw / 2, wy + 0.05), cw, ch, boxstyle="round,pad=0.02",
                            fc="#9ecae1", ec="k", lw=1.3))
for dx in (-0.35, 0.35):
    ax.add_patch(Circle((cx + dx, wy), 0.12, fc="#555555", ec="k", lw=1.0))

# pole
px, py = cx, wy + 0.05 + ch
th = np.deg2rad(18)
L = 2.0
tx, ty = px + L * np.sin(th), py + L * np.cos(th)
ax.plot([px, tx], [py, ty], color="#d95f02", lw=6, solid_capstyle="round")
ax.add_patch(Circle((px, py), 0.07, fc="k"))
ax.plot([px, px], [py, py + L * 1.05], color="gray", ls="--", lw=1)
ax.add_patch(Arc((px, py), 1.3, 1.3, theta1=90 - np.rad2deg(th), theta2=90, color="k", lw=1.2))
ax.text(px + 0.1, py + 0.78, r"$\vartheta$", fontsize=15, ha="center", va="bottom")

# position x
ax.plot([0, 0], [-0.05, -0.55], color="k", lw=1)
ax.text(-0.12, -0.5, r"$0$", fontsize=13, ha="right", va="center")
ax.add_patch(FancyArrowPatch((0, -0.4), (cx, -0.4), arrowstyle="-|>", mutation_scale=12, lw=1.2))
ax.plot([cx, cx], [-0.05, -0.55], color="k", lw=1, ls=":")
ax.text(cx / 2, -0.5, r"$x$", fontsize=15, ha="center", va="top")

# actions
ay = wy + 0.05 + ch / 2
ax.add_patch(FancyArrowPatch((cx - cw / 2 - 0.05, ay), (cx - cw / 2 - 0.85, ay),
                             arrowstyle="-|>", mutation_scale=16, lw=2, color="#2171b5"))
ax.add_patch(FancyArrowPatch((cx + cw / 2 + 0.05, ay), (cx + cw / 2 + 0.85, ay),
                             arrowstyle="-|>", mutation_scale=16, lw=2, color="#2171b5"))
ax.text(cx - cw / 2 - 0.9, ay + 0.15, "Left", fontsize=12, color="#2171b5")
ax.text(cx + cw / 2 + 0.4, ay + 0.15, "Right", fontsize=12, color="#2171b5")

ax.set_xlim(-3.3, 3.3)
ax.set_ylim(-0.9, 3.0)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig("CartPole_diagram.pdf", bbox_inches="tight")
fig.savefig("CartPole_diagram.png", dpi=200, bbox_inches="tight")
# fig.show()