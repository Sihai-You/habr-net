"""Generate the HABR-Net architecture diagram at >=300 dpi."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

def box(ax, x, y, w, h, text, fc="#dbe9f6", ec="#1f4e79", fs=9, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                       linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal")

def arrow(ax, x1, y1, x2, y2, color="#333333"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                        linewidth=1.4, color=color)
    ax.add_patch(a)

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 22)
ax.set_ylim(0, 10)
ax.axis("off")

# Input
box(ax, 0.3, 4.2, 1.9, 1.6, "Input\nI_low\n(RGB)", fc="#fde9d9", bold=True)

# Encoder blocks
enc = [(2.8, 5.2, "e0\nconv"), (4.6, 5.2, "down1"), (6.4, 5.2, "down2"), (8.2, 5.2, "down3"), (10.0, 5.2, "down4")]
for (x, y, t) in enc:
    box(ax, x, y, 1.5, 1.2, t)
# Bottleneck
box(ax, 11.8, 5.2, 1.5, 1.2, "bottleneck", fc="#fbe4d5")

# Decoder blocks
dec = [(11.8, 3.4, "up1"), (10.0, 3.4, "up2"), (8.2, 3.4, "up3"), (6.4, 3.4, "up4")]
for (x, y, t) in dec:
    box(ax, x, y, 1.5, 1.2, t)

# Skip connections
for xe, xd in [(2.8, 11.8), (4.6, 10.0), (6.4, 8.2)]:
    arrow(ax, xe + 1.5, 5.2, xd + 0.75, 4.6, color="#7f7f7f")

# Reconstruction head
box(ax, 14.0, 3.4, 2.0, 1.2, "recon\nhead", fc="#e2efda")
arrow(ax, 6.4 + 1.5, 3.4, 14.0, 3.4 + 0.6)
# base y_hat
box(ax, 16.6, 3.4, 1.7, 1.2, "y_hat\nsigmoid", fc="#e2efda")

# Mask head (from e0)
box(ax, 2.8, 1.2, 1.8, 1.2, "mask\nhead", fc="#fff2cc")
arrow(ax, 2.8 + 0.75, 5.2, 2.8 + 0.75, 2.4, color="#bf8f00")
box(ax, 4.9, 1.2, 1.8, 1.2, "m_hat\nsigmoid", fc="#fff2cc")

# Fusion
box(ax, 14.0, 1.2, 2.6, 1.2, "highlight\nroll-off fusion\n(Eq. 1)", fc="#f4cccc", bold=True)
arrow(ax, 18.3, 3.4 + 0.6, 15.3, 2.4, color="#333333")
arrow(ax, 6.7, 1.2 + 0.6, 14.0, 1.2 + 0.6, color="#bf8f00")

# Output
box(ax, 17.6, 1.2, 2.2, 1.2, "Output\nI_out\n(RGB)", fc="#c9e6c9", bold=True)
arrow(ax, 16.6, 1.2 + 0.6, 17.6, 1.2 + 0.6)

ax.text(11, 0.3, "Lightweight U-Net backbone (base_ch = 16)", ha="center",
        fontsize=10, fontstyle="italic", color="#444444")

plt.tight_layout()
plt.savefig("arch.png", dpi=300, bbox_inches="tight")
print("saved arch.png")
