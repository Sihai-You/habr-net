"""Generate publication figures for the real LOL validation (>=300 dpi)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

outdir = "runs_real"
d = np.load(os.path.join(outdir, "real_test.npz"))
low, ref, mask = d["low"], d["ref"], d["mask"]
outs = {
    "BL": np.load(os.path.join(outdir, "baseline_out.npy")),
    "HL": np.load(os.path.join(outdir, "hl_out.npy")),
    "HABR": np.load(os.path.join(outdir, "habr_out.npy")),
}
os.makedirs(os.path.join(outdir, "figs"), exist_ok=True)


def imshow(ax, img_i):
    if img_i.shape[0] == 3:
        ax.imshow(np.clip(img_i.transpose(1, 2, 0), 0, 1))
    else:
        ax.imshow(img_i[0], cmap="gray", vmin=0, vmax=1)


# qualitative grid: pick images with the most highlight content
score = mask.reshape(mask.shape[0], -1).sum(1)
idx = np.argsort(-score)[:4]
methods = [("Input", low), ("BL", outs["BL"]), ("HABR", outs["HABR"]), ("Ref", ref)]
n = len(idx)
fig, axes = plt.subplots(n, len(methods), figsize=(len(methods) * 2.2, n * 2.2))
for r, i in enumerate(idx):
    for c, (name, arr) in enumerate(methods):
        ax = axes[r, c]
        imshow(ax, arr[i])
        if r == 0:
            ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(os.path.join(outdir, "figs", "real_qualitative.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# metrics bar chart
import json
res = json.load(open(os.path.join(outdir, "metrics.json")))
names = list(res.keys())
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
x = np.arange(len(names))
axes[0].bar(x, [res[k]["psnr"] for k in names], color=["#7f7f7f", "#2ca02c", "#ff7f0e"])
axes[0].set_title("Overall PSNR (dB)")
axes[1].bar(x, [res[k]["hl_psnr"] for k in names], color=["#7f7f7f", "#2ca02c", "#ff7f0e"])
axes[1].set_title("Highlight PSNR (dB)")
axes[2].bar(x, [res[k]["ssim"] for k in names], color=["#7f7f7f", "#2ca02c", "#ff7f0e"])
axes[2].set_title("Overall SSIM")
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(names); ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(outdir, "figs", "real_metrics.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("real figures saved")
