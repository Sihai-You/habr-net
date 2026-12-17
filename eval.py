"""Evaluate all methods and produce metrics + publication-quality (>=300 dpi) figures.

Works for grayscale (C=1) and RGB (C=3) tensors. Overexposure is measured on the
per-pixel maximum channel (brightness), so a saturated white highlight is counted once.
"""
import argparse
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim_metric

import model as M


def psnr(a, b, mask=None):
    if mask is not None:
        m = mask
        if m.shape[1] == 1 and a.shape[1] > 1:
            m = np.broadcast_to(m, a.shape)
        a = a[m]
        b = b[m]
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return 100.0
    return float(10 * np.log10(1.0 / mse))


def _ssim_single(a, b):
    """SSIM between two (C,H,W) images."""
    if a.shape[0] == 1:
        return ssim_metric(a[0], b[0], data_range=1.0, win_size=7)
    return ssim_metric(a.transpose(1, 2, 0), b.transpose(1, 2, 0),
                       data_range=1.0, channel_axis=-1, win_size=7)


def ssim_images(a, b):
    """Average per-image SSIM over a (N,C,H,W) stack."""
    return float(np.mean([_ssim_single(a[i], b[i]) for i in range(a.shape[0])]))


def highlight_ssim(a, b, hl):
    """Average per-image SSIM over the bounding box of each highlight region."""
    vals = []
    for i in range(a.shape[0]):
        m = hl[i, 0]
        if m.sum() < 49:
            continue
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if (y1 - y0) < 7 or (x1 - x0) < 7:
            continue
        vals.append(_ssim_single(a[i, :, y0:y1, x0:x1], b[i, :, y0:y1, x0:x1]))
    return float(np.mean(vals)) if vals else 0.0


def compute_metrics(out, ref, mask):
    hl = mask > 0.5
    out_lum = out.max(axis=1, keepdims=True)   # per-pixel brightness
    ref_lum = ref.max(axis=1, keepdims=True)
    overall_psnr = psnr(out, ref)
    overall_ssim = ssim_images(out, ref)
    hl_psnr = psnr(out, ref, hl)
    hl_ssim = highlight_ssim(out, ref, hl)
    # Overexposure = fraction of *non-saturated* highlight pixels (halo) that get clipped
    halo = hl & (ref_lum < 0.95)
    if halo.sum() > 0:
        oe = float((out_lum[halo] > 0.98).mean() * 100.0)
    else:
        oe = 0.0
    return dict(psnr=overall_psnr, ssim=overall_ssim,
                hl_psnr=hl_psnr, hl_ssim=hl_ssim, oe_pct=oe)


def run_model(model, low, device, kind):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, low.shape[0], 64):
            xb = torch.from_numpy(low[i:i + 64]).to(device)
            if kind == "habr":
                o, y, m = model(xb)
                outs.append(o.cpu().numpy())
            else:
                outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--ch", type=int, default=3)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(os.path.join(args.outdir, "test.npz"))
    low, ref, mask, E = d["low"], d["ref"], d["mask"], d["E"]

    results = {}

    # ---- Naive global gain baseline (deterministic) ----
    naive = np.clip(low * E[:, None, None, None], 0.0, 1.0)
    results["Naive"] = compute_metrics(naive, ref, mask)

    # ---- Learned methods ----
    for kind, net in [("baseline", M.BaselineNet(in_ch=args.ch, out_ch=args.ch, base=args.base)),
                      ("hl", M.BaselineNet(in_ch=args.ch, out_ch=args.ch, base=args.base)),
                      ("habr", M.HABRNet(in_ch=args.ch, out_ch=args.ch, base=args.base))]:
        ck = os.path.join(args.outdir, f"{kind}_base{args.base}.pt")
        sd = torch.load(ck, map_location=device)["state"]
        net.load_state_dict(sd)
        net = net.to(device)
        out = run_model(net, low, device, kind)
        results[kind.upper()] = compute_metrics(out, ref, mask)
        if kind == "baseline":
            baseline_out = out
        elif kind == "hl":
            hl_out = out
        elif kind == "habr":
            habr_out = out

    # Print table
    print("\n===== RESULTS =====")
    for k, v in results.items():
        print(f"{k:10s} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  "
              f"HL-PSNR {v['hl_psnr']:.2f}  HL-SSIM {v['hl_ssim']:.4f}  OE {v['oe_pct']:.2f}%")

    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- Figures ----
    os.makedirs(os.path.join(args.outdir, "figs"), exist_ok=True)
    figdir = os.path.join(args.outdir, "figs")
    plot_qualitative(low, ref, mask, naive, baseline_out, hl_out, habr_out, figdir, args.dpi)
    plot_metrics(results, figdir, args.dpi)
    plot_overexposure_curve(low, ref, mask, naive, baseline_out, hl_out, habr_out, E, figdir, args.dpi)
    print("figures saved to", figdir)


def _imshow(ax, img_i):
    if img_i.shape[0] == 3:
        ax.imshow(np.clip(img_i.transpose(1, 2, 0), 0, 1))
    else:
        ax.imshow(img_i[0], cmap="gray", vmin=0, vmax=1)


def plot_qualitative(low, ref, mask, naive, bl, hl, habr, figdir, dpi):
    idx = np.argsort(-mask.reshape(mask.shape[0], -1).mean(1))[:6]
    methods = [("Input", low), ("Naive", naive), ("BL", bl), ("HL", hl), ("HABR", habr), ("Ref", ref)]
    n = len(idx)
    fig, axes = plt.subplots(n, len(methods), figsize=(len(methods) * 2.0, n * 2.0))
    for r, i in enumerate(idx):
        for c, (name, arr) in enumerate(methods):
            ax = axes[r, c]
            _imshow(ax, arr[i])
            if r == 0:
                ax.set_title(name, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "qualitative.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_metrics(results, figdir, dpi):
    names = list(results.keys())
    psnr_v = [results[k]["psnr"] for k in names]
    hl_v = [results[k]["hl_psnr"] for k in names]
    oe_v = [results[k]["oe_pct"] for k in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(names))
    colors = ["#d62728", "#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e"]

    axes[0].bar(x, psnr_v, color=colors[:len(names)])
    axes[0].set_title("Overall PSNR (dB)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20)

    axes[1].bar(x, hl_v, color=colors[:len(names)])
    axes[1].set_title("Highlight PSNR (dB)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20)

    axes[2].bar(x, oe_v, color=colors[:len(names)])
    axes[2].set_title("Overexposure ratio (%)")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(names, rotation=20)

    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "metrics.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overexposure_curve(low, ref, mask, naive, bl, hl, habr, E, figdir, dpi):
    """Show one highlight profile (horizontal slice through a light source)."""
    i = int(np.argmax(mask.reshape(mask.shape[0], -1).sum(1)))
    m = mask[i, 0]
    ys, xs = np.where(m > 0.5)
    cy, cx = int(ys.mean()), int(xs.mean())
    methods = [("Input", low), ("Naive", naive), ("BL", bl), ("HL", hl), ("HABR", habr), ("Ref", ref)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, arr in methods:
        lum = arr[i].max(axis=0)
        prof = lum[cy, max(0, cx - 30):cx + 30]
        ax.plot(range(len(prof)), prof, label=name, linewidth=1.6)
    ax.axhline(0.98, color="k", linestyle="--", linewidth=0.8, label="clipping (0.98)")
    ax.set_xlabel("pixel along profile")
    ax.set_ylabel("intensity")
    ax.set_ylim(0, 1.05)
    ax.set_title("Highlight cross-section (overexposure = flat top at ~1.0)")
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(figdir, "overexposure_curve.png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
