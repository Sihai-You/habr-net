"""Classical low-light enhancement baselines evaluated on the synthetic benchmark.

Baselines: gamma correction, histogram equalization (HE), contrast-limited adaptive
histogram equalization (CLAHE) and single-scale Retinex (SSR). They are applied to the
short-exposure input (grayscale or RGB) and scored with the same metrics used for the
learned methods. For RGB, HE/CLAHE operate on the HSV value channel to avoid hue shift.
"""
import json
import os

import numpy as np
from skimage.exposure import equalize_hist, equalize_adapthist
from skimage import color
from scipy.ndimage import gaussian_filter

from eval import compute_metrics  # reuse PSNR/SSIM/HL/OE definitions


def gamma_correct(low, gamma=1 / 2.2):
    return np.clip(low, 0, 1) ** gamma


def _equalize(low, fn):
    out = np.empty_like(low)
    n, c, h, w = low.shape
    if c == 1:
        for i in range(n):
            out[i, 0] = fn(low[i, 0])
    else:
        for i in range(n):
            img = np.clip(low[i].transpose(1, 2, 0), 0, 1)   # (H,W,3)
            hsv = color.rgb2hsv(img)
            hsv[..., 2] = fn(hsv[..., 2])
            out[i] = np.clip(color.hsv2rgb(hsv), 0, 1).transpose(2, 0, 1)
    return out


def he(low):
    return _equalize(low, equalize_hist)


def clahe(low, clip_limit=0.03):
    return _equalize(low, lambda x: equalize_adapthist(x, clip_limit=clip_limit))


def ssr(low, sigma=15):
    """Single-scale Retinex: log(I) - log(blur(I)) per channel, rescaled to [0,1]."""
    out = np.empty_like(low)
    eps = 1e-6
    for i in range(low.shape[0]):
        for c in range(low.shape[1]):
            x = low[i, c]
            L = np.log(x + eps)
            B = np.log(gaussian_filter(x, sigma=sigma) + eps)
            r = L - B
            r = (r - r.min()) / (r.max() - r.min() + eps)
            out[i, c] = r
    return out


def main():
    outdir = "runs"
    d = np.load(os.path.join(outdir, "test.npz"))
    low, ref, mask = d["low"], d["ref"], d["mask"]

    results = {}
    results["Gamma"] = compute_metrics(gamma_correct(low), ref, mask)
    results["HE"] = compute_metrics(he(low), ref, mask)
    results["CLAHE"] = compute_metrics(clahe(low), ref, mask)
    results["SSR"] = compute_metrics(ssr(low), ref, mask)

    print("\n===== CLASSICAL BASELINES =====")
    for k, v in results.items():
        print(f"{k:8s} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  "
              f"HL-PSNR {v['hl_psnr']:.2f}  HL-SSIM {v['hl_ssim']:.4f}  OE {v['oe_pct']:.2f}%")

    with open(os.path.join(outdir, "classic_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved runs/classic_metrics.json")


if __name__ == "__main__":
    main()
