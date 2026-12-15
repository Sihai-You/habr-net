"""Real-data validation on the LOL (LOw-Light) paired dataset.

Loads grayscale low/high pairs, trains BL / HL / HABR on the train split and
evaluates overexposure (OE), highlight and overall PSNR/SSIM on the test split.
"""
import argparse
import os
import glob

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity as ssim_metric

import model as M


# ---------------- data loading ----------------
def load_gray_pair(low_path, high_path, size):
    low = np.asarray(Image.open(low_path).convert("L").resize((size, size)),
                     dtype=np.float32) / 255.0
    high = np.asarray(Image.open(high_path).convert("L").resize((size, size)),
                      dtype=np.float32) / 255.0
    m = np.clip((high - 0.60) / 0.15, 0.0, 1.0)
    m = gaussian_filter(m, sigma=1.5)
    m = np.clip(m, 0.0, 1.0)
    return low[None], high[None], m[None]


def load_split(low_dir, high_dir, size):
    files = sorted(os.listdir(low_dir))
    lows, highs, masks = [], [], []
    for f in files:
        if not f.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        hp = os.path.join(high_dir, f)
        if not os.path.exists(hp):
            continue
        l, h, m = load_gray_pair(os.path.join(low_dir, f), hp, size)
        lows.append(l); highs.append(h); masks.append(m)
    return (np.array(lows), np.array(highs), np.array(masks))


# ---------------- metrics ----------------
def psnr(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    mse = float(np.mean((a - b) ** 2))
    return 100.0 if mse == 0 else float(10 * np.log10(1.0 / mse))


def ssim_images(a, b):
    vals = [ssim_metric(a[i, 0], b[i, 0], data_range=1.0, win_size=7) for i in range(a.shape[0])]
    return float(np.mean(vals))


def highlight_ssim(a, b, hl):
    vals = []
    for i in range(a.shape[0]):
        m = hl[i, 0]
        if m.sum() < 49:
            continue
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        if (y1 - y0) < 7 or (x1 - x0) < 7:
            continue
        vals.append(ssim_metric(a[i, 0, y0:y1, x0:x1], b[i, 0, y0:y1, x0:x1],
                                data_range=1.0, win_size=7))
    return float(np.mean(vals)) if vals else 0.0


def compute_metrics(out, ref, mask):
    hl = mask > 0.5
    halo = hl & (ref < 0.95)
    return dict(
        psnr=psnr(out, ref), ssim=ssim_images(out, ref),
        hl_psnr=psnr(out, ref, hl), hl_ssim=highlight_ssim(out, ref, hl),
        oe_pct=float((out[halo] > 0.98).mean() * 100.0) if halo.sum() > 0 else 0.0,
    )


# ---------------- training ----------------
def train_one(model, kind, loader, opt, device, args):
    model.train()
    for low, ref, msk in loader:
        low, ref, msk = low.to(device), ref.to(device), msk.to(device)
        opt.zero_grad()
        if kind == "baseline":
            loss = M.baseline_loss(model(low), ref, args.lam_ssim)
        elif kind == "hl":
            loss = M.hl_loss(model(low), ref, msk, args.lam_ssim, args.lam_hl, args.lam_clip)
        else:
            out, y_hat, m_hat = model(low)
            loss = M.habr_loss(out, y_hat, m_hat, ref, msk,
                               args.lam_ssim, args.lam_hl, args.lam_clip, args.lam_mask)
        loss.backward(); opt.step()


def run_model(model, low, device, kind):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, low.shape[0], 16):
            xb = torch.from_numpy(low[i:i + 16]).to(device)
            outs.append(model(xb)[0].cpu().numpy() if kind == "habr" else model(xb).cpu().numpy())
    return np.concatenate(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="lol_repo/dataset")
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--lam_ssim", type=float, default=0.15)
    ap.add_argument("--lam_hl", type=float, default=2.0)
    ap.add_argument("--lam_clip", type=float, default=3.0)
    ap.add_argument("--lam_mask", type=float, default=0.5)
    ap.add_argument("--outdir", default="runs_real")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); np.random.seed(0)

    tr_low, tr_ref, tr_mask = load_split(
        os.path.join(args.data_root, "our485", "low"),
        os.path.join(args.data_root, "our485", "high"), args.size)
    te_low, te_ref, te_mask = load_split(
        os.path.join(args.data_root, "eval15", "low"),
        os.path.join(args.data_root, "eval15", "high"), args.size)
    print(f"train {tr_low.shape[0]}  test {te_low.shape[0]}")

    ds = TensorDataset(torch.from_numpy(tr_low), torch.from_numpy(tr_ref), torch.from_numpy(tr_mask))
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)

    os.makedirs(args.outdir, exist_ok=True)
    results = {}

    for kind in ["baseline", "hl", "habr"]:
        model = M.HABRNet(base=args.base) if kind == "habr" else M.BaselineNet(base=args.base)
        model = model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        for ep in range(args.epochs):
            train_one(model, kind, loader, opt, device, args)
        out = run_model(model, te_low, device, kind)
        results[kind.upper()] = compute_metrics(out, te_ref, te_mask)
        np.save(os.path.join(args.outdir, f"{kind}_out.npy"), out)
        print(kind, results[kind.upper()])

    np.savez_compressed(os.path.join(args.outdir, "real_test.npz"),
                        low=te_low, ref=te_ref, mask=te_mask)
    import json
    with open(os.path.join(args.outdir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n===== REAL LOL RESULTS =====")
    for k, v in results.items():
        print(f"{k:8s} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  "
              f"HL-PSNR {v['hl_psnr']:.2f}  HL-SSIM {v['hl_ssim']:.4f}  OE {v['oe_pct']:.2f}%")


if __name__ == "__main__":
    main()
