"""Real-data validation on the LOL (LOw-Light) paired dataset (RGB).

Loads color low/high pairs, trains BL / HL / HABR on the train split and evaluates
overexposure (OE), highlight and overall PSNR/SSIM on the test split.
"""
import argparse
import os

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from PIL import Image
from scipy.ndimage import gaussian_filter

import model as M
from eval import compute_metrics, psnr, ssim_images, highlight_ssim


# ---------------- data loading ----------------
def load_rgb_pair(low_path, high_path, size):
    low = np.asarray(Image.open(low_path).convert("RGB").resize((size, size)),
                     dtype=np.float32) / 255.0
    high = np.asarray(Image.open(high_path).convert("RGB").resize((size, size)),
                      dtype=np.float32) / 255.0
    low = low.transpose(2, 0, 1)
    high = high.transpose(2, 0, 1)
    lum = high.max(axis=0)
    m = np.clip((lum - 0.60) / 0.15, 0.0, 1.0)
    m = gaussian_filter(m, sigma=1.5)
    m = np.clip(m, 0.0, 1.0)
    return low, high, m[None]


def load_split(low_dir, high_dir, size):
    files = sorted(os.listdir(low_dir))
    lows, highs, masks = [], [], []
    for f in files:
        if not f.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        hp = os.path.join(high_dir, f)
        if not os.path.exists(hp):
            continue
        l, h, m = load_rgb_pair(os.path.join(low_dir, f), hp, size)
        lows.append(l); highs.append(h); masks.append(m)
    return (np.array(lows), np.array(highs), np.array(masks))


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
    ap.add_argument("--size", type=int, default=256)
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
        model = M.HABRNet(in_ch=3, out_ch=3, base=args.base) if kind == "habr" \
            else M.BaselineNet(in_ch=3, out_ch=3, base=args.base)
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
    print("\n===== REAL LOL RESULTS (RGB) =====")
    for k, v in results.items():
        print(f"{k:8s} PSNR {v['psnr']:.2f}  SSIM {v['ssim']:.4f}  "
              f"HL-PSNR {v['hl_psnr']:.2f}  HL-SSIM {v['hl_ssim']:.4f}  OE {v['oe_pct']:.2f}%")


if __name__ == "__main__":
    main()
