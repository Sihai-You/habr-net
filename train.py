"""Train BaselineNet (BL), highlight-loss-only (HL) and HABR-Net on the synthetic benchmark."""
import argparse
import os
import time

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

import data as D
import model as M


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_loaders(low, ref, mask, batch, shuffle):
    ds = TensorDataset(
        torch.from_numpy(low), torch.from_numpy(ref), torch.from_numpy(mask)
    )
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=2, drop_last=True)


def train_one(model, kind, loader, optimizer, device, lam_ssim, lam_hl, lam_clip, lam_mask):
    model.train()
    tot = 0.0
    n = 0
    for low, ref, msk in loader:
        low, ref, msk = low.to(device), ref.to(device), msk.to(device)
        optimizer.zero_grad()
        if kind == "baseline":
            y = model(low)
            loss = M.baseline_loss(y, ref, lam_ssim)
        elif kind == "hl":
            y = model(low)
            loss = M.hl_loss(y, ref, msk, lam_ssim, lam_hl, lam_clip)
        elif kind == "habr":
            out, y_hat, m_hat = model(low)
            loss = M.habr_loss(out, y_hat, m_hat, ref, msk, lam_ssim, lam_hl, lam_clip, lam_mask)
        else:
            raise ValueError(kind)
        loss.backward()
        optimizer.step()
        tot += loss.item()
        n += 1
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["baseline", "hl", "habr"])
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lam_ssim", type=float, default=0.15)
    ap.add_argument("--lam_hl", type=float, default=2.0)
    ap.add_argument("--lam_clip", type=float, default=3.0)
    ap.add_argument("--lam_mask", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--ch", type=int, default=3)
    ap.add_argument("--outdir", default="runs")
    args = ap.parse_args()

    device = get_device()
    print("device:", device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    shape = (args.size, args.size)
    # Generate train/test sets (deterministic, reproducible)
    print("generating datasets ...")
    t0 = time.time()
    low_tr, ref_tr, msk_tr, _ = D.generate_dataset(args.n_train, shape=shape, seed=args.seed, ch=args.ch)
    low_te, ref_te, msk_te, Es_te = D.generate_dataset(args.n_test, shape=shape, seed=args.seed + 999, ch=args.ch)
    print("generated in %.1fs" % (time.time() - t0))

    if args.kind == "habr":
        model = M.HABRNet(in_ch=args.ch, out_ch=args.ch, base=args.base, tau=args.tau)
    else:
        model = M.BaselineNet(in_ch=args.ch, out_ch=args.ch, base=args.base)
    model = model.to(device)
    print("params:", M.count_params(model))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    loader = build_loaders(low_tr, ref_tr, msk_tr, args.batch, shuffle=True)

    os.makedirs(args.outdir, exist_ok=True)
    ckpt = os.path.join(args.outdir, f"{args.kind}_base{args.base}.pt")

    best = None
    for ep in range(args.epochs):
        loss = train_one(model, args.kind, loader, optimizer, device,
                         args.lam_ssim, args.lam_hl, args.lam_clip, args.lam_mask)
        sched.step()
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep:03d}  loss {loss:.6f}  lr {sched.get_last_lr()[0]:.2e}")

    # save checkpoint and test tensors for evaluation
    torch.save({"state": model.state_dict(), "kind": args.kind, "base": args.base, "tau": args.tau}, ckpt)
    np.savez_compressed(os.path.join(args.outdir, "test.npz"),
                        low=low_te, ref=ref_te, mask=msk_te, E=Es_te)
    print("saved", ckpt)
    print("done")


if __name__ == "__main__":
    main()
