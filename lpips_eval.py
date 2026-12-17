"""Perceptual quality (LPIPS, AlexNet) on the synthetic benchmark for all methods.

Grayscale images are replicated to 3 channels and mapped to [-1, 1] as required by
the LPIPS network. Lower is better.
"""
import json
import os

import numpy as np
import torch
import lpips

import model as M
from classic_baselines import gamma_correct, he, clahe, ssr


def to_lpips_stack(arr):
    if arr.shape[1] == 1:
        arr = np.repeat(arr, 3, axis=1)            # grayscale -> (N,3,H,W)
    x = torch.from_numpy(arr).float() * 2.0 - 1.0  # -> [-1,1]
    return x


def lpips_score(model, a, b, device):
    va, vb = [], []
    with torch.no_grad():
        for i in range(0, a.shape[0], 64):
            va.append(model(to_lpips_stack(a[i:i + 64]).to(device),
                            to_lpips_stack(b[i:i + 64]).to(device)).cpu())
    return float(torch.cat(va).mean())


def run_learned(net, low, device, kind):
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, low.shape[0], 64):
            xb = torch.from_numpy(low[i:i + 64]).to(device)
            if kind == "habr":
                outs.append(net(xb)[0].cpu().numpy())
            else:
                outs.append(net(xb).cpu().numpy())
    return np.concatenate(outs, 0)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outdir = "runs"
    d = np.load(os.path.join(outdir, "test.npz"))
    low, ref, mask = d["low"], d["ref"], d["mask"]

    percept = lpips.LPIPS(net="alex").to(device).eval()

    methods = {}
    methods["Naive"] = np.clip(low * d["E"][:, None, None, None], 0, 1)
    methods["Gamma"] = gamma_correct(low)
    methods["HE"] = he(low)
    methods["CLAHE"] = clahe(low)
    methods["SSR"] = ssr(low)

    base = 16
    for kind, net in [("BL", M.BaselineNet(in_ch=3, out_ch=3, base=base)),
                      ("HL", M.BaselineNet(in_ch=3, out_ch=3, base=base)),
                      ("HABR", M.HABRNet(in_ch=3, out_ch=3, base=base))]:
        ck_kind = {"BL": "baseline", "HL": "hl", "HABR": "habr"}[kind]
        sd = torch.load(os.path.join(outdir, f"{ck_kind}_base{base}.pt"),
                        map_location=device)["state"]
        net.load_state_dict(sd)
        net = net.to(device)
        methods[kind] = run_learned(net, low, device, ck_kind)

    scores = {}
    for name, out in methods.items():
        scores[name] = lpips_score(percept, out, ref, device)
        print(f"{name:8s} LPIPS {scores[name]:.4f}")

    with open(os.path.join(outdir, "lpips.json"), "w") as f:
        json.dump(scores, f, indent=2)
    print("saved runs/lpips.json")


if __name__ == "__main__":
    main()
