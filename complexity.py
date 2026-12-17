"""Complexity & efficiency analysis: parameters, FLOPs and inference latency.

Compares the baseline U-Net (BL) against the proposed HABR-Net at the benchmark
resolution (96x96) and at 1080p (1920x1080), reporting parameters, multiply-accumulate
operations (MACs) and GPU inference latency.
"""
import json
import torch

import model as M


def count_flops(model, input_shape, device):
    """Count MACs per conv layer via forward hooks (no extra dependencies)."""
    counts = {}

    def make_hook(name):
        def hook(m, inp, out):
            x = inp[0]
            if isinstance(m, torch.nn.Conv2d):
                macs = out.numel() * m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
            elif isinstance(m, torch.nn.ConvTranspose2d):
                macs = x.numel() * m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
            else:
                return
            counts[name] = counts.get(name, 0) + macs
        return hook

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            hooks.append(m.register_forward_hook(make_hook(name)))
    model.eval()
    x = torch.randn(1, *input_shape, device=device)
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return counts


def bench(model, shape, device, iters=100, warmup=20):
    """Mean GPU inference latency (ms) over `iters` forward passes."""
    model.eval()
    x = torch.randn(1, *shape, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                model(x)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / iters
        else:
            import time
            t0 = time.time()
            for _ in range(iters):
                model(x)
            return (time.time() - t0) / iters * 1000.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = 16
    report = {}

    for name, net in [("BL", M.BaselineNet(in_ch=3, out_ch=3, base=base)),
                      ("HABR", M.HABRNet(in_ch=3, out_ch=3, base=base))]:
        net = net.to(device)
        net.eval()
        n_params = M.count_params(net)
        for tag, shape in [("96x96", (3, 96, 96)), ("1080p", (3, 1920, 1088))]:
            macs = sum(count_flops(net, shape, device).values())
            flops = 2 * macs
            lat = bench(net, shape, device)
            key = f"{name}_{tag}"
            report[key] = dict(params=n_params, macs=int(macs), flops=int(flops),
                               latency_ms=round(lat, 4))
            print(f"{name:5s} @ {tag:6s}  params={n_params:7d}  "
                  f"MACs={macs/1e6:9.3f} M  FLOPs={flops/1e6:9.3f} M  latency={lat:.4f} ms")

    with open("runs/complexity.json", "w") as f:
        json.dump(report, f, indent=2)
    print("saved runs/complexity.json")


if __name__ == "__main__":
    main()
