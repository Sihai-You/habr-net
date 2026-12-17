"""Lightweight U-Net and the proposed Highlight-Aware Brightness Recovery (HABR-Net)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(cin, cout)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.conv = DoubleConv(cout * 2, cout)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class Backbone(nn.Module):
    """Shared lightweight encoder-decoder. Returns decoder features + shallow feature."""

    def __init__(self, in_ch=1, base=16):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)
        self.d1 = Down(base, base * 2)
        self.d2 = Down(base * 2, base * 4)
        self.d3 = Down(base * 4, base * 8)
        self.b = Down(base * 8, base * 16)
        self.u1 = Up(base * 16, base * 8)
        self.u2 = Up(base * 8, base * 4)
        self.u3 = Up(base * 4, base * 2)
        self.u4 = Up(base * 2, base)

    def forward(self, x):
        e0 = self.inc(x)
        e1 = self.d1(e0)
        e2 = self.d2(e1)
        e3 = self.d3(e2)
        b = self.b(e3)
        d = self.u1(b, e3)
        d = self.u2(d, e2)
        d = self.u3(d, e1)
        d = self.u4(d, e0)
        return d, e0


class BaselineNet(nn.Module):
    """Previous lightweight U-Net: global L1 + SSIM, sigmoid output."""

    def __init__(self, in_ch=1, out_ch=None, base=16):
        super().__init__()
        self.bb = Backbone(in_ch, base)
        self.out_ch = in_ch if out_ch is None else out_ch
        self.head = nn.Conv2d(base, self.out_ch, 1)

    def forward(self, x):
        d, _ = self.bb(x)
        return torch.sigmoid(self.head(d))


class HABRNet(nn.Module):
    """Highlight-Aware Brightness Recovery network.

    Adds a light-source mask head on the shallow feature map and a differentiable
    highlight roll-off fusion that compresses the reconstructed brightness where the
    mask is active, preventing overexposure/clipping of HDR light sources.
    """

    def __init__(self, in_ch=1, out_ch=None, base=16, tau=0.95, alpha=0.5):
        super().__init__()
        self.bb = Backbone(in_ch, base)
        self.out_ch = in_ch if out_ch is None else out_ch
        self.recon = nn.Conv2d(base, self.out_ch, 1)
        self.mask_head = nn.Sequential(
            nn.Conv2d(base, base // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base // 2, 1, 1),
        )
        self.tau = tau
        self.alpha = alpha

    def forward(self, x):
        d, e0 = self.bb(x)
        y_hat = torch.sigmoid(self.recon(d))      # base enhanced image [0, 1]
        m_hat = torch.sigmoid(self.mask_head(e0))  # soft light-source mask [0, 1]
        roll = torch.relu(y_hat - self.tau)
        out = y_hat - self.alpha * m_hat * roll    # highlight roll-off fusion
        return out, y_hat, m_hat


# ---------------- differentiable SSIM ----------------
def _gaussian_kernel(size=11, sigma=1.5):
    import numpy as np
    coords = np.arange(size) - size // 2
    g = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    g = np.outer(g, g)
    g = g / g.sum()
    return torch.tensor(g, dtype=torch.float32).view(1, 1, size, size)


def ssim_map(y, t, kernel=None, size=11):
    """Per-channel SSIM map (channels are averaged by ssim_loss). Supports C=1 or C=3."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    C = y.shape[1]
    if kernel is None:
        kernel = _gaussian_kernel(size).to(y.device).repeat(C, 1, 1, 1)
    pad = size // 2
    mu_y = F.conv2d(y, kernel, padding=pad, groups=C)
    mu_t = F.conv2d(t, kernel, padding=pad, groups=C)
    mu_y2 = mu_y ** 2
    mu_t2 = mu_t ** 2
    mu_yt = mu_y * mu_t
    sig_y2 = F.conv2d(y * y, kernel, padding=pad, groups=C) - mu_y2
    sig_t2 = F.conv2d(t * t, kernel, padding=pad, groups=C) - mu_t2
    sig_yt = F.conv2d(y * t, kernel, padding=pad, groups=C) - mu_yt
    return ((2 * mu_yt + C1) * (2 * sig_yt + C2)) / ((mu_y2 + mu_t2 + C1) * (sig_y2 + sig_t2 + C2))


def ssim_loss(y, t):
    return 1.0 - ssim_map(y, t).mean()


# ---------------- losses ----------------
def baseline_loss(y, ref, lam_ssim=0.15):
    return F.l1_loss(y, ref) + lam_ssim * ssim_loss(y, ref)


def _halo_clip(y, ref, m_gt, thresh=0.98):
    """Penalize only non-saturated highlight (halo) pixels that exceed thresh."""
    halo = m_gt * (ref < 0.95).float()
    return (halo * torch.relu(y - thresh)).mean()


def habr_loss(out, y_hat, m_hat, ref, m_gt,
              lam_ssim=0.15, lam_hl=2.0, lam_clip=3.0, lam_mask=0.5):
    l1 = F.l1_loss(out, ref)
    ss = ssim_loss(out, ref)
    msum = m_gt.mean() + 1e-6
    l_hl = (m_gt * torch.abs(y_hat - ref)).mean() / msum
    l_clip = _halo_clip(y_hat, ref, m_gt)
    l_mask = F.binary_cross_entropy(m_hat, m_gt)
    return l1 + lam_ssim * ss + lam_hl * l_hl + lam_clip * l_clip + lam_mask * l_mask


def hl_loss(y, ref, m_gt, lam_ssim=0.15, lam_hl=2.0, lam_clip=3.0):
    """Highlight-aware loss applied to a sigmoid baseline (ablation: loss only)."""
    l1 = F.l1_loss(y, ref)
    ss = ssim_loss(y, ref)
    msum = m_gt.mean() + 1e-6
    l_hl = (m_gt * torch.abs(y - ref)).mean() / msum
    l_clip = _halo_clip(y, ref, m_gt)
    return l1 + lam_ssim * ss + lam_hl * l_hl + lam_clip * l_clip


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    bl = BaselineNet(base=16)
    habr = HABRNet(base=16)
    x = torch.randn(2, 1, 96, 96)
    print("BaselineNet params:", count_params(bl))
    print("HABRNet params:", count_params(habr))
    print("baseline out:", bl(x).shape)
    o, y, m = habr(x)
    print("habr out/y/m:", o.shape, y.shape, m.shape)
