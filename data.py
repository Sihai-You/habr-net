"""Synthetic benchmark for highlight-aware low-light enhancement.

The scene is modeled in the linear (RAW-like) domain:
    L(x)   = B(x) + P(x)                 # linear radiance
    I_ref  = clip(B + Tone(P), 0, 1)     # well-exposed reference (highlights compressed)
    I_low  = clip(L / E + noise, 0, 1)   # short-exposure input (dark + noisy)

where B is a diffuse background and P are HDR light sources (core + halo).
A global linear gain by E recovers B but clips P -> overexposure (flat white blob).
The highlight-aware method must compress P while linearly recovering B.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def _smooth_field(shape, rng, n=6):
    H, W = shape
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))
    f = np.zeros(shape, dtype=np.float32)
    for _ in range(n):
        cx = rng.uniform(0, W)
        cy = rng.uniform(0, H)
        sx = rng.uniform(W * 0.15, W * 0.55)
        sy = rng.uniform(H * 0.15, H * 0.55)
        amp = rng.uniform(-0.6, 0.6)
        f += amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    return f


def _texture(shape, rng):
    H, W = shape
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))
    freq = rng.uniform(2.0, 5.0)
    ph = rng.uniform(0, 2 * np.pi)
    t = np.sin(freq * 2 * np.pi * xx / W + ph) * np.sin(freq * 2 * np.pi * yy / H + ph)
    return t.astype(np.float32)


def gen_scene(shape=(96, 96), rng=None, n_lights=None, peak_range=(2.5, 5.5)):
    """Generate one scene. Returns B, P, I_ref, M_gt (linear-domain HDR parts)."""
    if rng is None:
        rng = np.random.default_rng()
    H, W = shape
    xx, yy = np.meshgrid(np.arange(W), np.arange(H))

    # Diffuse background (normal-exposure albedo)
    B = 0.30 + 0.28 * np.clip(_smooth_field(shape, rng), -1, 1) + 0.04 * _texture(shape, rng)
    B = np.clip(B, 0.08, 0.72).astype(np.float32)

    # HDR light sources (core + halo)
    P = np.zeros(shape, dtype=np.float32)
    if n_lights is None:
        n_lights = int(rng.integers(2, 5))
    for _ in range(n_lights):
        cx = rng.uniform(W * 0.18, W * 0.82)
        cy = rng.uniform(H * 0.18, H * 0.82)
        peak = rng.uniform(*peak_range)
        s_core = rng.uniform(1.0, 2.2)
        halo_amp = rng.uniform(0.4, 0.7) * peak
        s_halo = rng.uniform(5.0, 12.0)
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        P += peak * np.exp(-r2 / (2 * s_core ** 2)) + halo_amp * np.exp(-r2 / (2 * s_halo ** 2))

    L = B + P

    # Reference: background linear, light source compressed (photographic tone curve)
    tone_P = P / (1.0 + P)
    I_ref = np.clip(B + tone_P, 0.0, 1.0).astype(np.float32)

    # Soft highlight mask (light-source halo) -> supervision for the mask head
    M_gt = np.clip((P - 0.35) / 0.6, 0.0, 1.0)
    M_gt = gaussian_filter(M_gt, sigma=1.5)
    M_gt = np.clip(M_gt, 0.0, 1.0).astype(np.float32)

    return B, P, L, I_ref, M_gt


def to_lowlight(L, rng, E=None, E_range=(70.0, 130.0), shot_scale=0.10, read_sigma=0.008):
    """Short-exposure linear capture with Poisson-like shot + read noise."""
    if E is None:
        E = rng.uniform(*E_range)
    low = L / E
    shot = np.sqrt(np.maximum(low, 0.0)) * rng.normal(0.0, shot_scale, L.shape)
    read = rng.normal(0.0, read_sigma, L.shape)
    low = np.maximum(low + shot + read, 0.0).astype(np.float32)
    return low, float(E)


def generate_dataset(n, shape=(96, 96), seed=0, save_path=None):
    rng = np.random.default_rng(seed)
    lows = np.zeros((n, 1, *shape), dtype=np.float32)
    refs = np.zeros((n, 1, *shape), dtype=np.float32)
    masks = np.zeros((n, 1, *shape), dtype=np.float32)
    Es = np.zeros((n,), dtype=np.float32)
    for i in range(n):
        B, P, L, I_ref, M_gt = gen_scene(shape, rng)
        low, E = to_lowlight(L, rng)
        lows[i, 0] = low
        refs[i, 0] = I_ref
        masks[i, 0] = M_gt
        Es[i] = E
    if save_path is not None:
        np.savez_compressed(save_path, low=lows, ref=refs, mask=masks, E=Es)
    return lows, refs, masks, Es


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = sys.argv[3] if len(sys.argv) > 3 else "sample.npz"
    generate_dataset(n, seed=seed, save_path=out)
    print("generated", n, "samples ->", out)
