"""Build traditional image-domain MAR baselines from the simulated data.

Methods:
    LI   : linear interpolation across the metal trace in the sinogram
    BHC  : metal-length based beam-hardening correction, followed by FBP
    NMAR : normalized MAR using a thresholded prior image

These are compact 2D implementations on the same parallel-beam geometry as
simulate_mar.py.  They are intended as baselines for the one-week demo, not
as a pixel-exact port of the MATLAB reference code.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage.transform import iradon, radon

from simulate_mar import hu_to_mu, mu_to_hu

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
BASE_DIR = DATA_DIR / "baselines"
IMAGE_SIZE = 256
HU_MIN, HU_MAX = -1000.0, 3000.0


def li_sinogram(sino: np.ndarray, trace: np.ndarray) -> np.ndarray:
    out = sino.copy()
    for a in range(out.shape[1]):
        m = trace[:, a].astype(bool)
        if not m.any():
            continue
        good = ~m
        if good.sum() < 2:
            continue
        out[m, a] = np.interp(
            np.flatnonzero(m), np.flatnonzero(good), out[good, a]
        )
    return out


def fbp(sino: np.ndarray, theta: np.ndarray, pixel_size_cm: float) -> np.ndarray:
    rec = iradon(
        np.clip(sino, 0.0, 30.0),
        theta=theta,
        filter_name="ramp",
        interpolation="linear",
        circle=True,
    ).astype(np.float32)
    rec /= pixel_size_cm
    rec = np.clip(rec, 0.0, None)
    return np.clip(mu_to_hu(rec), HU_MIN, HU_MAX)


def make_bhc(
    sino: np.ndarray,
    sino_li: np.ndarray,
    trace: np.ndarray,
    mask: np.ndarray,
    theta: np.ndarray,
    pixel_size_cm: float,
) -> np.ndarray:
    metal_len = (
        radon(mask.astype(np.float32), theta=theta, circle=True).astype(np.float64)
        * pixel_size_cm
    )
    valid = trace.astype(bool) & np.isfinite(metal_len)
    if valid.sum() < 20:
        return fbp(sino, theta, pixel_size_cm)
    x = metal_len[valid]
    y = (sino - sino_li)[valid]
    # Robustly limit the fit to the central 99% of the difference values.
    lo, hi = np.percentile(y, [1, 99])
    keep = (y >= lo) & (y <= hi)
    if keep.sum() < 20:
        keep = np.ones_like(y, dtype=bool)
    coef = np.polyfit(x[keep], y[keep], deg=3)
    p_bhc = np.clip(sino - np.polyval(coef, metal_len), 0.0, 30.0)
    return fbp(p_bhc, theta, pixel_size_cm)


def make_nmar(
    li_image: np.ndarray,
    sino: np.ndarray,
    trace: np.ndarray,
    theta: np.ndarray,
    pixel_size_cm: float,
) -> np.ndarray:
    # Simple threshold-based prior from the LI image: air -> -1000 HU,
    # soft tissue -> 0 HU, bone preserved.
    prior_hu = li_image.copy()
    prior_hu[li_image < -500.0] = -1000.0
    prior_hu[(li_image >= -500.0) & (li_image <= 300.0)] = 0.0
    y_prior = (
        radon(
            hu_to_mu(prior_hu).astype(np.float32),
            theta=theta,
            circle=True,
        ).astype(np.float64)
        * pixel_size_cm
    )
    y_prior = np.maximum(y_prior, 1e-4)
    p_norm = sino / y_prior
    p_norm_li = li_sinogram(p_norm, trace)
    p_nmar = p_norm_li * y_prior
    return fbp(p_nmar, theta, pixel_size_cm)


def main() -> None:
    rows = list(csv.DictReader((DATA_DIR / "pairs_manifest.csv").open("r", encoding="utf-8")))
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    preview = []
    out_rows = []

    for i, row in enumerate(rows, 1):
        data = np.load(PROJECT_ROOT / row["pair_rel"])
        art = data["art"].astype(np.float32)
        mask = data["mask"].astype(np.uint8)
        sino = data["sino"].astype(np.float32)
        trace = data["trace"].astype(np.uint8)
        pixel_size = float(data["pixel_size"])
        theta = np.linspace(0.0, 180.0, sino.shape[1], endpoint=False)

        sino_li = li_sinogram(sino, trace)
        li = fbp(sino_li, theta, pixel_size)
        bhc = make_bhc(sino, sino_li, trace, mask, theta, pixel_size)
        nmar = make_nmar(li, sino, trace, theta, pixel_size)

        out_name = Path(row["pair_rel"]).name
        np.savez_compressed(
            BASE_DIR / out_name,
            li=li.astype(np.float32),
            bhc=bhc.astype(np.float32),
            nmar=nmar.astype(np.float32),
        )
        out_rows.append(
            {
                "case_id": row["case_id"],
                "z": row["z"],
                "split": row["split"],
                "baseline_rel": f"data/baselines/{out_name}",
            }
        )
        if len(preview) < 6:
            preview.append((data["clean"], art, li, bhc, nmar, row))
        print(f"[{i:03d}/{len(rows)}] {row['case_id'][-10:]} z={row['z']}")

    with (DATA_DIR / "baselines_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    n = len(preview)
    methods = ["clean", "uncorrected", "LI", "BHC", "NMAR"]
    fig, axes = plt.subplots(n, len(methods), figsize=(16, 3.1 * n))
    if n == 1:
        axes = np.asarray(axes).reshape(1, len(methods))
    for r, (clean, art, li, bhc, nmar, row) in enumerate(preview):
        imgs = [clean, art, li, bhc, nmar]
        for c, (img, name) in enumerate(zip(imgs, methods)):
            axes[r, c].imshow(img, cmap="gray", vmin=-1000, vmax=1000)
            axes[r, c].set_title(
                f"{name} | z={row['z']}" if c == 0 else name, fontsize=8
            )
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(DATA_DIR / "baseline_preview.png", dpi=150)
    plt.close(fig)
    print("Wrote", len(out_rows), "baseline sets")
    print(DATA_DIR / "baseline_preview.png")


if __name__ == "__main__":
    main()
