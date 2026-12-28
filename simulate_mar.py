"""Python port of the core MATLAB metal-artifact simulator.

This is a deliberately compact 2D parallel-beam implementation.  It keeps
the important parts of Zhang & Yu / Sakamoto et al.:

* water/bone threshold-based material decomposition
* polychromatic forward projection with Ti/Fe metal
* Poisson noise
* optional water-based beam-hardening correction
* FBP reconstruction

The MATLAB code uses fan-beam geometry; this demo uses
``skimage.transform.radon/iradon`` (parallel beam) for portsability and speed.
The output is therefore a simplified synthetic MAR dataset, not a scanner
projection dataset.

Outputs:
    data/pairs/*.npz   (art, clean, mask)
    data/pairs_manifest.csv
    data/pair_preview.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from skimage.transform import iradon, radon, resize

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PAIR_DIR = DATA_DIR / "pairs"
TABLE_PATH = (
    PROJECT_ROOT.parent
    / "metal_artifact_simulation-master"
    / "src"
    / "xray_characteristic_data.csv"
)

IMAGE_SIZE = 256
N_ANGLES = 360
E0_KEV = 40.0
MU_WATER_E0 = 0.268  # cm^-1, from xray_characteristic_data.csv at 40 keV
MU_AIR = 0.0
I0_PHOTONS = 2.0e7
DENSITY = {"ti": 4.5, "fe": 7.87}  # g/cm^3, typical Ti / Fe
HU_T1 = 100.0
HU_T2 = 1500.0


def load_spectrum() -> list[dict]:
    rows = []
    with TABLE_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            intensity = float(row["Intensity"])
            if intensity <= 0:
                continue
            rows.append(
                {
                    "energy": float(row["Energy"]),
                    "water": float(row["Water"]),
                    "bone": float(row["Bone"]),
                    "ti": float(row["Titanium"]),
                    "fe": float(row["Iron"]),
                    "intensity": intensity,
                }
            )
    if not rows:
        raise RuntimeError("Empty attenuation table")
    return rows


def load_table_at_e0() -> dict:
    with TABLE_PATH.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if abs(float(row["Energy"]) - E0_KEV) < 1e-6:
                return row
    raise RuntimeError(f"No row at {E0_KEV} keV")


def hu_to_mu(hu: np.ndarray, mu_water: float = MU_WATER_E0) -> np.ndarray:
    return hu.astype(np.float32) / 1000.0 * (mu_water - MU_AIR) + mu_water


def mu_to_hu(mu: np.ndarray, mu_water: float = MU_WATER_E0) -> np.ndarray:
    return 1000.0 * (mu - mu_water) / (mu_water - MU_AIR)


def water_correction_coeff(
    rows: list[dict],
    pixel_size_cm: float,
    angles: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Fit p_mono vs. p_poly on a water disk, as in water_correction.m."""
    n = IMAGE_SIZE
    yy, xx = np.ogrid[:n, :n]
    radius = 0.35 * n
    disk = ((xx - n / 2.0) ** 2 + (yy - n / 2.0) ** 2 <= radius**2).astype(
        np.float32
    )
    phantom = disk * MU_WATER_E0
    d_water = radon(phantom, theta=angles, circle=True).astype(np.float64)
    d_water *= pixel_size_cm

    weights = np.array([r["intensity"] for r in rows], dtype=np.float64)
    weights /= weights.sum()
    ratios = np.array([r["water"] / MU_WATER_E0 for r in rows], dtype=np.float64)

    transmission = np.zeros_like(d_water, dtype=np.float64)
    for w, ratio in zip(weights, ratios):
        transmission += w * np.exp(-d_water * ratio)
    p_poly = -np.log(np.clip(transmission, 1e-12, None))
    p_mono = d_water

    coeff = np.polyfit(p_poly.ravel(), p_mono.ravel(), deg=3)
    p_min = float(np.percentile(p_poly, 0.1))
    p_max = float(np.percentile(p_poly, 99.9))
    return coeff.astype(np.float64), p_min, p_max


def apply_water_correction(
    p: np.ndarray,
    coeff: np.ndarray,
    p_min: float,
    p_max: float,
) -> np.ndarray:
    """Apply a cubic water correction with linear extrapolation.

    The calibration is only fitted on a water disk, so p can exceed its
    range for thick body paths and metal rays.  Clipping p to the calibration
    range creates a large dark disk; linear extrapolation keeps the
    correction continuous and avoids that artifact.
    """
    out = np.asarray(p, dtype=np.float64).copy()
    low = out <= p_max
    out[low] = np.polyval(coeff, out[low])
    # derivative of a cubic polynomial
    val_max = float(np.polyval(coeff, p_max))
    deriv = float(3 * coeff[0] * p_max**2 + 2 * coeff[1] * p_max + coeff[2])
    out[~low] = val_max + deriv * (out[~low] - p_max)
    return np.clip(out, 0.0, 30.0)


def simulate_pair(
    clean_hu: np.ndarray,
    mask: np.ndarray,
    material: str,
    rows: list[dict],
    row_e0: dict,
    pixel_size_cm: float,
    angles: np.ndarray,
    rng: np.random.Generator,
    water_coeff: np.ndarray | None,
    p_min: float,
    p_max: float,
    filter_name: str = "ramp",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (artifact_hu, clean_hu, uncorrected_sinogram, metal_trace)."""
    clean = np.clip(clean_hu, -1000.0, 3000.0).astype(np.float32)
    mask_bool = mask.astype(bool)
    mu_image = hu_to_mu(clean)

    # Threshold-based water/bone decomposition, as in MATLAB.
    t1_mu = float(hu_to_mu(np.array([HU_T1], dtype=np.float32))[0])
    t2_mu = float(hu_to_mu(np.array([HU_T2], dtype=np.float32))[0])
    w_bone = np.clip((mu_image - t1_mu) / (t2_mu - t1_mu), 0.0, 1.0)
    w_water = np.clip((t2_mu - mu_image) / (t2_mu - t1_mu), 0.0, 1.0)
    x_bone = (w_bone * mu_image).astype(np.float32)
    x_water = (w_water * mu_image).astype(np.float32)

    # Metal replaces any underlying tissue.
    x_bone[mask_bool] = 0.0
    x_water[mask_bool] = 0.0
    metal_col = "Titanium" if material == "ti" else "Iron"
    mu_metal0 = float(row_e0[metal_col]) * DENSITY[material]
    x_metal = (mask_bool.astype(np.float32) * mu_metal0).astype(np.float32)

    # skimage's Radon transform expects zero outside the reconstruction circle.
    yy, xx = np.ogrid[: x_water.shape[0], : x_water.shape[1]]
    circle_mask = (
        (xx - x_water.shape[1] / 2.0) ** 2
        + (yy - x_water.shape[0] / 2.0) ** 2
        <= (x_water.shape[0] / 2.0 - 2.0) ** 2
    )
    x_water = x_water * circle_mask
    x_bone = x_bone * circle_mask
    x_metal = x_metal * circle_mask

    d_water = radon(x_water, theta=angles, circle=True).astype(np.float64)
    d_bone = radon(x_bone, theta=angles, circle=True).astype(np.float64)
    d_metal = radon(x_metal, theta=angles, circle=True).astype(np.float64)
    d_water *= pixel_size_cm
    d_bone *= pixel_size_cm
    d_metal *= pixel_size_cm

    m0_water = float(row_e0["Water"])
    m0_bone = float(row_e0["Bone"])
    m0_metal = float(row_e0[metal_col])

    weights = np.array([r["intensity"] for r in rows], dtype=np.float64)
    weights /= weights.sum()
    transmission = np.zeros_like(d_water, dtype=np.float64)
    for r, w in zip(rows, weights):
        drr = (
            d_water * (r["water"] / m0_water)
            + d_bone * (r["bone"] / m0_bone)
            + d_metal * (r[material] / m0_metal)
        )
        transmission += w * np.exp(-drr)

    # Poisson detector noise.
    expected = np.clip(transmission, 1e-8, None) * I0_PHOTONS
    counts = rng.poisson(expected)
    p = -np.log(np.clip(counts, 1.0, None) / I0_PHOTONS)
    p = np.clip(p, 0.0, 30.0)
    p_raw = p.copy()
    trace = d_metal > 1e-8

    if water_coeff is not None:
        p = apply_water_correction(p, water_coeff, p_min, p_max)

    rec = iradon(
        p,
        theta=angles,
        filter_name=filter_name,
        interpolation="linear",
        circle=True,
    ).astype(np.float32)
    rec /= pixel_size_cm
    rec = np.clip(rec, 0.0, None)
    art = mu_to_hu(rec).astype(np.float32)
    return art, clean, p_raw, trace


def make_preview(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]],
    out_path: Path,
) -> None:
    n = min(len(items), 6)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(11, 3.2 * n))
    if n == 1:
        axes = np.asarray(axes).reshape(1, 3)
    for row, (clean, art, mask, title) in enumerate(items[:n]):
        axes[row, 0].imshow(clean, cmap="gray", vmin=-1000, vmax=1000)
        axes[row, 0].set_title(f"clean | {title}", fontsize=8)
        axes[row, 1].imshow(art, cmap="gray", vmin=-1000, vmax=1000)
        axes[row, 1].set_title("simulated metal artifact", fontsize=8)
        axes[row, 2].imshow(art, cmap="gray", vmin=-1000, vmax=1000)
        axes[row, 2].imshow(
            np.ma.masked_where(~mask.astype(bool), mask.astype(bool)),
            cmap="autumn",
            alpha=0.7,
        )
        axes[row, 2].set_title("artifact + mask", fontsize=8)
        for c in range(3):
            axes[row, c].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Process only N pairs")
    parser.add_argument(
        "--water-correction",
        action="store_true",
        help="Enable the optional water-polynomial beam-hardening correction",
    )
    parser.add_argument("--angles", type=int, default=N_ANGLES)
    parser.add_argument("--filter", type=str, default="ramp")
    args = parser.parse_args()

    manifest_path = DATA_DIR / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    PAIR_DIR.mkdir(parents=True, exist_ok=True)
    table = load_spectrum()
    row_e0 = load_table_at_e0()
    angles = np.linspace(0.0, 180.0, args.angles, endpoint=False)

    # This small water-disk calibration is done once per run.
    water_coeff = None
    p_min, p_max = 0.0, 10.0
    if args.water_correction:
        # Pixel size is constant for the resampled 469->256 grid.
        pixel_size_cm = 0.703125 * 469.0 / IMAGE_SIZE / 10.0
        water_coeff, p_min, p_max = water_correction_coeff(
            table, pixel_size_cm, angles
        )
        print("water correction coeff:", np.round(water_coeff, 4).tolist())

    pair_rows: list[dict] = []
    preview_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []

    # Group by case so the large NIfTI volume is decompressed only once.
    by_case: dict[str, list[dict]] = {}
    for row in rows:
        by_case.setdefault(row["case_path"], []).append(row)

    for case_path, case_rows in by_case.items():
        img = nib.load(case_path)
        volume = np.asarray(img.dataobj, dtype=np.float32)
        spacing = img.header.get_zooms()[:2]
        # 469 -> 256 resampling: keep the same physical FOV.
        pixel_size_cm = float(spacing[0]) * volume.shape[0] / IMAGE_SIZE / 10.0

        for row in case_rows:
            z = int(row["z"])
            hu = resize(
                volume[:, :, z],
                (IMAGE_SIZE, IMAGE_SIZE),
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            ).astype(np.float32)
            mask = np.load(PROJECT_ROOT / row["mask_rel"]).astype(np.uint8)
            material = row["material"]

            case_seed = int(row["case_id"].rsplit(".", 1)[-1]) % (2**32)
            rng = np.random.default_rng(case_seed ^ (z * 7919) ^ 12345)
            art, clean, sino, trace = simulate_pair(
                hu,
                mask,
                material,
                table,
                row_e0,
                pixel_size_cm,
                angles,
                rng,
                water_coeff,
                p_min,
                p_max,
                args.filter,
            )

            pair_name = f"{row['case_id']}_{z:04d}.npz"
            pair_path = PAIR_DIR / pair_name
            np.savez_compressed(
                pair_path,
                art=art.astype(np.float32),
                clean=clean.astype(np.float32),
                mask=mask.astype(np.uint8),
                sino=sino.astype(np.float32),
                trace=trace.astype(np.uint8),
                pixel_size=np.float32(pixel_size_cm),
            )

            pair_rows.append(
                {
                    "case_id": row["case_id"],
                    "case_path": row["case_path"],
                    "z": z,
                    "material": material,
                    "split": row["split"],
                    "pair_rel": f"data/pairs/{pair_name}",
                }
            )

            if len(preview_items) < 6:
                preview_items.append(
                    (clean, art, mask, f"{row['case_id'][-8:]} z={z} {material}")
                )
            print(
                f"[{len(pair_rows):4d}/{len(rows)}] {row['case_id'][-10:]} z={z} "
                f"{material} clean={clean.min():.0f}..{clean.max():.0f} "
                f"art={art.min():.0f}..{art.max():.0f}"
            )

    out_manifest = DATA_DIR / "pairs_manifest.csv"
    with out_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)

    make_preview(preview_items, DATA_DIR / "pair_preview.png")
    print(f"Wrote {len(pair_rows)} pairs to {PAIR_DIR}")
    print(f"Manifest: {out_manifest}")
    print(f"Preview:  {DATA_DIR / 'pair_preview.png'}")


if __name__ == "__main__":
    main()
