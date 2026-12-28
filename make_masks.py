"""Generate XCIST-style 2D metal masks for the first 20 LUNA16 cases.

The mask generator intentionally uses the same simple object description as
XCIST analytic phantoms: an ellipse is described by a center, two half axes,
an in-plane rotation and a material name ("ti" or "fe").

Outputs:
    data/masks/*.npy
    data/manifest.csv
    data/mask_preview.png
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.transform import resize

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"E:\ylzrt\datasets\LUNA16_resampled")
OUT_DIR = PROJECT_ROOT / "data"
MASK_DIR = OUT_DIR / "masks"

IMAGE_SIZE = 256
N_CASES = 20
SLICES_PER_CASE = 10
CASE_SPLIT = (14, 3, 3)  # train / val / test, at patient level


def list_cases() -> list[Path]:
    cases = []
    for child in DATASET_ROOT.iterdir():
        if child.is_dir():
            files = sorted(child.glob("*.nii.gz"))
            if files:
                cases.append(files[0])
    cases.sort(key=lambda p: p.name)
    return cases[:N_CASES]


def body_mask(hu: np.ndarray) -> np.ndarray:
    """Largest connected body region, with holes filled."""
    mask = hu > -500.0
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labels, range(1, n + 1))
    mask = labels == (int(np.argmax(sizes)) + 1)
    mask = ndimage.binary_fill_holes(mask)
    return mask.astype(bool)


def ellipse_mask(
    shape: tuple[int, int],
    center: tuple[float, float],
    radii: tuple[float, float],
    angle: float,
) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    y = yy - center[1]
    x = xx - center[0]
    c, s = math.cos(angle), math.sin(angle)
    xr = c * x + s * y
    yr = -s * x + c * y
    return (xr / radii[0]) ** 2 + (yr / radii[1]) ** 2 <= 1.0


def choose_center(
    rng: np.random.Generator,
    candidates: np.ndarray,
    used: list[tuple[float, float]],
    min_dist: float,
) -> tuple[int, int] | None:
    if not len(candidates):
        return None
    order = rng.permutation(len(candidates))
    for idx in order:
        y, x = candidates[idx]
        if all((x - ux) ** 2 + (y - uy) ** 2 >= min_dist**2 for ux, uy in used):
            return int(y), int(x)
    return None


def make_one_mask(
    hu: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict], str]:
    """Create 1-2 XCIST-style metal ellipses inside soft tissue."""
    body = body_mask(hu)
    dist = ndimage.distance_transform_edt(body)

    soft = body & (hu > -150.0) & (hu < 400.0) & (dist > 12.0)
    if soft.sum() < 250:
        soft = body & (dist > 20.0)
    if soft.sum() < 250:
        soft = body & (dist > 8.0)
    candidates = np.argwhere(soft)

    objects: list[dict] = []
    mask = np.zeros_like(body, dtype=bool)
    used: list[tuple[float, float]] = []
    n_objects = 1 if rng.random() < 0.55 else 2

    for _ in range(n_objects):
        placed = False
        for _attempt in range(80):
            center = choose_center(rng, candidates, used, min_dist=14.0)
            if center is None:
                break
            cy, cx = center
            # XCIST analytic objects use half axes.  At 256x256 the pixel is
            # about 1.29 mm, so radii 3-9 px correspond to 4-12 mm.
            r_major = float(rng.uniform(3.5, 9.0))
            aspect = float(rng.uniform(0.55, 1.35))
            radii = (r_major, max(2.0, r_major * aspect))
            angle = float(rng.uniform(0.0, math.pi))
            candidate_mask = ellipse_mask(hu.shape, (cx, cy), radii, angle)
            candidate_mask &= body
            # Keep the object compact and away from the body boundary.
            if (
                candidate_mask.sum() >= 25
                and candidate_mask.sum() <= 500
                and not (candidate_mask & mask).any()
            ):
                mask |= candidate_mask
                used.append((cx, cy))
                objects.append(
                    {
                        "center_px": [round(cx, 2), round(cy, 2)],
                        "half_axes_px": [round(radii[0], 2), round(radii[1], 2)],
                        "angle_rad": round(angle, 4),
                    }
                )
                placed = True
                break
        if not placed:
            break

    if not objects:
        # Last-resort fallback: place a small disk at the body center.
        ys, xs = np.where(body)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        mask = ellipse_mask(hu.shape, (cx, cy), (5.0, 5.0), 0.0) & body
        objects.append(
            {
                "center_px": [float(cx), float(cy)],
                "half_axes_px": [5.0, 5.0],
                "angle_rad": 0.0,
            }
        )

    # XCIST analytic phantom material names.
    material = "ti" if rng.random() < 0.75 else "fe"
    return mask, objects, material


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    cases = list_cases()
    if len(cases) < N_CASES:
        raise RuntimeError(f"Expected at least {N_CASES} cases, found {len(cases)}")

    case_ids = [p.name.replace(".nii.gz", "") for p in cases]
    shuffled = case_ids[:]
    random.Random(42).shuffle(shuffled)
    split_by_case = {}
    idx = 0
    for name, count in zip(("train", "val", "test"), CASE_SPLIT):
        for case_id in shuffled[idx : idx + count]:
            split_by_case[case_id] = name
        idx += count

    rows: list[dict] = []
    preview_items: list[tuple[np.ndarray, np.ndarray, str]] = []

    for case_path in cases:
        case_id = case_path.name.replace(".nii.gz", "")
        img = nib.load(str(case_path))
        volume = np.asarray(img.dataobj, dtype=np.float32)
        nz = volume.shape[2]
        zs = np.linspace(0.20, 0.80, SLICES_PER_CASE)
        zs = np.unique(np.round(zs * (nz - 1)).astype(int))

        for z in zs:
            z = int(z)
            hu = volume[:, :, z]
            # LUNA16 is RAS; axial 2D images are read as (x, y).  The
            # simulator and CNN use a fixed 256x256 grid.
            hu = resize(
                hu,
                (IMAGE_SIZE, IMAGE_SIZE),
                order=1,
                preserve_range=True,
                anti_aliasing=True,
            ).astype(np.float32)

            case_seed = int(case_id.rsplit(".", 1)[-1]) % (2**32)
            rng = np.random.default_rng(case_seed ^ (z * 1009))
            mask, objects, material = make_one_mask(hu, rng)

            file_name = f"{case_id}_{z:04d}.npy"
            np.save(MASK_DIR / file_name, mask.astype(np.uint8))

            rows.append(
                {
                    "case_id": case_id,
                    "case_path": str(case_path),
                    "z": z,
                    "mask_rel": f"data/masks/{file_name}",
                    "material": material,
                    "n_objects": len(objects),
                    "objects_json": json.dumps(objects, ensure_ascii=False),
                    "split": split_by_case[case_id],
                }
            )

            if len(preview_items) < 8 and (z - int(zs[0])) % max(1, len(zs) // 2) == 0:
                preview_items.append((hu, mask, f"{case_id[-8:]} z={z} {material}"))

    manifest_path = OUT_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Preview image for quick visual QC.
    import matplotlib.pyplot as plt

    n = min(len(preview_items), 8)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (hu, mask, title) in zip(axes[:n], preview_items[:n]):
        ax.imshow(hu, cmap="gray", vmin=-1000, vmax=1000)
        overlay = np.ma.masked_where(~mask, mask)
        ax.imshow(overlay, cmap="autumn", alpha=0.85)
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "mask_preview.png", dpi=140)
    plt.close(fig)

    print(f"Generated {len(rows)} masks for {len(cases)} cases.")
    print(f"Manifest: {manifest_path}")
    print(f"Preview:  {OUT_DIR / 'mask_preview.png'}")


if __name__ == "__main__":
    main()
