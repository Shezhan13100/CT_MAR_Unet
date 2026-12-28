"""Evaluate the trained U-Net and save a simple before/after figure."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from train_unet import HU_MAX, HU_MIN, SmallUNet, normalize_hu

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
CKPT_PATH = PROJECT_ROOT / "checkpoints" / "unet_best.pt"


def denormalize(x: np.ndarray) -> np.ndarray:
    return (x * (HU_MAX - HU_MIN) + HU_MIN).astype(np.float32)


def metrics(pred: np.ndarray, clean: np.ndarray, mask: np.ndarray | None = None):
    pred = np.clip(pred, HU_MIN, HU_MAX)
    clean = np.clip(clean, HU_MIN, HU_MAX)
    if mask is not None:
        keep = ~mask.astype(bool)
        pred = pred[keep]
        clean = clean[keep]
    psnr = float(peak_signal_noise_ratio(clean, pred, data_range=HU_MAX - HU_MIN))
    ssim = float(structural_similarity(clean, pred, data_range=HU_MAX - HU_MIN))
    mae = float(np.mean(np.abs(pred - clean)))
    return psnr, ssim, mae


def read_test_rows() -> list[dict]:
    with (DATA_DIR / "pairs_manifest.csv").open("r", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "test"]


def predict(model: torch.nn.Module, art: np.ndarray, mask: np.ndarray, device):
    x = np.stack([normalize_hu(art), mask.astype(np.float32)], axis=0)[None]
    with torch.no_grad():
        y = model(torch.from_numpy(x).to(device)).cpu().numpy()[0, 0]
    return denormalize(y)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CKPT_PATH)
    args = parser.parse_args()

    rows = read_test_rows()
    if not rows:
        raise RuntimeError("No test rows in data/pairs_manifest.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = SmallUNet(in_ch=2, base=int(ckpt.get("base", 32))).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    per_image = []
    visual = []

    for row in rows:
        data = np.load(PROJECT_ROOT / row["pair_rel"])
        art = data["art"].astype(np.float32)
        clean = data["clean"].astype(np.float32)
        mask = data["mask"].astype(np.uint8)
        pred = predict(model, art, mask, device)

        psnr_art, ssim_art, mae_art = metrics(art, clean)
        psnr_pred, ssim_pred, mae_pred = metrics(pred, clean)
        psnr_out, ssim_out, mae_out = metrics(pred, clean, mask)
        per_image.append(
            {
                "case_id": row["case_id"],
                "z": row["z"],
                "psnr_art": psnr_art,
                "ssim_art": ssim_art,
                "mae_art": mae_art,
                "psnr_pred": psnr_pred,
                "ssim_pred": ssim_pred,
                "mae_pred": mae_pred,
                "psnr_pred_outside": psnr_out,
                "ssim_pred_outside": ssim_out,
                "mae_pred_outside": mae_out,
            }
        )
        if len(visual) < 3:
            visual.append((clean, art, pred, mask, row))

    per_path = RESULT_DIR / "test_metrics.csv"
    with per_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    keys = [
        "psnr_art",
        "ssim_art",
        "mae_art",
        "psnr_pred",
        "ssim_pred",
        "mae_pred",
        "psnr_pred_outside",
        "ssim_pred_outside",
        "mae_pred_outside",
    ]
    mean = {k: float(np.mean([r[k] for r in per_image])) for k in keys}
    summary = RESULT_DIR / "summary.txt"
    with summary.open("w", encoding="utf-8") as f:
        f.write(f"test images: {len(per_image)}\n")
        f.write(
            "uncorrected: PSNR={psnr_art:.3f} SSIM={ssim_art:.4f} MAE={mae_art:.2f}\n".format(
                **mean
            )
        )
        f.write(
            "CNN:         PSNR={psnr_pred:.3f} SSIM={ssim_pred:.4f} MAE={mae_pred:.2f}\n".format(
                **mean
            )
        )
        f.write(
            "CNN outside metal: PSNR={psnr_pred_outside:.3f} "
            "SSIM={ssim_pred_outside:.4f} MAE={mae_pred_outside:.2f}\n".format(**mean)
        )

    print(summary.read_text(encoding="utf-8"))
    print("per-image:", per_path)

    # Simple visual result.
    n = len(visual)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.1 * n))
    if n == 1:
        axes = np.asarray(axes).reshape(1, 3)
    for row_idx, (clean, art, pred, mask, row) in enumerate(visual):
        axes[row_idx, 0].imshow(clean, cmap="gray", vmin=-1000, vmax=1000)
        axes[row_idx, 0].set_title(f"clean | z={row['z']}", fontsize=8)
        axes[row_idx, 1].imshow(art, cmap="gray", vmin=-1000, vmax=1000)
        axes[row_idx, 1].set_title("uncorrected", fontsize=8)
        axes[row_idx, 2].imshow(pred, cmap="gray", vmin=-1000, vmax=1000)
        axes[row_idx, 2].set_title("CNN corrected", fontsize=8)
        for c in range(3):
            axes[row_idx, c].axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "compare.png", dpi=150)
    plt.close(fig)
    print("figure:", RESULT_DIR / "compare.png")


if __name__ == "__main__":
    main()
