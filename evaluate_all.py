"""Compare uncorrected, LI, BHC, NMAR, 5-layer CNN-MAR, and U-Net."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluate import predict as predict_unet
from train_cnn_mar import ThinCNN
from train_unet import HU_MAX, HU_MIN, SmallUNet, normalize_hu

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULT_DIR = PROJECT_ROOT / "results"
METHODS = ["uncorrected", "LI", "BHC", "NMAR", "CNN-MAR", "U-Net"]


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


def predict_cnn_mar(model, art, bhc, li, device):
    x = np.stack(
        [normalize_hu(art), normalize_hu(bhc), normalize_hu(li)], axis=0
    )[None]
    with torch.no_grad():
        y = model(torch.from_numpy(x).to(device)).cpu().numpy()[0, 0]
    return (y * (HU_MAX - HU_MIN) + HU_MIN).astype(np.float32)


def main() -> None:
    with (DATA_DIR / "pairs_manifest.csv").open("r", encoding="utf-8") as f:
        test_rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    with (DATA_DIR / "baselines_manifest.csv").open("r", encoding="utf-8") as f:
        base_map = {r["baseline_rel"]: r for r in csv.DictReader(f)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet_ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "unet_best.pt", map_location=device)
    unet = SmallUNet(in_ch=2, base=int(unet_ckpt.get("base", 32))).to(device)
    unet.load_state_dict(unet_ckpt["model_state"])
    unet.eval()

    cnn_ckpt = torch.load(PROJECT_ROOT / "checkpoints" / "cnn_mar_best.pt", map_location=device)
    cnn = ThinCNN(in_ch=3, base=int(cnn_ckpt.get("base", 32))).to(device)
    cnn.load_state_dict(cnn_ckpt["model_state"])
    cnn.eval()

    per_image = []
    visual = []
    for row in test_rows:
        data = np.load(PROJECT_ROOT / row["pair_rel"])
        base_rel = row["pair_rel"].replace("data/pairs/", "data/baselines/")
        base = np.load(PROJECT_ROOT / base_rel)
        art = data["art"].astype(np.float32)
        clean = data["clean"].astype(np.float32)
        mask = data["mask"].astype(np.uint8)
        li = base["li"].astype(np.float32)
        bhc = base["bhc"].astype(np.float32)
        nmar = base["nmar"].astype(np.float32)
        cnn_pred = predict_cnn_mar(cnn, art, bhc, li, device)
        unet_pred = predict_unet(unet, art, mask, device)
        preds = [art, li, bhc, nmar, cnn_pred, unet_pred]

        record = {"case_id": row["case_id"], "z": row["z"]}
        for name, pred in zip(METHODS, preds):
            p, s, m = metrics(pred, clean)
            p_out, s_out, m_out = metrics(pred, clean, mask)
            record[f"{name}_psnr"] = p
            record[f"{name}_ssim"] = s
            record[f"{name}_mae"] = m
            record[f"{name}_psnr_out"] = p_out
            record[f"{name}_ssim_out"] = s_out
            record[f"{name}_mae_out"] = m_out
        per_image.append(record)
        if len(visual) < 3:
            visual.append((clean, preds, row))

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    per_path = RESULT_DIR / "all_methods.csv"
    with per_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    lines = [f"test images: {len(per_image)}", ""]
    lines.append("whole image (mean over slices):")
    for name in METHODS:
        values = [r[f"{name}_psnr"] for r in per_image]
        ssim_v = [r[f"{name}_ssim"] for r in per_image]
        mae_v = [r[f"{name}_mae"] for r in per_image]
        lines.append(
            f"{name:12s} PSNR={np.mean(values):6.3f} SSIM={np.mean(ssim_v):7.4f} MAE={np.mean(mae_v):7.2f}"
        )
    lines.append("")
    lines.append("outside metal mask (primary fair comparison):")
    for name in METHODS:
        values = [r[f"{name}_psnr_out"] for r in per_image]
        ssim_v = [r[f"{name}_ssim_out"] for r in per_image]
        mae_v = [r[f"{name}_mae_out"] for r in per_image]
        lines.append(
            f"{name:12s} PSNR={np.mean(values):6.3f} SSIM={np.mean(ssim_v):7.4f} MAE={np.mean(mae_v):7.2f}"
        )
    summary_path = RESULT_DIR / "all_methods_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("per-image:", per_path)

    # Visual comparison: 3 examples, 7 columns.
    cols = ["clean", "uncorrected", "LI", "BHC", "NMAR", "CNN-MAR", "U-Net"]
    fig, axes = plt.subplots(len(visual), len(cols), figsize=(20, 3.3 * len(visual)))
    if len(visual) == 1:
        axes = np.asarray(axes).reshape(1, len(cols))
    for r, (clean, preds, row) in enumerate(visual):
        imgs = [clean] + list(preds)
        for c, (img, name) in enumerate(zip(imgs, cols)):
            axes[r, c].imshow(img, cmap="gray", vmin=-1000, vmax=1000)
            axes[r, c].set_title(
                f"{name} | z={row['z']}" if c == 0 else name, fontsize=8
            )
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "compare_all.png", dpi=150)
    plt.close(fig)
    print("figure:", RESULT_DIR / "compare_all.png")


if __name__ == "__main__":
    main()
