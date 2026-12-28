"""Train a simplified Zhang & Yu style 5-layer CNN-MAR baseline.

Input:  [uncorrected, BHC, LI]  (3 channels)
Target: clean CT
Backbone: five 3x3 convolutional layers, 32 channels, ReLU
The output is written in residual form for stable training, but the
architecture and 3-channel input follow the image-domain CNN-MAR idea.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from train_unet import HU_MAX, HU_MIN, normalize_hu

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CKPT_DIR = PROJECT_ROOT / "checkpoints"


class CNNMARDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        data = np.load(PROJECT_ROOT / row["pair_rel"])
        base = np.load(PROJECT_ROOT / row["baseline_rel"])
        art = normalize_hu(data["art"])
        clean = normalize_hu(data["clean"])
        bhc = normalize_hu(base["bhc"])
        li = normalize_hu(base["li"])

        x = torch.from_numpy(np.stack([art, bhc, li], axis=0))
        y = torch.from_numpy(clean)[None]

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                y = torch.flip(y, dims=[2])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                y = torch.flip(y, dims=[1])
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=[1, 2])
                y = torch.rot90(y, k, dims=[1, 2])
        return x, y


class ThinCNN(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.net(x)
        return torch.clamp(x[:, :1] + residual, 0.0, 1.0)


def read_rows(split: str) -> list[dict]:
    with (DATA_DIR / "pairs_manifest.csv").open("r", encoding="utf-8") as f:
        pairs = {r["pair_rel"]: r for r in csv.DictReader(f)}
    with (DATA_DIR / "baselines_manifest.csv").open("r", encoding="utf-8") as f:
        base = list(csv.DictReader(f))
    out = []
    for row in base:
        if row["split"] != split:
            continue
        merge = row.copy()
        merge.update(pairs[row["baseline_rel"].replace("data/baselines/", "data/pairs/")])
        out.append(merge)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base", type=int, default=32)
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train_rows = read_rows("train")
    val_rows = read_rows("val")
    if not train_rows or not val_rows:
        raise RuntimeError("No train/val rows; run build_baselines.py first")

    train_loader = DataLoader(
        CNNMARDataset(train_rows, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        CNNMARDataset(val_rows, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = ThinCNN(in_ch=3, base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in tqdm(train_loader, desc=f"train {epoch:02d}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_rows)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss += criterion(model(x), y).item() * x.size(0)
        val_loss /= len(val_rows)
        history.append({"epoch": epoch, "train_l1": train_loss, "val_l1": val_loss})
        print(f"epoch {epoch:02d} train_l1={train_loss:.5f} val_l1={val_loss:.5f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "val_l1": val_loss,
                    "base": args.base,
                },
                CKPT_DIR / "cnn_mar_best.pt",
            )
            print(f"  saved best checkpoint (val_l1={val_loss:.5f})")

    with (CKPT_DIR / "cnn_mar_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_l1", "val_l1"])
        writer.writeheader()
        writer.writerows(history)
    print("best val_l1:", best_val)
    print("checkpoint:", CKPT_DIR / "cnn_mar_best.pt")


if __name__ == "__main__":
    main()
