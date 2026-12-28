"""Train a small 2D U-Net on the synthetic MAR pairs.

Input:  [artifact_hu, metal_mask]  (2 channels)
Target: clean_hu                   (1 channel)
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

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
HU_MIN, HU_MAX = -1000.0, 3000.0


def normalize_hu(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, HU_MIN, HU_MAX)
    return ((x - HU_MIN) / (HU_MAX - HU_MIN)).astype(np.float32)


class MARDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        data = np.load(PROJECT_ROOT / row["pair_rel"])
        art = normalize_hu(data["art"])
        clean = normalize_hu(data["clean"])
        mask = data["mask"].astype(np.float32)

        art_t = torch.from_numpy(art)[None]
        clean_t = torch.from_numpy(clean)[None]
        mask_t = torch.from_numpy(mask)[None]
        x = torch.cat([art_t, mask_t], dim=0)

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=[2])
                clean_t = torch.flip(clean_t, dims=[2])
            if random.random() < 0.5:
                x = torch.flip(x, dims=[1])
                clean_t = torch.flip(clean_t, dims=[1])
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=[1, 2])
                clean_t = torch.rot90(clean_t, k, dims=[1, 2])
        return x, clean_t


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallUNet(nn.Module):
    def __init__(self, in_ch: int = 2, base: int = 32):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(base, base * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool3 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 4, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)
        # Residual formulation: start as identity (output = artifact image),
        # then learn the correction.  This avoids a badly initialized U-Net
        # producing many more errors than the uncorrected input.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([e3, d3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([e2, d2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([e1, d1], dim=1))
        residual = self.out(d1)
        return torch.clamp(x[:, :1] + residual, 0.0, 1.0)


def read_rows(split: str | None = None) -> list[dict]:
    with (DATA_DIR / "pairs_manifest.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split is not None:
        rows = [r for r in rows if r["split"] == split]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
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
        raise RuntimeError("No train/val rows; run make_masks.py and simulate_mar.py first")

    train_ds = MARDataset(train_rows, augment=True)
    val_ds = MARDataset(val_rows, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = SmallUNet(in_ch=2, base=args.base).to(device)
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
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                val_loss += criterion(pred, y).item() * x.size(0)
        val_loss /= len(val_ds)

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
                CKPT_DIR / "unet_best.pt",
            )
            print(f"  saved best checkpoint (val_l1={val_loss:.5f})")

    with (CKPT_DIR / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_l1", "val_l1"])
        writer.writeheader()
        writer.writerows(history)

    print("best val_l1:", best_val)
    print("checkpoint:", CKPT_DIR / "unet_best.pt")


if __name__ == "__main__":
    main()
