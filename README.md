# CT 金属伪影校正最小 demo

本目录是一个**一周内可跑通**的最小实验，目标不是追求论文级指标，而是完成：

```text
LUNA16 NIfTI
   -> XCIST 风格金属 mask
   -> Python 金属伪影仿真
   -> LI / BHC / NMAR 传统基线
   -> 5 层 CNN-MAR 与残差 U-Net
   -> 统一 PSNR / SSIM / MAE 对比
```

## 数据与规模

- 数据：`E:\ylzrt\datasets\LUNA16_resampled`
- 使用前 20 例 LUNA16
- 每例取 10 个轴位切片
- 共 200 对 `(art, clean, mask)`
- 按患者划分：140 训练 / 30 验证 / 30 测试（14/3/3 例）

## 环境

项目使用 `uv` 和 `pyproject.toml`。

```powershell
cd E:\CT_mental\mar_demo
uv sync
```

`pyproject.toml` 通过 `pytorch-cu128` 索引安装 CUDA 版 PyTorch。本机已确认：

```text
torch 2.11.0+cu128
CUDA available: True
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
```

## 运行顺序

```powershell
uv run python make_masks.py
uv run python simulate_mar.py
uv run python build_baselines.py
uv run python train_unet.py --epochs 60 --batch-size 8 --base 32 --lr 0.0002
uv run python train_cnn_mar.py --epochs 60 --batch-size 8 --base 32
uv run python evaluate_all.py
```

## 脚本说明

### `make_masks.py`

从每例取 10 个轴位切片，在体内软组织区域放置 1–2 个 XCIST analytic phantom 风格的 `ti`/`fe` 椭圆物体，输出二值 mask。

输出：`data/masks/*.npy`、`data/manifest.csv`、`data/mask_preview.png`

### `simulate_mar.py`

MATLAB 金属伪影仿真的 Python 简化版，保留：

- 水/骨阈值分解
- Ti/Fe 多能谱投影
- Poisson 噪声
- FBP 重建
- 可选水校正多项式

同时保存未校正 sinogram、金属 trace 和像素间距，供 LI/BHC/NMAR 使用。

与 MATLAB 版本的差异：**使用平行束 `skimage.transform.radon/iradon`，不是 fan-beam**。默认不做水校正。

输出：`data/pairs/*.npz`、`data/pairs_manifest.csv`、`data/pair_preview.png`

### `build_baselines.py`

生成三种传统 MAR 基线：

- **LI**：金属 trace 内线性插值；
- **BHC**：金属路径长度与投影差拟合的束硬化校正；
- **NMAR**：基于 LI 图像阈值 prior 的归一化金属伪影校正。

输出：`data/baselines/*.npz`、`data/baselines_manifest.csv`、`data/baseline_preview.png`

### `train_unet.py`

- 输入：2 通道 `[artifact, mask]`
- 输出：1 通道干净图像
- 网络：3 层下采样的小 U-Net
- 损失：L1
- 残差形式：初始输出等于输入

输出：`checkpoints/unet_best.pt`

### `train_cnn_mar.py`

简化版 Zhang & Yu CNN-MAR：

- 输入：3 通道 `[uncorrected, BHC, LI]`
- 网络：5 层 3×3 卷积、32 通道、ReLU
- 损失：L1
- 残差形式：初始输出等于输入

注意：这是 PyTorch 简化复现，不是官方 MATLAB 代码，也没有实现论文中的后续 CNN prior 和投影替换步骤。

输出：`checkpoints/cnn_mar_best.pt`

### `evaluate_all.py`

统一评估：

- 未校正
- LI
- BHC
- NMAR
- CNN-MAR
- U-Net

输出：`results/all_methods.csv`、`results/all_methods_summary.txt`、`results/compare_all.png`

## 当前结果

测试集 30 张，来自 3 例患者。

### 金属 mask 外（主要公平对比）

| 方法 | PSNR | SSIM | MAE |
|---|---:|---:|---:|
| 未校正 | 25.946 | 0.5654 | 125.46 |
| LI | 26.381 | 0.5683 | 124.14 |
| BHC | 26.184 | 0.5637 | 128.64 |
| NMAR | 26.517 | 0.5700 | 121.54 |
| CNN-MAR | 31.624 | 0.8524 | 56.27 |
| U-Net | **34.618** | **0.9099** | **41.19** |

### 全图

| 方法 | PSNR | SSIM | MAE |
|---|---:|---:|---:|
| 未校正 | 24.170 | 0.5509 | 132.27 |
| LI | 26.354 | 0.5527 | 124.67 |
| BHC | 26.137 | 0.5491 | 129.24 |
| NMAR | 26.507 | 0.5554 | 121.78 |
| CNN-MAR | 31.574 | 0.8530 | 56.59 |
| U-Net | **34.522** | **0.9133** | **41.53** |

说明：

- 当前目标是**无金属干净图**，LI 和 CNN 会去除金属，BHC/NMAR 会保留金属；因此全图指标对 BHC/NMAR 不公平，**优先看金属外指标**；
- 当前简化仿真没有完整的扫描仪 water/bone 标定，存在整体 HU 偏移，传统基线偏低；做后验全局均值对齐后，NMAR 约 28.2 dB，CNN-MAR 约 31.9 dB，U-Net 约 34.8 dB，差距仍然存在；
- 传统方法结果依赖当前简化的平行束几何与噪声设置，不代表其原始论文性能；
- 结果来自 20 例、200 对合成数据，不能作为真实临床性能结论。
