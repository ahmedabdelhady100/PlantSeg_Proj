# Union-Box Cropping for Fine-Grained Plant Disease Instance Segmentation with YOLOv11n-seg

This repository contains the experimental runs, trained weights, configuration files, and evaluation metrics for plant disease instance segmentation on the **115-class PlantSeg dataset** using **YOLOv11n-seg**. 

We evaluate the impact of **Union-Box Cropping** (with padding factor $\alpha = 0.15$) against standard full-image baseline training across multiple random seeds (`1`, `2`, `42`), alongside a padding sensitivity analysis ($\alpha \in \{0.00, 0.15, 0.30\}$).

---

## 📁 Repository Structure

Each experiment directory includes the best trained model checkpoint (`weights/best.pt`), hyperparameter configurations (`args.yaml`), epoch-by-epoch training logs (`results.csv`), and evaluation curves (Precision-Recall, F1, and Confusion Matrices).

| Directory | Method | Padding ($\alpha$) | Random Seed | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| `baseline_seed1/` | Full-Image Baseline | N/A | `1` | Multi-seed baseline evaluation |
| `baseline_seed2/` | Full-Image Baseline | N/A | `2` | Multi-seed baseline evaluation |
| `baseline_seed42/` | Full-Image Baseline | N/A | `42` | Multi-seed baseline evaluation |
| `union_alpha0.15_seed1/` | Union-Box Cropping | `0.15` | `1` | Multi-seed proposed method evaluation |
| `union_alpha0.15_seed2/` | Union-Box Cropping | `0.15` | `2` | Multi-seed proposed method evaluation |
| `union_alpha0.15_seed42/` | Union-Box Cropping | `0.15` | `42` | Multi-seed proposed method evaluation |
| `union_alpha0.00_seed42/` | Union-Box Cropping | `0.00` | `42` | Padding sensitivity analysis (tight crop) |
| `union_alpha0.30_seed42/` | Union-Box Cropping | `0.30` | `42` | Padding sensitivity analysis (wide context) |

---

## ⚙️ Environment & Installation

All experiments were conducted using the Ultralytics YOLOv11 framework. To reproduce the environment:

~~~bash
pip install ultralytics>=8.3.0
~~~

---

## 🚀 Usage & Evaluation

### 1. Run Inference with a Trained Checkpoint
You can load any `best.pt` weight file to run instance segmentation on new leaf images:

~~~python
from ultralytics import YOLO

# Load the trained Union-Box YOLOv11n-seg model (Seed 42, alpha=0.15)
model = YOLO("union_alpha0.15_seed42/weights/best.pt")

# Run prediction on an image
results = model.predict(source="path/to/leaf_image.jpg", save=True, conf=0.25)
~~~

### 2. Validate on the PlantSeg Test/Validation Split
To reproduce the reported Box and Mask mAP metrics using your local `data.yaml`:

~~~bash
yolo segment val model=union_alpha0.15_seed42/weights/best.pt data=path/to/data.yaml
~~~

### 3. Reproducing Training
Exact hyperparameters (input resolution, batch size, optimizer settings, learning rate schedule, and seed) for every run are preserved in each folder's `args.yaml`.

~~~bash
yolo segment train data=path/to/data.yaml model=yolo11n-seg.pt seed=42
~~~

---

## 📊 Key Contents per Run Folder

* `weights/best.pt`: Model weights achieving the highest validation fitness score.
* `results.csv`: Complete training and validation metrics across all epochs (`metrics/mAP50(B)`, `metrics/mAP50-95(B)`, `metrics/mAP50(M)`, `metrics/mAP50-95(M)`).
* `args.yaml`: Full record of training hyperparameters and random seed.
* `*.png`: Normalized confusion matrices, F1-confidence curves, and Precision-Recall curves.
