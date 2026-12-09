# BloodMNIST – blood cell classification (network trained from scratch)

Project for *Neural networks and deep learning in medical applications* (Akademia Tarnowska).
A **ResNet-18 trained from scratch** (no pretrained weights) classifies 224×224 blood-cell images into 8 classes.
For comparison we also trained a custom `SmallCNN` (2.4 M parameters).

| Model | Parameters | Test accuracy | Macro-F1 | AUC |
|---|---|---|---|---|
| ResNet-18 (from scratch) | 11.2 M | 98.39% | 0.984 | 0.9991 |
| SmallCNN (custom) | 2.4 M | 98.01% | 0.981 | 0.9991 |

Classes: basophil, eosinophil, erythroblast, immature granulocyte, lymphocyte, monocyte, neutrophil, platelet.

## Quick start (run the app – no dataset needed)

Requires **Python 3.10+**. The repository already contains the trained model and sample images.

```bash
git clone https://github.com/dchmurek/bloodmnist.git
cd bloodmnist
```

**Windows** – double-click `run.bat`, or in a terminal:
```
run.bat
```

**macOS / Linux:**
```bash
bash run.sh
```

The first run creates a `.venv` and installs the dependencies (a few minutes, ~1 GB). Later runs start instantly.
The app opens in your browser at `http://localhost:8501`.
Options: `run.bat setup` / `bash run.sh setup` (install only), `... update` (reinstall dependencies).

### What the app does
- **Classification:** pick a folder of samples (`sample_images/`) or upload your own images. Interactive results table (click a row → preview, Grad-CAM, class probabilities), *OK / uncertain / ERROR* statuses, CSV export.
- **Result analysis:** confusion matrix, per-class metrics and confidence calibration computed live with pandas.
- **Model & training:** test metrics, learning curves, EDA and XAI plots.
- **Language and theme:** switch English / Polski and dark / light at the top of the page (default: English, dark).

The true label is read from the file or folder name (e.g. `monocyte_03.png`, `mix_0007__neutrophil.png`), which lets the app compute accuracy. Your own photos work too (without accuracy statistics).

## Project structure
```
src/app_st.py        Streamlit app (main)            src/core.py          preprocessing, ONNX inference, Grad-CAM
src/make_samples.py  builds sample_images/
src/data.py model.py train.py eda.py evaluate.py xai.py export_onnx.py     (training pipeline)
outputs/             trained models (.pt, .onnx), metrics, plots
sample_images/       sample test images: one folder per class, _mixed (random), _hard (model errors)
kaggle_notebook.ipynb   notebook used for training on Kaggle
```

## Retraining / EDA (needs the dataset)

The dataset `bloodmnist_224.npz` (1.5 GB) is **not in the repository** – download it from
**[Google Drive: DATASET_LINK_HERE]** and put it in the project root, next to `README.md`.

```bash
pip install -r requirements-train.txt        # inside the active .venv
python src/eda.py bloodmnist_224.npz
python src/train.py --data bloodmnist_224.npz --model resnet18   # GPU recommended (we used Kaggle, see kaggle_notebook.ipynb)
python src/evaluate.py resnet18 bloodmnist_224.npz
python src/xai.py resnet18 bloodmnist_224.npz
python src/export_onnx.py resnet18 outputs
python src/make_samples.py                    # --mixed 0 = whole test set in _mixed
```
Run all scripts from the project root. `train.py` uses CUDA if available, otherwise the CPU (Apple GPUs are not used – train on Kaggle/Colab instead).

Training setup: AdamW (lr 1e-3, weight decay 1e-4), 3-epoch warmup + cosine annealing, label smoothing 0.05, augmentation (rotation, flips, colour jitter), early stopping (patience 8), checkpoint chosen by validation macro-F1.

## Troubleshooting
- **macOS: `permission denied` on `./run.sh`** → run `bash run.sh`.
- **Windows: DLL blocked by application control when importing pandas** → the app uses pandas 2.x (`pandas<3`), which works; do not upgrade to 3.x.
- **Grad-CAM unavailable** → needs `torch` and `outputs/best_resnet18.pt` (installed via `requirements.txt`).

*Educational tool – not for medical diagnosis.*
