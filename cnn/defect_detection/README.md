# Defect Detector — Track A: CNN Classifier + GradCAM

An industrial defect detection system using EfficientNet-B3 
fine-tuned on the MVTec Anomaly Detection dataset, with 
GradCAM explainability showing *where* defects are detected.

This is Track A of a 3-part computer vision project:
- **Track A (this repo):** CNN Classifier + GradCAM
- **Track B (coming):** Segmentation
- **Track C (coming):** Anomaly Detection

---

## Results (Bottle Category)

| Metric | Score |
|---|---|
| Accuracy | 93.75% |
| F1 Score | 0.9091 |
| AUC-ROC | 0.9833 |
| Avg Precision | 0.9792 |

Zero false positives — every good bottle was correctly passed.  
83% of defects caught at default threshold.  
100% of defects catchable by lowering classification threshold.

---

## GradCAM Examples

The model not only classifies — it shows exactly where 
the defect is.

**Correctly detected contamination (100% confidence):**

The heatmap fires directly on a thread/hair contamination,
following its exact shape and direction.

---

## Demo

🤗 HuggingFace Spaces demo: not deployed yet

---

## Setup

**Requirements:** Python 3.11 recommended. CUDA GPU is optional but recommended for training.

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate       # Mac/Linux

# Install shared project dependencies
pip install -r requirements.txt
```

**Choose one PyTorch setup:**

```bash
# CPU-only setup
pip install -r requirements-cpu.txt

# NVIDIA GPU setup used in this project (CUDA 12.8 wheels)
pip install -r requirements-cu128.txt
```

If you already have a working PyTorch install, you can keep it and just install
the shared dependencies from `requirements.txt`.

**Download the dataset:**
1. Go to https://www.mvtec.com/company/research/datasets/mvtec-ad
2. Download `mvtec_anomaly_detection.tar.xz`
3. Extract into `data/mvtec/`

---

## Usage

**Train:**
```bash
python src/train.py
```

**Evaluate:**
```bash
python src/evaluate.py
```

**Generate GradCAM visualizations:**
```bash
python src/gradcam.py
```

**Run the demo app:**
```bash
python app.py
# Open http://127.0.0.1:7860
```

**Change category** (e.g. leather, cable, hazelnut):  
Edit `configs/config.yaml` → `data.category`  
Then retrain.

---

## Project Structure

```
defect_detection/
├── data/mvtec/              # Dataset (not in git)
├── src/
│   ├── dataset.py           # PyTorch Dataset + Albumentations
│   ├── model.py             # EfficientNet-B3 + GradCAM target layer
│   ├── train.py             # Training loop
│   ├── evaluate.py          # F1, AUC-ROC, confusion matrix
│   ├── gradcam.py           # Heatmap generation
│   └── utils.py             # Logging, checkpointing, seeding
├── configs/config.yaml      # All hyperparameters
├── outputs/
│   ├── checkpoints/         # Saved model weights
│   ├── logs/                # Run logs
│   └── results/             # GradCAM images, plots
├── app.py                   # Gradio demo
├── requirements.txt         # Shared dependencies
├── requirements-cpu.txt     # CPU PyTorch setup
└── requirements-cu128.txt   # CUDA 12.8 PyTorch setup
```

---

## How It Works

**Transfer Learning:** EfficientNet-B3 pretrained on ImageNet 
(1.2M images) is fine-tuned on MVTec bottle images. The network 
already knows how to detect edges, textures, and shapes — we 
teach it what a defect looks like.

**GradCAM:** After prediction, gradients flow backward from the 
"defective" output neuron to the last convolutional layer. Regions 
that contributed most to the defective prediction are highlighted 
in red. This turns a black-box classifier into an interpretable, 
trustworthy system.

**Why this matters in industry:** A factory engineer won't trust 
a system that just says "bad." They need to see where. GradCAM 
provides that localization without requiring pixel-level defect 
annotations during training.

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| Framework | PyTorch | Industry standard for research + production |
| Model | EfficientNet-B3 (timm) | Best accuracy/speed tradeoff for this scale |
| Augmentation | Albumentations | Faster than torchvision, more transforms |
| Explainability | GradCAM (pytorch-grad-cam) | Standard XAI method for CNNs |
| Metrics | scikit-learn | F1, AUC-ROC, confusion matrix |
| Demo | Gradio | One-command deploy to HuggingFace Spaces |

---

## Dataset

MVTec Anomaly Detection dataset — the standard benchmark for 
industrial defect detection research.  
15 categories, real industrial objects and textures.  
Download: https://www.mvtec.com/company/research/datasets/mvtec-ad