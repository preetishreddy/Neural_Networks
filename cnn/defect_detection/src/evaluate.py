import os
import sys
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
from tqdm import tqdm

sys.path.append(str(Path(__file__).parent.parent))

from src.dataset import create_mvtec_datasets
from src.model import build_model, load_checkpoint


# ─────────────────────────────────────────────
# CONFIG LOADER
# ─────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ─────────────────────────────────────────────
# INFERENCE — GET PREDICTIONS
# ─────────────────────────────────────────────

def get_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device
) -> tuple:
    """
    Run the model on all batches in loader.

    Returns three aligned lists:
        all_labels:  true class indices  [0, 1, 0, 1, ...]
        all_preds:   predicted class indices [0, 1, 1, 1, ...]
        all_probs:   predicted probability of class 1 (defective)
                     [0.02, 0.97, 0.88, 0.61, ...]

    We need probabilities (not just predicted classes) for AUC-ROC,
    because AUC-ROC evaluates the quality of the score itself,
    not just the binary decision at threshold 0.5.
    """
    model.eval()

    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Running inference"):
            images = images.to(device)
            outputs = model(images)

            # Convert logits to probabilities
            probs = torch.softmax(outputs, dim=1)

            # Predicted class = index of highest probability
            _, predicted = outputs.max(dim=1)

            # Collect results — move to CPU and convert to numpy
            # We accumulate numpy arrays, not tensors, to avoid
            # holding the entire computation graph in memory
            all_labels.extend(labels.numpy())
            all_preds.extend(predicted.cpu().numpy())

            # probs[:, 1] = probability of class 1 (defective)
            # This is the "score" used by AUC-ROC
            all_probs.extend(probs[:, 1].cpu().numpy())

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs)
    )


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray
) -> dict:
    """
    Compute all evaluation metrics from predictions.

    Args:
        labels: true class indices
        preds:  predicted class indices (threshold = 0.5)
        probs:  predicted probability of defective class

    Returns:
        dict of metric names → values
    """

    # F1 score for the defective class specifically
    # pos_label=1 means "defective" is what we care about detecting
    f1 = f1_score(labels, preds, pos_label=1, zero_division=0)

    # AUC-ROC — needs probabilities, not binary predictions
    # Will raise an error if only one class is present in labels
    # (can't compute ROC with only one class)
    try:
        auc_roc = roc_auc_score(labels, probs)
    except ValueError:
        auc_roc = float("nan")
        print("Warning: AUC-ROC could not be computed (only one class in labels)")

    # Average Precision — area under the Precision-Recall curve
    # Better than AUC-ROC when classes are severely imbalanced
    # AP=1.0 is perfect, AP close to class prevalence is random
    try:
        avg_precision = average_precision_score(labels, probs)
    except ValueError:
        avg_precision = float("nan")

    # Basic accuracy for reference (not our primary metric)
    accuracy = (preds == labels).mean()

    # Confusion matrix
    cm = confusion_matrix(labels, preds)

    # sklearn's classification_report gives precision, recall, F1
    # per class in a formatted string — useful for printing
    report = classification_report(
        labels, preds,
        target_names=["Good", "Defective"],
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "f1": f1,
        "auc_roc": auc_roc,
        "avg_precision": avg_precision,
        "confusion_matrix": cm,
        "classification_report": report
    }


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    save_path: str
) -> None:
    """
    Plot and save a confusion matrix heatmap.

    We normalize by true labels (rows) so each cell shows
    the fraction of that true class predicted as each class.
    This makes it easy to see recall per class regardless
    of class size.
    """
    # Normalize: divide each row by its sum
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",           # integer format
        cmap="Blues",
        xticklabels=["Good", "Defective"],
        yticklabels=["Good", "Defective"],
        ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    # Normalized rates
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",         # float format with 2 decimals
        cmap="Blues",
        xticklabels=["Good", "Defective"],
        yticklabels=["Good", "Defective"],
        ax=axes[1]
    )
    axes[1].set_title("Confusion Matrix (Normalized)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix → {save_path}")


def plot_roc_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    auc_roc: float,
    save_path: str
) -> None:
    """
    Plot and save the ROC curve.

    The ROC curve shows the tradeoff between catching real defects
    (TPR/recall) and incorrectly flagging good items (FPR) across
    all possible classification thresholds.

    The diagonal line represents random guessing (AUC = 0.5).
    A good model hugs the top-left corner (AUC close to 1.0).
    """
    fpr, tpr, thresholds = roc_curve(labels, probs, pos_label=1)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color="steelblue", lw=2,
             label=f"ROC Curve (AUC = {auc_roc:.4f})")

    # Diagonal = random classifier baseline
    plt.plot([0, 1], [0, 1], color="gray", lw=1,
             linestyle="--", label="Random (AUC = 0.5)")

    plt.xlabel("False Positive Rate (Good wrongly flagged)")
    plt.ylabel("True Positive Rate (Defects caught)")
    plt.title("ROC Curve — Defect Detection")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC curve → {save_path}")


def plot_precision_recall_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    avg_precision: float,
    save_path: str
) -> None:
    """
    Plot and save the Precision-Recall curve.

    More informative than ROC when the dataset is imbalanced.
    The baseline (random classifier) is a horizontal line at
    the positive class prevalence (fraction of defective images).
    """
    precision, recall, thresholds = precision_recall_curve(
        labels, probs, pos_label=1
    )

    # Baseline: a random classifier's precision equals class prevalence
    baseline = labels.mean()

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color="darkorange", lw=2,
             label=f"PR Curve (AP = {avg_precision:.4f})")
    plt.axhline(y=baseline, color="gray", lw=1, linestyle="--",
                label=f"Random baseline (AP = {baseline:.2f})")

    plt.xlabel("Recall (Defects caught)")
    plt.ylabel("Precision (Correct when flagging defective)")
    plt.title("Precision-Recall Curve — Defect Detection")
    plt.legend(loc="upper right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved PR curve → {save_path}")


# ─────────────────────────────────────────────
# MAIN EVALUATION FUNCTION
# ─────────────────────────────────────────────

def evaluate(config_path: str = "configs/config.yaml") -> dict:

    config = load_config(config_path)

    # ── Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Dataset — we only need the test split here
    datasets = create_mvtec_datasets(
        data_root=config["data"]["root"],
        category=config["data"]["category"],
        image_size=config["data"]["image_size"],
        val_split=config["data"]["val_split"],
        seed=config["data"]["seed"]
    )

    test_loader = DataLoader(
        datasets["test"],
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        num_workers=config["data"]["num_workers"]
    )

    # ── Build model and load best checkpoint
    model = build_model(
        architecture=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,   # We're loading our own weights, not ImageNet
        dropout_rate=config["model"]["dropout_rate"]
    )

    checkpoint_path = os.path.join(
        config["output"]["checkpoint_dir"],
        config["output"]["best_model_name"].format(
            category=config["data"]["category"]
        )
    )
    model = load_checkpoint(model, checkpoint_path, device)

    # ── Run inference
    print(f"\nEvaluating on test set ({len(datasets['test'])} images)...")
    labels, preds, probs = get_predictions(model, test_loader, device)

    # ── Compute metrics
    metrics = compute_metrics(labels, preds, probs)

    # ── Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"F1 Score:          {metrics['f1']:.4f}")
    print(f"AUC-ROC:           {metrics['auc_roc']:.4f}")
    print(f"Avg Precision:     {metrics['avg_precision']:.4f}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("Confusion Matrix (raw counts):")
    print(metrics["confusion_matrix"])

    # ── Save plots
    results_dir = config["output"]["results_dir"]

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        save_path=os.path.join(results_dir, "confusion_matrix.png")
    )

    if not np.isnan(metrics["auc_roc"]):
        plot_roc_curve(
            labels, probs, metrics["auc_roc"],
            save_path=os.path.join(results_dir, "roc_curve.png")
        )
        plot_precision_recall_curve(
            labels, probs, metrics["avg_precision"],
            save_path=os.path.join(results_dir, "pr_curve.png")
        )

    print(f"\nAll plots saved to: {results_dir}")
    return metrics


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    evaluate(config_path="configs/config.yaml")