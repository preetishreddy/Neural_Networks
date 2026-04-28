import os
import sys
import cv2
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.append(str(Path(__file__).parent.parent))

from src.dataset import create_mvtec_datasets, get_val_transforms, GOOD_LABEL, DEFECT_LABEL
from src.model import build_model, load_checkpoint, get_target_layer


# ─────────────────────────────────────────────
# CONFIG LOADER
# ─────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        import yaml
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# CORE GRADCAM FUNCTION
# ─────────────────────────────────────────────

def generate_gradcam(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_layer,
    target_class: int,
    device: torch.device
) -> np.ndarray:
    """
    Generate a GradCAM heatmap for one image.

    Args:
        model:         Trained model in eval mode
        image_tensor:  Preprocessed image tensor, shape [1, 3, H, W]
                       (batch dimension included, on CPU)
        target_layer:  The conv layer to hook into (from get_target_layer)
        target_class:  Which class to explain.
                       0 = explain "good" prediction
                       1 = explain "defective" prediction
                       Always use 1 for defect detection — we want to see
                       what makes the model say "defective"
        device:        Compute device

    Returns:
        grayscale_cam: np.ndarray of shape [H, W], values in [0, 1]
                       This is the raw heatmap before colorizing
    """

    # ClassifierOutputTarget tells GradCAM which output neuron to
    # differentiate with respect to.
    # Using target_class=1 means: "show me what regions caused the
    # model to predict DEFECTIVE"
    # This is almost always what you want for defect detection.
    targets = [ClassifierOutputTarget(target_class)]

    # GradCAM context manager:
    # __enter__ registers the hooks on target_layer
    # __exit__ removes the hooks (important — leaving hooks attached
    # causes memory leaks and incorrect results on subsequent calls)
    with GradCAM(model=model, target_layers=[target_layer]) as cam:

        # image_tensor must be on the same device as the model
        input_tensor = image_tensor.to(device)

        # cam() runs the forward pass, backward pass, and heatmap generation
        # Returns shape [batch_size, H, W] — one heatmap per image
        grayscale_cam = cam(
            input_tensor=input_tensor,
            targets=targets
        )

    # We passed one image, so take index [0] → shape [H, W]
    return grayscale_cam[0]


# ─────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────

def visualize_gradcam(
    original_image: np.ndarray,
    grayscale_cam: np.ndarray,
    label: int,
    prediction: int,
    confidence: float,
    save_path: str
) -> None:
    """
    Create and save a 3-panel visualization:
        Panel 1: Original image
        Panel 2: GradCAM heatmap only
        Panel 3: Heatmap overlaid on original

    Args:
        original_image:  Raw image as np.ndarray, shape [H, W, 3],
                         values in [0, 1] (float, RGB)
        grayscale_cam:   Heatmap from generate_gradcam, shape [H, W],
                         values in [0, 1]
        label:           True class (0=good, 1=defective)
        prediction:      Predicted class (0=good, 1=defective)
        confidence:      Model's confidence in its prediction (0-1)
        save_path:       Where to save the PNG
    """

    class_names = {GOOD_LABEL: "Good", DEFECT_LABEL: "Defective"}
    label_name = class_names[label]
    pred_name = class_names[prediction]

    # Determine if prediction was correct
    correct = label == prediction
    status = "✓ CORRECT" if correct else "✗ WRONG"

    # show_cam_on_image overlays the heatmap on the original image
    # original_image must be float32 in [0, 1] range — RGB
    # use_rgb=True because our images are RGB (not BGR)
    # colormap=cv2.COLORMAP_JET gives the classic blue→green→red heatmap
    cam_image = show_cam_on_image(
        original_image.astype(np.float32),
        grayscale_cam,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET
    )

    # Build the colormap-only version (heatmap without the original image)
    heatmap = cv2.applyColorMap(
        (grayscale_cam * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # ── 3-panel plot
    fig = plt.figure(figsize=(15, 5))
    gs = gridspec.GridSpec(1, 3, figure=fig)

    # Panel 1: Original
    ax1 = fig.add_subplot(gs[0])
    ax1.imshow(original_image)
    ax1.set_title("Original Image", fontsize=13, fontweight="bold")
    ax1.axis("off")

    # Panel 2: Heatmap only
    ax2 = fig.add_subplot(gs[1])
    ax2.imshow(heatmap)
    ax2.set_title("GradCAM Heatmap\n(Red = High Attention)", fontsize=13, fontweight="bold")
    ax2.axis("off")

    # Panel 3: Overlay
    ax3 = fig.add_subplot(gs[2])
    ax3.imshow(cam_image)
    ax3.set_title("Overlay", fontsize=13, fontweight="bold")
    ax3.axis("off")

    # Overall figure title with prediction info
    title_color = "green" if correct else "red"
    fig.suptitle(
        f"True: {label_name}  |  Predicted: {pred_name}  |  "
        f"Confidence: {confidence:.1%}  |  {status}",
        fontsize=14,
        fontweight="bold",
        color=title_color,
        y=1.02
    )

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────
# DENORMALIZATION HELPER
# ─────────────────────────────────────────────

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalization to get a displayable image.

    Our pipeline normalizes images with ImageNet mean/std.
    To display the original image alongside the heatmap, we need
    to reverse this so pixel values are back in [0, 1].

    Without this, the "original image" panel would look
    washed out and wrong — the normalized values are not
    in a valid display range.

    Args:
        tensor: Image tensor of shape [3, H, W] (C, H, W format)

    Returns:
        np.ndarray of shape [H, W, 3] (H, W, C format), values in [0, 1]
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Move to CPU and convert to numpy
    # .permute(1, 2, 0) converts [C, H, W] → [H, W, C]
    img = tensor.cpu().numpy().transpose(1, 2, 0)

    # Reverse normalization: pixel = (normalized * std) + mean
    img = (img * std) + mean

    # Clip to [0, 1] — small floating point errors can push values
    # slightly outside this range
    img = np.clip(img, 0, 1)

    return img


# ─────────────────────────────────────────────
# BATCH GENERATION
# ─────────────────────────────────────────────

def generate_gradcam_report(
    config_path: str = "configs/config.yaml",
    num_samples_per_category: int = 3
) -> None:
    """
    Generate GradCAM visualizations for a sample of test images.

    We generate visualizations for four categories of predictions:
        TP: True Positives  — correctly caught defects
        TN: True Negatives  — correctly passed good items
        FP: False Positives — good items wrongly flagged
        FN: False Negatives — defects that slipped through

    This gives a complete picture of model behavior — not just
    where it succeeds but exactly how it fails.

    Args:
        config_path:              Path to config YAML
        num_samples_per_category: How many examples of each type to save
    """
    config = load_config(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = Path(config["output"]["results_dir"]) / "gradcam"

    # ── Load datasets
    datasets = create_mvtec_datasets(
        data_root=config["data"]["root"],
        category=config["data"]["category"],
        image_size=config["data"]["image_size"],
        val_split=config["data"]["val_split"],
        seed=config["data"]["seed"]
    )

    test_dataset = datasets["test"]

    # ── Build and load model
    model = build_model(
        architecture=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
        dropout_rate=config["model"]["dropout_rate"]
    )

    checkpoint_path = os.path.join(
        config["output"]["checkpoint_dir"],
        config["output"]["best_model_name"].format(
            category=config["data"]["category"]
        )
    )
    model = load_checkpoint(model, checkpoint_path, device)

    # Get the target layer for GradCAM
    target_layer = get_target_layer(model, config["model"]["name"])

    # ── Counters for how many of each category we've saved
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}

    print(f"\nGenerating GradCAM visualizations...")
    print(f"Saving to: {results_dir}")

    model.eval()

    for idx in range(len(test_dataset)):

        # Get one sample — unsqueeze adds the batch dimension
        # Dataset returns [C, H, W], model needs [1, C, H, W]
        image_tensor, true_label = test_dataset[idx]
        input_batch = image_tensor.unsqueeze(0)

        # ── Get prediction
        with torch.no_grad():
            output = model(input_batch.to(device))
            probs = torch.softmax(output, dim=1)
            predicted_class = output.argmax(dim=1).item()
            confidence = probs[0, predicted_class].item()

        # ── Classify this sample's outcome
        if true_label == DEFECT_LABEL and predicted_class == DEFECT_LABEL:
            outcome = "TP"
        elif true_label == GOOD_LABEL and predicted_class == GOOD_LABEL:
            outcome = "TN"
        elif true_label == GOOD_LABEL and predicted_class == DEFECT_LABEL:
            outcome = "FP"
        else:  # true_label == DEFECT and predicted == GOOD
            outcome = "FN"

        # Skip if we already have enough of this category
        if counts[outcome] >= num_samples_per_category:
            continue

        # ── Generate GradCAM
        # We always explain class 1 (defective) regardless of prediction.
        # This shows: "which regions made the model think about defects?"
        # For TN cases, the heatmap will be diffuse — nothing strongly
        # activated the defect detector. That itself is informative.
        grayscale_cam = generate_gradcam(
            model=model,
            image_tensor=input_batch,
            target_layer=target_layer,
            target_class=DEFECT_LABEL,
            device=device
        )

        # ── Denormalize for display
        original_image = denormalize(image_tensor)

        # ── Save visualization
        save_path = str(
            results_dir / outcome / f"{outcome}_{counts[outcome]:02d}.png"
        )

        visualize_gradcam(
            original_image=original_image,
            grayscale_cam=grayscale_cam,
            label=true_label,
            prediction=predicted_class,
            confidence=confidence,
            save_path=save_path
        )

        counts[outcome] += 1
        print(f"  Saved {outcome} sample {counts[outcome]}/{num_samples_per_category} → {save_path}")

        # Stop early if we have enough of everything
        if all(v >= num_samples_per_category for v in counts.values()):
            break

    # ── Final summary
    print(f"\nGeneration complete.")
    print(f"  TP (caught defects):     {counts['TP']}")
    print(f"  TN (passed good items):  {counts['TN']}")
    print(f"  FP (false alarms):       {counts['FP']}")
    print(f"  FN (missed defects):     {counts['FN']}")
    print(f"\nOpen outputs/results/gradcam/ to view the images.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    generate_gradcam_report(
        config_path="configs/config.yaml",
        num_samples_per_category=3
    )