import sys
import cv2
import torch
import numpy as np
import gradio as gr
from pathlib import Path
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

sys.path.append(str(Path(__file__).parent))

from src.model import build_model, get_target_layer
from src.dataset import get_val_transforms
from src.utils import get_device


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
# We hardcode the demo config here rather than reading from config.yaml.
# The app is a standalone artifact — it shouldn't depend on a config
# file being present in the right place.
# When deploying to HuggingFace Spaces, only app.py and the model
# weights travel with the project.

CONFIG = {
    "architecture": "efficientnet_b3",
    "num_classes": 2,
    "dropout_rate": 0.3,
    "image_size": 300,
    "checkpoint_path": "outputs/checkpoints/best_bottle.pth",
    "category": "bottle"
}

CLASS_NAMES = {0: "Good", 1: "Defective"}
CLASS_COLORS = {0: "green", 1: "red"}


# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
# We load the model ONCE when the app starts, not on every request.
# Loading a model takes ~1-2 seconds. If we reloaded on every
# inference call, users would wait 2 seconds before getting results.
# This pattern — load once, reuse forever — is standard in
# production ML serving.

device = get_device()

model = build_model(
    architecture=CONFIG["architecture"],
    num_classes=CONFIG["num_classes"],
    pretrained=False,
    dropout_rate=CONFIG["dropout_rate"]
)

checkpoint = torch.load(
    CONFIG["checkpoint_path"],
    map_location=device
)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# Get the GradCAM target layer once at startup
target_layer = get_target_layer(model, CONFIG["architecture"])

# Get the transform pipeline once at startup
transform = get_val_transforms(CONFIG["image_size"])

print(f"Model loaded successfully on {device}")
print(f"Category: {CONFIG['category']}")


# ─────────────────────────────────────────────
# DENORMALIZATION
# ─────────────────────────────────────────────

def denormalize(tensor: torch.Tensor) -> np.ndarray:
    """
    Reverse ImageNet normalization for display.
    Returns np.ndarray shape [H, W, 3], values in [0, 1], RGB.
    """
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img * std) + mean
    return np.clip(img, 0, 1)


# ─────────────────────────────────────────────
# CORE INFERENCE FUNCTION
# ─────────────────────────────────────────────

def predict(image: Image.Image) -> tuple:
    """
    Run defect detection on one image and return results.

    This is the function Gradio calls every time a user uploads
    an image. Gradio passes PIL Images in, and we return whatever
    types match our output components.

    Args:
        image: PIL.Image uploaded by the user

    Returns:
        label_text:   str — "Good" or "Defective"
        confidence:   dict — for Gradio's Label component
        overlay:      np.ndarray — GradCAM overlay image (RGB, uint8)
    """

    if image is None:
        return "No image provided", {}, None

    # ── Convert PIL → numpy (RGB)
    # Gradio gives us a PIL Image. Our pipeline expects numpy arrays.
    # PIL images are already RGB, so no BGR conversion needed here.
    img_array = np.array(image.convert("RGB"))

    # ── Apply transforms
    augmented = transform(image=img_array)
    image_tensor = augmented["image"]
    # image_tensor shape: [3, 300, 300] — normalized, channels first

    # ── Add batch dimension for model
    input_batch = image_tensor.unsqueeze(0).to(device)
    # input_batch shape: [1, 3, 300, 300]

    # ── Forward pass
    with torch.no_grad():
        output = model(input_batch)
        probs = torch.softmax(output, dim=1)

    predicted_class = output.argmax(dim=1).item()
    confidence_scores = probs[0].cpu().numpy()

    # ── GradCAM
    # We always explain class 1 (defective).
    # Even for "good" predictions, this shows where the model
    # checked for defects and found nothing concerning.
    targets = [ClassifierOutputTarget(1)]

    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(
            input_tensor=input_batch,
            targets=targets
        )[0]
        # grayscale_cam shape: [300, 300], values in [0, 1]

    # ── Denormalize for display
    original_display = denormalize(image_tensor)
    # original_display shape: [300, 300, 3], values in [0, 1]

    # ── Overlay heatmap on image
    overlay = show_cam_on_image(
        original_display.astype(np.float32),
        grayscale_cam,
        use_rgb=True,
        colormap=cv2.COLORMAP_JET
    )
    # overlay shape: [300, 300, 3], values in [0, 255], uint8

    # ── Format outputs for Gradio

    # Label text with emoji for visual clarity
    label_emoji = "✅" if predicted_class == 0 else "❌"
    label_text = f"{label_emoji} {CLASS_NAMES[predicted_class]}"

    # Gradio's Label component accepts a dict of {class: probability}
    # It renders this as a bar chart of confidences
    confidence_dict = {
        CLASS_NAMES[i]: float(confidence_scores[i])
        for i in range(CONFIG["num_classes"])
    }

    return label_text, confidence_dict, overlay


# ─────────────────────────────────────────────
# GRADIO INTERFACE
# ─────────────────────────────────────────────

def build_interface() -> gr.Blocks:
    """
    Build the Gradio UI using Blocks layout.

    We use gr.Blocks instead of gr.Interface because Blocks gives
    full control over layout — we can arrange components in rows
    and columns rather than a fixed top-input/bottom-output layout.

    gr.Interface is faster to write but less flexible.
    gr.Blocks is what production Spaces use.
    """

    with gr.Blocks(title="Defect Detector — Track A") as demo:

        # ── Header
        gr.Markdown(
            """
            # 🔍 Industrial Defect Detector
            **Track A: CNN Classifier + GradCAM Explainability**

            Upload an image of a bottle to classify it as **Good** or **Defective**.
            The GradCAM heatmap shows *where* the model is looking when making its decision.

            > Model: EfficientNet-B3 fine-tuned on MVTec AD (Bottle category)
            > AUC-ROC: 0.9833 | F1: 0.9091
            """
        )

        gr.Markdown("---")

        # ── Main layout: two columns
        with gr.Row():

            # Left column: input
            with gr.Column(scale=1):
                gr.Markdown("### Upload Image")
                input_image = gr.Image(
                    type="pil",         # Gradio passes us a PIL Image
                    label="Input Image",
                    height=300
                )
                submit_btn = gr.Button(
                    "🔍 Analyze",
                    variant="primary",  # Blue button
                    size="lg"
                )

                # Example images — shown below the upload box
                # Users can click these to instantly try the model
                gr.Markdown("### Example Images")
                gr.Markdown(
                    "Upload any bottle image. "
                    "The model was trained on MVTec AD bottle images "
                    "(top-down view of bottle caps)."
                )

            # Right column: outputs
            with gr.Column(scale=1):
                gr.Markdown("### Results")

                label_output = gr.Textbox(
                    label="Prediction",
                    interactive=False,  # Read-only
                    text_align="center",
                    container=True
                )

                confidence_output = gr.Label(
                    label="Confidence Scores",
                    num_top_classes=2   # Show both classes
                )

                gradcam_output = gr.Image(
                    label="GradCAM Heatmap Overlay",
                    type="numpy",
                    height=300
                )

        gr.Markdown("---")

        # ── How it works section
        with gr.Accordion("ℹ️ How does this work?", open=False):
            gr.Markdown(
                """
                ## Model Architecture
                This demo uses **EfficientNet-B3**, a convolutional neural network
                pretrained on ImageNet and fine-tuned on the MVTec Anomaly Detection dataset.

                ## GradCAM Explainability
                The heatmap is generated using **Gradient-weighted Class Activation Mapping (GradCAM)**.
                It highlights which regions of the image most influenced the model's decision:
                - 🔴 **Red/Hot regions** — high attention, strong influence on prediction
                - 🔵 **Blue/Cool regions** — low attention, minimal influence

                ## Training Details
                - Dataset: MVTec AD (Bottle category)
                - Train/Val split: 80/20 from good images + defective images
                - Epochs: 23 (early stopping)
                - Final metrics: AUC-ROC 0.9833, F1 0.9091, Accuracy 93.75%
                """
            )

        # ── Connect button to function
        # inputs and outputs must match the function signature exactly
        submit_btn.click(
            fn=predict,
            inputs=[input_image],
            outputs=[label_output, confidence_output, gradcam_output]
        )

        # Also trigger on image upload (optional — nice UX touch)
        # Uncomment if you want auto-inference on upload:
        # input_image.change(
        #     fn=predict,
        #     inputs=[input_image],
        #     outputs=[label_output, confidence_output, gradcam_output]
        # )

    return demo


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    demo = build_interface()

    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray"
        ),
        share=False,        # True creates a public URL via Gradio's tunnel
                            # Useful for quick sharing without HuggingFace
                            # We set False for local dev, True for demos
        server_port=7860,   # Default Gradio port
        show_error=True     # Show Python errors in the UI during development
    )