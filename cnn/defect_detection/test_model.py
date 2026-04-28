import sys
sys.path.append(".")

import torch
from src.model import build_model, get_model_info, get_target_layer

# Build the model
model = build_model(
    architecture="efficientnet_b3",
    num_classes=2,
    pretrained=True,
    dropout_rate=0.3
)

# Print parameter counts
get_model_info(model)

# Confirm the target layer for GradCAM exists
target_layer = get_target_layer(model, "efficientnet_b3")
print(f"\nGradCAM target layer: {target_layer.__class__.__name__}")

# Run a fake batch through the model to confirm shapes are correct
# This is called a "forward pass sanity check"
# We create random noise shaped like a real batch: 4 images, 3 channels, 300x300
dummy_input = torch.randn(4, 3, 300, 300)
with torch.no_grad():
    # torch.no_grad() tells PyTorch not to track gradients
    # We don't need them here — this is just a shape check
    output = model(dummy_input)

print(f"\nInput shape:  {dummy_input.shape}")
print(f"Output shape: {output.shape}")
# Expected: torch.Size([4, 2])
# 4 images, 2 class scores each (good, defective)

print(f"Output values (raw logits):\n{output}")
# These are raw scores (logits), not probabilities yet
# To get probabilities: torch.softmax(output, dim=1)
probs = torch.softmax(output, dim=1)
print(f"\nOutput as probabilities:\n{probs}")
# Each row sums to 1.0
# Column 0 = P(good), Column 1 = P(defective)