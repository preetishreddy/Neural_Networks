import timm
import torch
import torch.nn as nn


def build_model(
    architecture: str = "efficientnet_b3",
    num_classes: int = 2,
    pretrained: bool = True,
    dropout_rate: float = 0.3
) -> nn.Module:
    """
    Build a classification model using timm.

    We load a pretrained backbone and replace its classification head
    with a new head sized for our number of classes.

    Args:
        architecture:  timm model name (e.g. "efficientnet_b3")
        num_classes:   Number of output classes (2 for binary)
        pretrained:    Whether to load ImageNet pretrained weights
        dropout_rate:  Dropout probability before the final layer

    Returns:
        A PyTorch nn.Module ready for training
    """

    # ── Load the pretrained model from timm
    #
    # timm.create_model does several things at once:
    #   1. Downloads pretrained weights (cached after first download)
    #   2. Builds the full architecture
    #   3. If num_classes is specified, replaces the original head
    #      with a new Linear layer of the right output size
    #
    # num_classes=0 would give us the backbone with no head at all
    # (useful if you want to build a completely custom head).
    # num_classes=2 gives us a ready-to-use head with 2 outputs.
    #
    # drop_rate: timm's parameter for dropout in the classifier head.
    # Not all architectures use it, but EfficientNet does.

    model = timm.create_model(
        architecture,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout_rate
    )

    return model


def get_model_info(model: nn.Module) -> None:
    """
    Print a summary of the model's parameters.

    In production you'd use torchinfo (pip install torchinfo) for a
    detailed layer-by-layer breakdown. Here we just count parameters
    to confirm the model loaded correctly.

    Total parameters:    every weight in the network
    Trainable parameters: weights that will be updated during training
                          (non-trainable = frozen layers)
    """

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # numel() = number of elements in a tensor
    # p.requires_grad = True means this parameter will receive gradients
    # and be updated by the optimizer

    print(f"Model architecture:    {model.__class__.__name__}")
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print(f"Frozen parameters:     {total_params - trainable_params:,}")


def get_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """
    Return the convolutional layer that GradCAM will attach to.

    GradCAM needs to hook into the LAST convolutional layer of the
    backbone — the layer that produces the richest spatial feature map
    before the global pooling collapses spatial information.

    Why the last conv layer?
    Early layers detect simple features (edges, colors).
    Later layers detect complex, class-relevant features (defect patterns).
    The last conv layer has the most task-relevant spatial information,
    making its gradients most useful for localization.

    Different architectures name their layers differently.
    This function maps architecture names to the right layer.
    We'll expand this dict as we support more architectures.

    Args:
        model:        The loaded timm model
        architecture: Architecture name string from config

    Returns:
        The nn.Module layer that GradCAM should target
    """

    # Architecture → target layer mapping
    # These are the standard GradCAM target layers for each architecture.
    # Finding them requires knowing the model's internal structure.
    # You can inspect with: print(model) to see all named layers.

    target_layer_getters = {
        # EfficientNet's backbone is called "blocks"
        # blocks[-1] is the last block = richest features
        # blocks[-1][-1] is the last sub-layer within that block
        "efficientnet_b3": lambda m: m.blocks[-1][-1],

        # ResNet's last conv layer is layer4[-1]
        "resnet50": lambda m: m.layer4[-1],

        # ConvNeXt's last stage
        "convnext_small": lambda m: m.stages[-1].blocks[-1],
    }

    architecture_key = architecture.lower()

    if architecture_key not in target_layer_getters:
        raise ValueError(
            f"Architecture '{architecture}' not in target_layers map. "
            f"Add it to get_target_layer() in model.py. "
            f"Run print(model) to inspect layer names."
        )

    return target_layer_getters[architecture_key](model)


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device
) -> nn.Module:
    """
    Load saved weights into a model.

    Used during evaluation and inference — after training is done,
    we reload the best checkpoint and run it on the test set.

    Args:
        model:           An already-built model (same architecture as saved)
        checkpoint_path: Path to the .pth file
        device:          Where to load the model (cpu or cuda)

    Returns:
        Model with loaded weights, moved to device, in eval mode
    """

    # torch.load reads the saved state dict from disk
    # map_location ensures weights load onto the right device even if
    # the model was saved on GPU but you're loading on CPU (common scenario)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # state_dict is a Python dict mapping layer names to weight tensors
    # It's the standard way to save/load PyTorch model weights
    # We save {"model_state_dict": ..., "epoch": ..., "val_loss": ...}
    # so we extract just the weights here
    model.load_state_dict(checkpoint["model_state_dict"])

    # Move model to the target device (GPU or CPU)
    model = model.to(device)

    # eval() switches off dropout and batch normalization's training behavior
    # Always call this before inference or evaluation
    # Its counterpart is model.train() which you call before each training epoch
    model.eval()

    print(f"Loaded checkpoint from: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint val_loss: {checkpoint.get('val_loss', 'unknown'):.4f}")

    return model