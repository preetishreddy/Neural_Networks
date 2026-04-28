import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

# tqdm = "progress bar" library
# Wrapping a loop with tqdm() gives you a live progress bar in the terminal
# Industry standard for monitoring long-running loops

sys.path.append(str(Path(__file__).parent.parent))
# This adds the project root to Python's path so we can import from src/
# __file__ is the path to this file (train.py)
# .parent.parent goes up two levels: src/ → project root

from src.dataset import create_mvtec_datasets
from src.model import build_model, get_model_info
from src.utils import (
    get_device,
    get_optimizer,
    get_scheduler,
    save_checkpoint,
    set_seed,
    setup_logger,
)


# ─────────────────────────────────────────────
# CONFIG LOADER
# ─────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


# ─────────────────────────────────────────────
# ONE EPOCH OF TRAINING
# ─────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int
) -> dict:
    """
    Run one full pass through the training data.

    Returns a dict of metrics for this epoch:
        loss:     average loss across all batches
        accuracy: fraction of correct predictions
    """

    # Switch model to training mode
    # This enables dropout (randomly zeros activations for regularization)
    # and batchnorm training behavior (uses batch statistics, not running stats)
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # tqdm wraps the DataLoader to show a progress bar
    # desc= sets the label on the left of the bar
    loop = tqdm(loader, desc=f"Epoch {epoch} [Train]", leave=True)

    for images, labels in loop:

        # ── Move data to the same device as the model
        images = images.to(device)
        labels = labels.to(device)

        # ── Zero the gradients from the previous step
        # PyTorch ACCUMULATES gradients by default (adds to existing).
        # If you don't zero them, gradients from step N are still present
        # at step N+1, corrupting your updates.
        # This is a deliberate PyTorch design decision — it allows gradient
        # accumulation across multiple batches when you want it.
        # But normally: zero → forward → backward → step, every iteration.
        optimizer.zero_grad()

        # ── Forward pass: run images through the model
        outputs = model(images)
        # outputs shape: [batch_size, num_classes] = [16, 2]

        # ── Compute loss
        # CrossEntropyLoss expects:
        #   outputs: [batch_size, num_classes] (raw logits, no softmax)
        #   labels:  [batch_size] (integer class indices)
        loss = criterion(outputs, labels)

        # ── Backward pass: compute gradients
        # This propagates the loss backward through every layer,
        # computing d(loss)/d(weight) for every weight in the network
        loss.backward()

        # ── Gradient clipping (optional but good practice)
        # Clips gradient norm to prevent exploding gradients.
        # If gradients become very large, updates become unstable.
        # max_norm=1.0 is a safe default. Rarely needed for fine-tuning
        # but costs nothing to include.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # ── Optimizer step: update weights using computed gradients
        optimizer.step()

        # ── Track metrics
        running_loss += loss.item()
        # loss.item() extracts the scalar value from the tensor
        # .item() is important — it detaches from the computation graph
        # and frees GPU memory. Never accumulate tensors directly.

        # Get predicted class: index of the highest logit
        _, predicted = outputs.max(dim=1)
        # outputs.max(dim=1) returns (values, indices) along class dimension
        # We only need the indices (which class had the highest score)

        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        # .eq() compares element-wise, .sum() counts correct predictions

        # ── Update progress bar with current loss
        loop.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = running_loss / len(loader)
    accuracy = correct / total

    return {"loss": avg_loss, "accuracy": accuracy}


# ─────────────────────────────────────────────
# ONE EPOCH OF VALIDATION
# ─────────────────────────────────────────────

def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> dict:
    """
    Evaluate the model on the validation set.

    Key differences from training:
    - model.eval() instead of model.train()
    - torch.no_grad() wraps the loop (no gradient computation needed)
    - No optimizer.zero_grad(), loss.backward(), or optimizer.step()
    """

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    loop = tqdm(loader, desc=f"Epoch {epoch} [Val]  ", leave=True)

    # torch.no_grad() tells PyTorch not to build the computation graph.
    # During validation we don't need gradients — we're not updating weights.
    # This saves significant memory and speeds up validation by ~50%.
    with torch.no_grad():
        for images, labels in loop:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(dim=1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            loop.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = running_loss / len(loader)
    accuracy = correct / total

    return {"loss": avg_loss, "accuracy": accuracy}


# ─────────────────────────────────────────────
# MAIN TRAINING FUNCTION
# ─────────────────────────────────────────────

def train(config_path: str = "configs/config.yaml") -> None:

    config = load_config(config_path)

    experiment_name = f"{config['model']['name']}_{config['data']['category']}"
    logger = setup_logger(
        experiment_name=experiment_name,
        log_dir=os.path.join(config["output"]["base_dir"], "logs"),
    )

    # ── Reproducibility
    set_seed(config["data"]["seed"])
    logger.info(f"Seed set to {config['data']['seed']}")

    # ── Device
    device = get_device(logger)

    # ── Datasets and DataLoaders
    datasets = create_mvtec_datasets(
        data_root=config["data"]["root"],
        category=config["data"]["category"],
        image_size=config["data"]["image_size"],
        val_split=config["data"]["val_split"],
        seed=config["data"]["seed"]
    )

    train_loader = DataLoader(
        datasets["train"],
        batch_size=config["training"]["batch_size"],
        shuffle=True,            # Shuffle training data every epoch
        num_workers=config["data"]["num_workers"],
        pin_memory=True if device.type == "cuda" else False
        # pin_memory=True speeds up CPU→GPU data transfer by using
        # page-locked memory. Only beneficial with CUDA, ignored on CPU.
    )

    val_loader = DataLoader(
        datasets["val"],
        batch_size=config["training"]["batch_size"],
        shuffle=False,           # Never shuffle validation data
        num_workers=config["data"]["num_workers"],
        pin_memory=True if device.type == "cuda" else False
    )

    # ── Model
    model = build_model(
        architecture=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=config["model"]["pretrained"],
        dropout_rate=config["model"]["dropout_rate"]
    )
    model = model.to(device)
    get_model_info(model)

    logger.info(
        f"Starting training for {config['training']['epochs']} epochs | "
        f"Category: {config['data']['category']} | Device: {device}"
    )

    # ── Loss function
    criterion = nn.CrossEntropyLoss()
    # CrossEntropyLoss works directly on logits (raw model output).
    # Do NOT apply softmax before passing to it — it applies softmax
    # internally. Applying softmax twice is a common bug.

    optimizer = get_optimizer(model, config)
    scheduler = get_scheduler(optimizer, config)

    # ── Wandb (optional)
    use_wandb = config["logging"]["use_wandb"]
    if use_wandb:
        import wandb
        wandb.init(
            project=config["logging"]["wandb_project"],
            name=f"{config['model']['name']}_{config['data']['category']}",
            config=config
        )

    # ── Training state
    best_val_loss = float("inf")  # Start with worst possible loss
    patience_counter = 0          # Counts epochs without improvement
    checkpoint_dir = config["output"]["checkpoint_dir"]

    # ── Main training loop
    for epoch in range(1, config["training"]["epochs"] + 1):

        # Train for one epoch
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Validate
        val_metrics = validate_one_epoch(
            model, val_loader, criterion, device, epoch
        )

        # Step the scheduler with current validation loss
        # ReduceLROnPlateau needs the metric to decide whether to reduce
        scheduler.step()

        # Get current learning rate (may have been reduced by scheduler)
        current_lr = optimizer.param_groups[0]["lr"]

        # ── Print epoch summary
        logger.info(
            f"Epoch {epoch:03d} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy']:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        # ── Log to wandb
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "learning_rate": current_lr
            })

        # ── Save best checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0

            checkpoint_path = os.path.join(
                checkpoint_dir,
                config["output"]["best_model_name"].format(
                    category=config["data"]["category"]
                )
            )
            save_checkpoint(
                model, optimizer, epoch,
                val_metrics["loss"], config,
                checkpoint_path,
                logger=logger
            )
            logger.info(f"New best val loss: {best_val_loss:.4f}")

        else:
            patience_counter += 1
            logger.info(
                f"  No improvement. "
                f"Patience: {patience_counter}/"
                f"{config['training']['early_stopping_patience']}"
            )

        # ── Early stopping
        if patience_counter >= config["training"]["early_stopping_patience"]:
            logger.info(f"Early stopping triggered at epoch {epoch}")
            logger.info(f"Best val loss: {best_val_loss:.4f}")
            break

    if use_wandb:
        wandb.finish()

    logger.info("Training complete.")
    logger.info(f"Best checkpoint saved to: {checkpoint_dir}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # This block only runs when you execute train.py directly.
    # It does NOT run when train.py is imported by another file.
    # This is standard Python — always guard your entry point this way.
    train(config_path="configs/config.yaml")