import logging
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """
    Set all random seeds for reproducible training runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(
    experiment_name: str,
    log_dir: str = "outputs/logs",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Configure a logger that writes to both stdout and a log file.
    """
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"{experiment_name}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger(experiment_name)
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info(f"Logger initialized -> {log_path}")
    return logger


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    config: dict,
    path: str,
    logger: logging.Logger | None = None,
) -> None:
    """
    Save model weights, optimizer state, and metadata to disk.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "config": config,
        "timestamp": datetime.now().isoformat(),
    }

    torch.save(checkpoint, path)

    message = f"Checkpoint saved -> {path} (epoch {epoch}, val_loss {val_loss:.4f})"
    if logger:
        logger.info(message)
    else:
        print(message)


def get_device(logger: logging.Logger | None = None) -> torch.device:
    """
    Detect and return the best available compute device.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        message = f"Using GPU: {torch.cuda.get_device_name(0)}"
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        message = "Using Apple Silicon GPU (MPS)"
    else:
        device = torch.device("cpu")
        message = "Using CPU - training will be slow"

    if logger:
        logger.info(message)
    else:
        print(message)

    return device


def get_optimizer(
    model: torch.nn.Module,
    config: dict,
) -> torch.optim.Optimizer:
    """
    Build an optimizer from the current config schema.
    """
    optimizer_config = config["training"]["optimizer"]
    name = optimizer_config["name"].lower()
    lr = optimizer_config["lr"]
    weight_decay = optimizer_config["weight_decay"]

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.9,
        )

    raise ValueError(
        f"Unknown optimizer: '{name}'. Choose from: adam, adamw, sgd"
    )


def get_scheduler(
    optimizer: torch.optim.Optimizer,
    config: dict,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Build a scheduler from the current config schema.
    """
    scheduler_config = config["training"]["scheduler"]
    name = scheduler_config["name"].lower()

    if name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            patience=scheduler_config["patience"],
            factor=scheduler_config["factor"],
            min_lr=scheduler_config["min_lr"],
        )
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["training"]["epochs"],
            eta_min=scheduler_config["min_lr"],
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_config.get("step_size", 10),
            gamma=scheduler_config["factor"],
        )

    raise ValueError(
        f"Unknown scheduler: '{name}'. Choose from: reduce_on_plateau, cosine, step"
    )


if __name__ == "__main__":
    set_seed(42)
    print("Seed set successfully")

    logger = setup_logger("test-experiment", log_dir="outputs/logs")
    logger.info("Logger is working")
    logger.warning("This is a warning")

    get_device(logger)

    logger.info("utils.py self-test complete")
    print("\nCheck outputs/logs/ for the log file")
