
import os
import random
import csv
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter


# ==========================================
# CONFIGURATION
# ==========================================

CONFIG = {
    "epochs": 50,
    "batch_size": 64,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,

    "checkpoint_dir": "./checkpoints",
    "log_dir": "./logs",

    "early_stopping_patience": 10,
    "seed": 42,
}


# ==========================================
# REPRODUCIBILITY
# ==========================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(CONFIG["seed"])


# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# ==========================================
# CHECKPOINT UTILITIES
# ==========================================

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_loss,
    history,
    scaler=None,
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler else None
        ),
        "best_val_loss": best_val_loss,
        "history": history,
    }

    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if scheduler is not None and checkpoint["scheduler_state_dict"]:
        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    return checkpoint


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Clear gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        outputs = model(inputs)

        loss = criterion(outputs, targets)

        # Backpropagation
        loss.backward()

        # Update parameters
        optimizer.step()

        # Metrics
        batch_size = targets.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == targets).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# ==========================================
# VALIDATION FUNCTION
# ==========================================

@torch.no_grad()
def validate_one_epoch(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        batch_size = targets.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == targets).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


# ==========================================
# TEST FUNCTION
# ==========================================

@torch.no_grad()
def test_model(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_targets = []

    for inputs, targets in loader:

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)

        loss = criterion(outputs, targets)

        batch_size = targets.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct += (predictions == targets).sum().item()
        total += batch_size

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_targets.extend(
            targets.cpu().numpy()
        )

    test_loss = running_loss / total
    test_acc = correct / total

    return test_loss, test_acc, all_predictions, all_targets


# ==========================================
# PLOTTING
# ==========================================

def plot_history(history, save_path):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss
    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Train Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid()

    # Accuracy
    axes[1].plot(
        epochs,
        history["train_acc"],
        label="Train Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_acc"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==========================================
# MAIN TRAINING LOOP
# ==========================================

def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    scheduler=None,
):

    model = model.to(device)

    writer = SummaryWriter(CONFIG["log_dir"])

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "learning_rate": [],
    }

    best_val_loss = float("inf")
    patience_counter = 0

    start_epoch = 0

    # Resume if a latest checkpoint exists
    latest_path = os.path.join(
        CONFIG["checkpoint_dir"],
        "latest.pth"
    )

    if os.path.exists(latest_path):

        checkpoint = load_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler
        )

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]

        print(f"Resuming from epoch {start_epoch}")

    # Training loop
    for epoch in range(start_epoch, CONFIG["epochs"]):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc = validate_one_epoch(
            model,
            val_loader,
            criterion
        )

        # Scheduler
        if scheduler is not None:
            if isinstance(
                scheduler,
                optim.lr_scheduler.ReduceLROnPlateau
            ):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["learning_rate"].append(current_lr)

        # TensorBoard
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Validation", val_loss, epoch)

        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Validation", val_acc, epoch)

        writer.add_scalar("Learning_Rate", current_lr, epoch)

        # Print progress
        print(
            f"Epoch [{epoch+1}/{CONFIG['epochs']}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Acc: {val_acc:.4f} "
            f"LR: {current_lr:.6f}"
        )

        # Checkpoint: latest
        save_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_loss,
            history
        )

        # Checkpoint: best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            patience_counter = 0

            save_checkpoint(
                os.path.join(
                    CONFIG["checkpoint_dir"],
                    "best_model.pth"
                ),
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                history
            )

            print("  -> Best model saved!")

        else:
            patience_counter += 1

        # Update plots
        plot_history(
            history,
            "./training_history.png"
        )

        # Early stopping
        if patience_counter >= CONFIG["early_stopping_patience"]:

            print("Early stopping triggered!")
            break

    writer.close()

    return model, history


# ==========================================
# USAGE
# ==========================================

# Define your model, datasets and loaders first.

# model = MyModel()
#
# train_loader = DataLoader(
#     train_dataset,
#     batch_size=CONFIG["batch_size"],
#     shuffle=True,
#     num_workers=4,
#     pin_memory=(device.type == "cuda")
# )
#
# val_loader = DataLoader(
#     val_dataset,
#     batch_size=CONFIG["batch_size"],
#     shuffle=False,
#     num_workers=4,
#     pin_memory=(device.type == "cuda")
# )
#
# test_loader = DataLoader(
#     test_dataset,
#     batch_size=CONFIG["batch_size"],
#     shuffle=False,
#     num_workers=4,
#     pin_memory=(device.type == "cuda")
# )
#
# criterion = nn.CrossEntropyLoss()
#
# optimizer = optim.AdamW(
#     model.parameters(),
#     lr=CONFIG["learning_rate"],
#     weight_decay=CONFIG["weight_decay"]
# )
#
# scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#     optimizer,
#     mode="min",
#     factor=0.5,
#     patience=3
# )
#
# model, history = train_model(
#     model,
#     train_loader,
#     val_loader,
#     criterion,
#     optimizer,
#     scheduler
# )


# ==========================================
# FINAL TESTING
# ==========================================

# Load best model, not latest model
#
# checkpoint = load_checkpoint(
#     "./checkpoints/best_model.pth",
#     model
# )
#
# test_loss, test_acc, preds, targets = test_model(
#     model,
#     test_loader,
#     criterion
# )
#
# print(f"Test Loss: {test_loss:.4f}")
# print(f"Test Accuracy: {test_acc:.4f}")

