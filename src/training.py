# training.py

import os
import time
import torch.nn.functional as F
import torch
from torch import nn
from torch.optim import Adam
import wandb
from sklearn.metrics import f1_score
import numpy as np
from typing import Tuple, Optional
from torch.utils.data import DataLoader

os.environ["WANDB_DIR"] = "/tmp/wandb_runs"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

import torch
import torch.nn as nn
import time
import os
from typing import Tuple
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import numpy as np
import wandb

IMG_SIZE   = 64
BATCH_SIZE = 32

def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_config(model: torch.nn.Module, name: str, train_loader: DataLoader,
                     val_loader: DataLoader, num_epochs: int, lr: float,
                     device=None) -> Tuple[float, float, float, float]:
    """Train a model for one configuration and log metrics to W&B.

    This function trains a model using the provided data loaders, logs training
    metrics to Weights & Biases, and saves the best model checkpoint based on
    validation loss.

    Args:
        model (torch.nn.Module): PyTorch model to train
        name (str): Name identifier for this training run
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        num_epochs (int): Number of training epochs
        lr (float): Learning rate for the optimizer
        device (torch.device, optional): Device to run training on. Defaults to cuda if available.

    Returns:
        Tuple[float, float, float, float]: A tuple containing:
            - Final validation loss
            - F1 score on validation set
            - Average time per epoch in seconds
            - Peak GPU memory usage in MB
    """
    # Auto-detect device if not provided
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Move model to device if not already there
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    epoch_times = []
    # Reset GPU memory tracking to get accurate peak usage for this training run
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_steps = 0
    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        t0 = time.time()
        train_loss = 0.0
        n_train = 0

        # Training loop with per-batch logging
        for batch_idx, (rgb, lidar, y) in enumerate(train_loader):
            rgb, lidar, y = rgb.to(device), lidar.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(rgb, lidar)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            # Accumulate loss weighted by batch size for accurate averaging
            train_loss += loss.item() * y.size(0)
            n_train += y.size(0)
            total_steps += 1

            # Log training metrics at batch level for detailed monitoring
            current_lr = optimizer.param_groups[0]["lr"]
            wandb.log(
                {
                    f"{name}/train_loss_batch": loss.item(),
                    f"{name}/lr_batch": current_lr,
                    f"{name}/step": total_steps,
                }
            )

        # Calculate average training loss across all samples (not batches)
        train_loss /= n_train

        # Validation phase - evaluate model performance without gradient updates
        model.eval()
        val_loss = 0.0
        n_val = 0
        correct = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():  # Disable gradient computation for efficiency
            for rgb, lidar, y in val_loader:
                rgb, lidar, y = rgb.to(device), lidar.to(device), y.to(device)
                preds = model(rgb, lidar)
                loss = criterion(preds, y)

                # Accumulate validation metrics
                val_loss += loss.item() * y.size(0)
                correct += (preds.argmax(dim=1) == y).sum().item()
                n_val += y.size(0)

                # Collect predictions and labels for F1 score
                all_preds.extend(preds.argmax(dim=1).cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        # Calculate average validation metrics
        val_loss /= n_val
        val_acc = correct / n_val
        val_f1 = f1_score(all_labels, all_preds, average='weighted')

        # Model checkpointing - save best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_dir = "/gdrive/MyDrive/CILP_Assessment/checkpoints"
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"{name}_best.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                },
                checkpoint_path,
            )
            print(
                f"Saved best model checkpoint to {checkpoint_path} "
                f"(val_loss: {val_loss:.4f}, val_f1: {val_f1:.4f})"
            )

        t1 = time.time()
        epoch_time = t1 - t0
        epoch_times.append(epoch_time)

        # Track GPU memory usage for resource monitoring
        gpu_mem_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            if device.type == "cuda"
            else 0.0
        )

        # Comprehensive per-epoch logging to W&B
        current_lr = optimizer.param_groups[0]["lr"]
        wandb.log(
            {
                f"{name}/epoch": epoch,
                f"{name}/train_loss": train_loss,
                f"{name}/val_loss": val_loss,
                f"{name}/val_acc": val_acc,
                f"{name}/val_f1": val_f1,
                f"{name}/epoch_time_sec": epoch_time,
                f"{name}/gpu_mem_mb": gpu_mem_mb,
                f"{name}/lr_epoch": current_lr,
            }
        )

    # Calculate final training statistics
    avg_time = sum(epoch_times) / len(epoch_times)
    final_gpu_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    return val_loss, val_f1, avg_time, final_gpu_mem_mb


def train_one_config_2(
    model: torch.nn.Module, 
    name: str, 
    train_loader: DataLoader, 
    val_loader: DataLoader,
    num_epochs: int = 10, 
    lr: float = 1e-3,
    use_wandb: bool = True, 
    project_name: str = "clip-extended-assessment",
    fusion_strategy: str = "unknown"
) -> Tuple[float, float, float, float]:
    """Enhanced training function with comprehensive W&B logging and monitoring.

    This is an enhanced version of the training function that provides more
    comprehensive logging, better monitoring of training metrics, and improved
    model checkpointing capabilities.

    Args:
        model (torch.nn.Module): PyTorch model to train
        name (str): Name identifier for this training run
        train_loader (DataLoader): Training data loader
        val_loader (DataLoader): Validation data loader
        num_epochs (int): Number of training epochs. Defaults to 10.
        lr (float): Learning rate for the optimizer. Defaults to 1e-3.
        use_wandb (bool): Whether to use Weights & Biases logging. Defaults to True.
        project_name (str): W&B project name. Defaults to "clip-extended-assessment".
        fusion_strategy (str): Name of the fusion strategy being used. Defaults to "unknown".

    Returns:
        Tuple[float, float, float]: A tuple containing:
            - Final validation loss
            - Average time per epoch in seconds
            - Peak GPU memory usage in MB
    """
    # Initialize W&B
    global gpu_mb
    if use_wandb:
        run = wandb.init(
            project=project_name,
            name=name,
            config={
                "model_name": name,
                "num_epochs": num_epochs,
                "learning_rate": lr,
                "batch_size": BATCH_SIZE,
                "img_size": IMG_SIZE,
                "num_params": count_params(model),
                "fusion_strategy": fusion_strategy,
            },
            reinit=True
        )
        # Log model architecture
        wandb.watch(model, log="all", log_freq=10)

    optimizer = Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    epoch_times = []
    peak_gpu_mb = 0

    for epoch in range(num_epochs):
        start_time = time.time()

        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (rgb, lidar, labels) in enumerate(train_loader):
            optimizer.zero_grad()
            outputs = model(rgb, lidar)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            # Log batch metrics to W&B
            if use_wandb and batch_idx % 5 == 0:
                wandb.log({
                    "batch_loss": loss.item(),
                    "epoch": epoch,
                })

        train_loss /= len(train_loader)
        train_acc = 100. * train_correct / train_total

        # Validation phase
        model.eval()
        val_loss = 0.0
        gpu_mb = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for rgb, lidar, labels in val_loader:
                outputs = model(rgb, lidar)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total

        epoch_time = time.time() - start_time
        epoch_times.append(epoch_time)

        # Track GPU memory
        if torch.cuda.is_available():
            gpu_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
            peak_gpu_mb = max(peak_gpu_mb, gpu_mb)

        # Log epoch metrics to W&B
        if use_wandb:
            wandb.log({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
                "epoch_time": epoch_time,
                "gpu_memory_mb": peak_gpu_mb,
                "batch_size": BATCH_SIZE,
                "fusion_strategy": fusion_strategy,
            })

        print(f"Epoch {epoch+1}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% - "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% - "
              f"Time: {epoch_time:.2f}s")

    avg_time = sum(epoch_times) / len(epoch_times)

    # Log summary metrics
    if use_wandb:
        wandb.run.summary["final_val_loss"] = val_loss
        wandb.run.summary["final_val_accuracy"] = val_acc
        wandb.run.summary["avg_epoch_time"] = avg_time
        wandb.run.summary["peak_gpu_memory_mb"] = peak_gpu_mb
        wandb.finish()

    print(f"\nTraining completed for {name}")
    print(f"Final Val Loss: {val_loss:.4f}")
    print(f"Avg Epoch Time: {avg_time:.2f}s")
    print(f"Peak GPU Memory: {peak_gpu_mb:.2f} MB\n")

    return val_loss, avg_time, gpu_mb, val_acc


def contrastive_loss(z_rgb: torch.Tensor, z_lidar: torch.Tensor, 
                    temperature: float = 0.07) -> torch.Tensor:
    """Compute InfoNCE contrastive loss between RGB and LiDAR embeddings.
    
    This function implements the InfoNCE (Information Noise Contrastive Estimation)
    loss for contrastive learning between RGB and LiDAR modalities. The loss
    encourages corresponding RGB-LiDAR pairs to have similar embeddings while
    pushing non-corresponding pairs apart.
    
    Args:
        z_rgb (torch.Tensor): RGB embeddings of shape [batch_size, embedding_dim]
        z_lidar (torch.Tensor): LiDAR embeddings of shape [batch_size, embedding_dim]
        temperature (float): Temperature parameter for scaling logits. Defaults to 0.07.
        
    Returns:
        torch.Tensor: Scalar contrastive loss value
        
    Note:
        The function assumes that RGB and LiDAR embeddings at the same batch index
        correspond to the same sample (positive pairs), while different indices
        represent negative pairs.
    """
    # L2 normalize embeddings to unit sphere - ensures similarity is based on direction, not magnitude
    z_rgb = F.normalize(z_rgb, dim=1)
    z_lidar = F.normalize(z_lidar, dim=1)

    # Compute similarity matrix: all RGB embeddings vs all LiDAR embeddings
    # Temperature scaling controls the sharpness of the softmax distribution
    logits = z_rgb @ z_lidar.T / temperature

    # Create labels for positive pairs - diagonal elements are positive matches
    # Each RGB embedding should match with the LiDAR embedding at the same batch index
    batch_size = z_rgb.size(0)
    labels = torch.arange(batch_size, device=z_rgb.device)

    # Bidirectional contrastive loss - both directions should agree
    # RGB-to-LiDAR: for each RGB, find matching LiDAR among all candidates
    loss_rgb_to_lidar = F.cross_entropy(logits, labels)
    # LiDAR-to-RGB: for each LiDAR, find matching RGB among all candidates  
    loss_lidar_to_rgb = F.cross_entropy(logits.T, labels)

    # Average both directions for symmetric loss
    return (loss_rgb_to_lidar + loss_lidar_to_rgb) / 2