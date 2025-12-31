"""
Reproducibility utilities for ensuring consistent results across experiments.

This module provides functions for setting random seeds and configuring
the environment for reproducible machine learning experiments.
"""

import os
import random
import numpy as np
import torch
from typing import Optional


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible results across all libraries.
    
    This function sets the random seed for Python's built-in random module,
    NumPy, and PyTorch to ensure reproducible results across different runs
    of the same experiment.
    
    Args:
        seed (int): Random seed value. Defaults to 42.
        
    Note:
        This function also configures PyTorch for deterministic operations
        when possible, though this may impact performance.
    """
    # Set Python random seed
    random.seed(seed)
    
    # Set NumPy random seed
    np.random.seed(seed)
    
    # Set PyTorch random seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    
    # Configure PyTorch for deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variable for additional determinism
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"Random seed set to {seed} for reproducible results")


def configure_environment(seed: int = 42, cuda_deterministic: bool = True) -> None:
    """Configure the environment for reproducible experiments.
    
    This function sets up the complete environment for reproducible machine
    learning experiments, including random seeds and CUDA settings.
    
    Args:
        seed (int): Random seed value. Defaults to 42.
        cuda_deterministic (bool): Whether to enable CUDA deterministic operations.
            Defaults to True. Set to False for better performance at the cost of
            some reproducibility.
            
    Warning:
        Enabling CUDA deterministic operations may significantly impact performance.
        Consider setting cuda_deterministic=False for production training if
        exact reproducibility is not required.
    """
    set_seed(seed)
    
    if cuda_deterministic and torch.cuda.is_available():
        # Additional CUDA deterministic settings
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print("CUDA deterministic mode enabled (may impact performance)")
    elif torch.cuda.is_available():
        # Allow CUDA optimizations for better performance
        torch.backends.cudnn.benchmark = True
        print("CUDA optimizations enabled (may reduce reproducibility)")
    
    print(f"Environment configured for reproducibility with seed {seed}")


def get_device_info() -> dict:
    """Get information about the current device and environment.
    
    Returns:
        dict: Dictionary containing device information including:
            - device: Current PyTorch device
            - cuda_available: Whether CUDA is available
            - cuda_version: CUDA version if available
            - device_count: Number of CUDA devices
            - device_name: Name of the current CUDA device
    """
    device_info = {
        'device': torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'device_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    }
    
    return device_info


def print_environment_info() -> None:
    """Print comprehensive environment information for debugging and documentation.
    
    This function prints information about the current environment including
    PyTorch version, CUDA availability, device information, and reproducibility
    settings.
    """
    print("=== Environment Information ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"NumPy version: {np.__version__}")
    
    device_info = get_device_info()
    print(f"Device: {device_info['device']}")
    print(f"CUDA available: {device_info['cuda_available']}")
    
    if device_info['cuda_available']:
        print(f"CUDA version: {device_info['cuda_version']}")
        print(f"Device count: {device_info['device_count']}")
        print(f"Device name: {device_info['device_name']}")
        print(f"CUDNN deterministic: {torch.backends.cudnn.deterministic}")
        print(f"CUDNN benchmark: {torch.backends.cudnn.benchmark}")
    
    print(f"Python hash seed: {os.environ.get('PYTHONHASHSEED', 'Not set')}")
    print("================================")