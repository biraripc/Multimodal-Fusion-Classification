"""
Multimodal Fusion for Object Classification

This package provides implementations for multimodal fusion approaches
combining RGB and LiDAR data for object classification tasks.

Modules:
    models: Neural network architectures for multimodal fusion
    datasets: Data loading and preprocessing utilities
    training: Training loops and optimization utilities
    reproducibility: Utilities for ensuring reproducible experiments
"""

from .reproducibility import configure_environment, set_seed, print_environment_info

__version__ = "1.0.0"
__all__ = ["configure_environment", "set_seed", "print_environment_info"]