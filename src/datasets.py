# ===== DATASET CLASS =====
import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Optional, Any

class AssessmentDataset(Dataset):
    """Dataset class for loading cubes and spheres multimodal data.
    
    This dataset loads paired RGB images and LiDAR data for cubes and spheres,
    along with their corresponding azimuth and zenith angle information.
    """

    def __init__(self, root_dir: str, split: str, indices: np.ndarray, 
                 device: torch.device, img_transforms: Any) -> None:
        self.root_dir = root_dir
        self.split = split
        self.device = device
        self.img_transforms = img_transforms
        self.cube_dir = os.path.join(root_dir, "cubes")
        self.sphere_dir = os.path.join(root_dir, "spheres")

        # Load azimuth and zenith angles
        cube_az = np.load(os.path.join(self.cube_dir, "azimuth.npy"))
        cube_ze = np.load(os.path.join(self.cube_dir, "zenith.npy"))
        sph_az = np.load(os.path.join(self.sphere_dir, "azimuth.npy"))
        sph_ze = np.load(os.path.join(self.sphere_dir, "zenith.npy"))

        self.cube_azimuth = torch.from_numpy(cube_az).to(device)
        self.cube_zenith = torch.from_numpy(cube_ze).to(device)
        self.sphere_azimuth = torch.from_numpy(sph_az).to(device)
        self.sphere_zenith = torch.from_numpy(sph_ze).to(device)

        # Build samples only where BOTH rgb files exist
        self.samples = []
        for i in indices:
            fn = f"{i:04d}.png"
            cube_path = os.path.join(self.cube_dir, "rgb", fn)
            sphere_path = os.path.join(self.sphere_dir, "rgb", fn)
            if os.path.exists(cube_path) and os.path.exists(sphere_path):
                self.samples.append(("cube", i, 0))
                self.samples.append(("sphere", i, 1))
        print(f"{split} dataset: using {len(self.samples) // 2} paired indices")

    def __len__(self) -> int:
        """Return the total number of samples in the dataset.
        
        Returns:
            int: Number of samples in the dataset
        """
        return len(self.samples)

    def _load_rgb(self, base_dir: str, file_number: str) -> torch.Tensor:
        """Load and preprocess RGB image data.
        
        This method loads an RGB image, applies transformations, ensures it has
        exactly 3 channels, and adds an extra channel to make it 4-channel.
        
        Args:
            base_dir (str): Base directory containing the RGB images
            file_number (str): File number identifier (e.g., "0001")
            
        Returns:
            torch.Tensor: Preprocessed RGB tensor of shape [4, H, W]
        """
        img_path = os.path.join(base_dir, "rgb", file_number + ".png")
        img = Image.open(img_path)
        img = self.img_transforms(img).to(self.device)  # [C,H,W]

        # Ensure exactly 3 channels - handle edge cases where images might have different channel counts
        C, H, W = img.shape
        if C > 3:
            img = img[:3]  # Truncate to RGB if RGBA or other multi-channel format
        elif C < 3:
            # Pad grayscale images to RGB by duplicating or adding channels
            pad = torch.ones(3 - C, H, W, device=self.device)
            img = torch.cat([img, pad], dim=0)  # now 3

        # Add one extra channel to make 4 - this creates a consistent 4-channel input
        # for the neural network, where the 4th channel acts as an auxiliary feature
        extra = torch.ones(1, img.shape[1], img.shape[2], device=self.device)
        img4 = torch.cat([img, extra], dim=0)  # [4,H,W]
        return img4

    def _load_lidar(self, base_dir: str, file_number: str, 
                   azimuth: torch.Tensor, zenith: torch.Tensor) -> torch.Tensor:
        """Load and convert LiDAR depth data to XYZA coordinates.
        
        This method loads LiDAR depth data and converts it to XYZA coordinates
        using the provided azimuth and zenith angles.
        
        Args:
            base_dir (str): Base directory containing the LiDAR data
            file_number (str): File number identifier (e.g., "0001")
            azimuth (torch.Tensor): Azimuth angles for coordinate conversion
            zenith (torch.Tensor): Zenith angles for coordinate conversion
            
        Returns:
            torch.Tensor: XYZA coordinates tensor of shape [4, 64, 64]
        """
        lidar_path = os.path.join(base_dir, "lidar", file_number + ".npy")
        lidar_depth = np.load(lidar_path)
        lidar_depth = torch.from_numpy(lidar_depth).float().to(self.device)
        xyza = get_torch_xyza(lidar_depth, azimuth, zenith)  # [4,64,64]
        return xyza

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get a single sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing:
                - RGB image tensor of shape [4, H, W]
                - LiDAR XYZA tensor of shape [4, 64, 64]
                - Label tensor (0 for cube, 1 for sphere)
        """
        shape_type, sample_idx, label = self.samples[idx]
        file_number = f"{sample_idx:04d}"

        if shape_type == "cube":
            base_dir = self.cube_dir
            azimuth = self.cube_azimuth
            zenith = self.cube_zenith
        else:
            base_dir = self.sphere_dir
            azimuth = self.sphere_azimuth
            zenith = self.sphere_zenith

        rgb_img = self._load_rgb(base_dir, file_number)
        lidar_xyza = self._load_lidar(base_dir, file_number, azimuth, zenith)
        label_t = torch.tensor(label, dtype=torch.long, device=self.device)
        return rgb_img, lidar_xyza, label_t

def list_indices(class_dir: str) -> List[int]:
    """List all available indices for a given class directory.
    
    This function scans the RGB directory of a class and returns a sorted list
    of available file indices.
    
    Args:
        class_dir (str): Path to the class directory (e.g., cubes or spheres)
        
    Returns:
        List[int]: Sorted list of available file indices
    """
    rgb_dir = os.path.join(class_dir, "rgb")
    files = [f for f in os.listdir(rgb_dir) if f.endswith(".png")]
    return sorted(int(os.path.splitext(f)[0]) for f in files)

def get_assessment_dataloaders_full(
    root_dir: str,
    device: torch.device,
    img_transforms: Any,
    batch_size: int,
    val_frac: float = 0.2,
) -> Tuple[AssessmentDataset, DataLoader, AssessmentDataset, DataLoader]:
    """Build train/val AssessmentDataset and DataLoaders using FULL dataset.
    
    This function creates training and validation datasets using the complete
    set of available sphere indices (no 10% subsampling).
    
    Args:
        root_dir (str): Root directory containing the dataset
        device (torch.device): Device to load tensors onto
        img_transforms: Image transformation pipeline
        batch_size (int): Batch size for the data loaders
        val_frac (float): Fraction of data to use for validation. Defaults to 0.2.
        
    Returns:
        Tuple containing:
            - train_data (AssessmentDataset): Training dataset
            - train_loader (DataLoader): Training data loader
            - val_data (AssessmentDataset): Validation dataset
            - val_loader (DataLoader): Validation data loader
    """
    cube_dir   = os.path.join(root_dir, "cubes")
    sphere_dir = os.path.join(root_dir, "spheres")

    sphere_idxs = list_indices(sphere_dir)
    print("Sphere count (FULL):", len(sphere_idxs))

    # Use ALL indices (no 10% subsampling)
    subset_idxs = sphere_idxs  # Full list
    print("Using FULL indices:", len(subset_idxs), "total")

    indices    = np.array(subset_idxs)
    val_count  = max(1, int(val_frac * len(indices)))

    train_indices = indices[:-val_count]
    val_indices   = indices[-val_count:]

    print(f"Train samples: {len(train_indices)}, Val samples: {len(val_indices)}")

    train_data = AssessmentDataset(
        root_dir=root_dir,
        split="train",
        indices=train_indices,
        device=device,
        img_transforms=img_transforms,
    )
    val_data = AssessmentDataset(
        root_dir=root_dir,
        split="val",
        indices=val_indices,
        device=device,
        img_transforms=img_transforms,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    return train_data, train_loader, val_data, val_loader


def get_assessment_dataloaders_10pct(
    root_dir: str,
    device: torch.device,
    img_transforms: Any,
    batch_size: int,
    val_frac: float = 0.2,
) -> Tuple[AssessmentDataset, DataLoader, AssessmentDataset, DataLoader]:
    """Build train/val AssessmentDataset and DataLoaders using 10% of sphere indices.
    
    This function creates training and validation datasets using only 10% of the
    available sphere indices for faster experimentation and hyperparameter tuning.
    
    Args:
        root_dir (str): Root directory containing the dataset
        device (torch.device): Device to load tensors onto
        img_transforms: Image transformation pipeline
        batch_size (int): Batch size for the data loaders
        val_frac (float): Fraction of data to use for validation. Defaults to 0.2.
        
    Returns:
        Tuple containing:
            - train_data (AssessmentDataset): Training dataset
            - train_loader (DataLoader): Training data loader
            - val_data (AssessmentDataset): Validation dataset
            - val_loader (DataLoader): Validation data loader
    """
    cube_dir   = os.path.join(root_dir, "cubes")
    sphere_dir = os.path.join(root_dir, "spheres")

    sphere_idxs = list_indices(sphere_dir)
    print("Sphere count:", len(sphere_idxs))

    used_N = max(1, int(0.1 * len(sphere_idxs)))
    subset_idxs = sphere_idxs[:used_N]
    print("Requested indices:", subset_idxs[0], "to", subset_idxs[-1])

    indices   = np.array(subset_idxs)
    val_count = max(1, int(val_frac * len(indices)))

    train_indices = indices[:-val_count]
    val_indices   = indices[-val_count:]

    train_data = AssessmentDataset(
        root_dir=root_dir,
        split="train",
        indices=train_indices,
        device=device,
        img_transforms=img_transforms,
    )
    val_data = AssessmentDataset(
        root_dir=root_dir,
        split="val",
        indices=val_indices,
        device=device,
        img_transforms=img_transforms,
    )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    return train_data, train_loader, val_data, val_loader

def get_torch_xyza(lidar_depth: torch.Tensor, azimuth: torch.Tensor, 
                   zenith: torch.Tensor) -> torch.Tensor:
    """Convert lidar depth data to XYZA coordinates.
    
    This function converts LiDAR depth measurements to 3D Cartesian coordinates
    (X, Y, Z) using spherical coordinate transformation, and adds an alpha channel
    indicating valid depth measurements.

    Args:
        lidar_depth (torch.Tensor): Tensor of depth values of shape [H, W]
        azimuth (torch.Tensor): Azimuth angles tensor of shape [H] or [W]
        zenith (torch.Tensor): Zenith angles tensor of shape [H] or [W]

    Returns:
        torch.Tensor: XYZA coordinates tensor of shape [4, H, W] where:
            - Channel 0: X coordinates
            - Channel 1: Y coordinates  
            - Channel 2: Z coordinates
            - Channel 3: Alpha channel (1 for valid depths < 50.0, 0 otherwise)
    """
    # Spherical to Cartesian coordinate conversion
    # Using negative angles to match the coordinate system convention
    # X = r * sin(azimuth) * cos(zenith) - horizontal displacement
    x = lidar_depth * torch.sin(-azimuth[:, None]) * torch.cos(-zenith[None, :])
    # Y = r * cos(azimuth) * cos(zenith) - forward/backward displacement  
    y = lidar_depth * torch.cos(-azimuth[:, None]) * torch.cos(-zenith[None, :])
    # Z = r * sin(zenith) - vertical displacement
    z = lidar_depth * torch.sin(-zenith[None, :])
    
    # Alpha channel: mask for valid depth measurements
    # Depths >= 50.0 are considered invalid/out-of-range measurements
    a = torch.where(lidar_depth < 50.0,
                    torch.ones_like(lidar_depth),   # Valid depth: alpha = 1
                    torch.zeros_like(lidar_depth))  # Invalid depth: alpha = 0
    
    # Stack into 4-channel XYZA tensor
    xyza = torch.stack((x, y, z, a))
    return xyza


def count_params(model: torch.nn.Module) -> int:
    """Count the number of trainable parameters in a PyTorch model.
    
    This utility function counts all parameters in the model that have
    requires_grad=True, which represents the trainable parameters.
    
    Args:
        model (torch.nn.Module): PyTorch model to count parameters for
        
    Returns:
        int: Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)