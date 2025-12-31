# ===== COMMON MODEL CLASS =====
import torch
import torch.nn as nn
from typing import Literal, Tuple

class IntermediateFusionClassifier(nn.Module):
    """Intermediate fusion classifier that fuses RGB and LiDAR features at an intermediate level.
    
    This model processes RGB and LiDAR inputs through separate early convolutional layers,
    fuses the features using various fusion strategies, and then processes through shared
    layers for final classification.
    """

    def __init__(self, fusion: str = "concat") -> None:
        super().__init__()
        # Early processing layers for RGB input - extract low-level features
        self.rgb_early = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),  # 4-channel input (RGB + extra channel)
            nn.ReLU(),
            nn.MaxPool2d(2),                 # Downsample by factor of 2
            nn.Conv2d(32, 64, 3, padding=1), # Increase feature depth
            nn.ReLU(),
        )
        # Early processing layers for LiDAR input - extract low-level features
        self.lidar_early = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),  # 4-channel input (XYZA coordinates)
            nn.ReLU(),
            nn.MaxPool2d(2),                 # Downsample by factor of 2
            nn.Conv2d(32, 64, 3, padding=1), # Increase feature depth
            nn.ReLU(),
        )
        self.fusion = fusion
        
        # Determine input channels for shared layers based on fusion strategy
        if fusion == "concat":
            in_ch = 128  # 64 (RGB) + 64 (LiDAR) channels after concatenation
        else:
            in_ch = 64   # Element-wise operations preserve channel count

        # Shared processing layers after fusion - learn joint representations
        self.shared = nn.Sequential(
            nn.MaxPool2d(2),                    # Further downsampling
            nn.Conv2d(in_ch, 128, 3, padding=1), # Extract higher-level features
            nn.ReLU(),
            nn.MaxPool2d(2),                    # Final spatial downsampling
        )
        # Final classification layers
        self.fc = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),  # Flatten spatial dimensions (8x8 after pooling)
            nn.ReLU(),
            nn.Linear(256, 2),             # Binary classification (cubes vs spheres)
        )

    def fuse_maps(self, f_rgb: torch.Tensor, f_lidar: torch.Tensor) -> torch.Tensor:
        """Fuse RGB and LiDAR feature maps using the specified fusion strategy.
        
        Args:
            f_rgb (torch.Tensor): RGB feature maps of shape [batch_size, channels, height, width]
            f_lidar (torch.Tensor): LiDAR feature maps of shape [batch_size, channels, height, width]
            
        Returns:
            torch.Tensor: Fused feature maps
            
        Raises:
            ValueError: If fusion strategy is not one of "concat", "add", or "hadamard"
        """
        if self.fusion == "concat":
            return torch.cat([f_rgb, f_lidar], dim=1)
        elif self.fusion == "add":
            return f_rgb + f_lidar
        elif self.fusion == "hadamard":
            return f_rgb * f_lidar
        else:
            raise ValueError(self.fusion)

    def forward(self, rgb: torch.Tensor, lidar: torch.Tensor) -> torch.Tensor:
        """Forward pass through the intermediate fusion classifier.
        
        Args:
            rgb (torch.Tensor): RGB input tensor of shape [batch_size, 4, height, width]
            lidar (torch.Tensor): LiDAR input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: Classification logits of shape [batch_size, 2]
        """
        f_rgb = self.rgb_early(rgb)
        f_lidar = self.lidar_early(lidar)
        fused = self.fuse_maps(f_rgb, f_lidar)
        x = self.shared(fused)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class RGBEncoder(nn.Module):
    """RGB encoder that processes RGB images into embeddings.
    
    This encoder uses convolutional layers to process RGB images and outputs
    a fixed-size embedding vector.
    
    Args:
        emb_dim (int): Dimension of the output embedding. Defaults to 256.
        
    Attributes:
        conv (nn.Sequential): Convolutional layers for feature extraction
        fc (nn.Linear): Final linear layer to produce embeddings
    """
    
    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(64 * 16 * 16, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the RGB encoder.
        
        Args:
            x (torch.Tensor): RGB input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: RGB embeddings of shape [batch_size, emb_dim]
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class LiDAREncoder(nn.Module):
    """LiDAR encoder that processes LiDAR data into embeddings.
    
    This encoder uses convolutional layers to process LiDAR XYZA data and outputs
    a fixed-size embedding vector.
    
    Args:
        emb_dim (int): Dimension of the output embedding. Defaults to 256.
        
    Attributes:
        conv (nn.Sequential): Convolutional layers for feature extraction
        fc (nn.Linear): Final linear layer to produce embeddings
    """
    
    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Linear(64 * 16 * 16, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the LiDAR encoder.
        
        Args:
            x (torch.Tensor): LiDAR input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: LiDAR embeddings of shape [batch_size, emb_dim]
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class LateFusionClassifier(nn.Module):
    """Late fusion classifier that fuses RGB and LiDAR embeddings for classification.
    
    This model uses separate encoders for RGB and LiDAR inputs, fuses their embeddings
    using various fusion strategies, and performs final classification.
    
    Args:
        emb_dim (int): Dimension of the embeddings. Defaults to 256.
        fusion (str): Fusion strategy to use. Options are "concat", "add", or "hadamard".
            Defaults to "concat".
            
    Attributes:
        rgb_encoder (RGBEncoder): RGB encoder module
        lidar_encoder (LiDAREncoder): LiDAR encoder module
        fusion (str): The fusion strategy being used
        classifier (nn.Sequential): Final classification layers
    """
    
    def __init__(self, emb_dim: int = 256, fusion: str = "concat") -> None:
        super().__init__()
        self.rgb_encoder = RGBEncoder(emb_dim)
        self.lidar_encoder = LiDAREncoder(emb_dim)
        self.fusion = fusion

        # Determine classifier input dimension based on fusion strategy
        if fusion == "concat":
            in_dim = 2 * emb_dim  # Concatenated embeddings double the dimension
        else:
            in_dim = emb_dim      # Element-wise operations preserve dimension

        # Classification network with dropout for regularization
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2),  # Binary classification: cubes vs spheres
        )

    def fuse(self, rgb_emb: torch.Tensor, lidar_emb: torch.Tensor) -> torch.Tensor:
        """Fuse RGB and LiDAR embeddings using the specified fusion strategy.
        
        Args:
            rgb_emb (torch.Tensor): RGB embeddings of shape [batch_size, emb_dim]
            lidar_emb (torch.Tensor): LiDAR embeddings of shape [batch_size, emb_dim]
            
        Returns:
            torch.Tensor: Fused embeddings
            
        Raises:
            ValueError: If fusion strategy is not one of "concat", "add", or "hadamard"
        """
        if self.fusion == "concat":
            return torch.cat([rgb_emb, lidar_emb], dim=1)
        elif self.fusion == "add":
            return rgb_emb + lidar_emb
        elif self.fusion == "hadamard":
            return rgb_emb * lidar_emb
        else:
            raise ValueError(self.fusion)

    def forward(self, rgb: torch.Tensor, lidar: torch.Tensor) -> torch.Tensor:
        """Forward pass through the late fusion classifier.
        
        Args:
            rgb (torch.Tensor): RGB input tensor of shape [batch_size, 4, height, width]
            lidar (torch.Tensor): LiDAR input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: Classification logits of shape [batch_size, 2]
        """
        rgb_emb = self.rgb_encoder(rgb)
        lidar_emb = self.lidar_encoder(lidar)
        fused = self.fuse(rgb_emb, lidar_emb)
        return self.classifier(fused)

# Task 4.1

class RGBEncoderStrided(nn.Module):
    """RGB encoder using strided convolutions instead of max pooling.
    
    This encoder uses strided convolutions for downsampling instead of max pooling
    operations, which can provide better feature preservation.
    
    Args:
        emb_dim (int): Dimension of the output embedding. Defaults to 256.
        
    Attributes:
        conv (nn.Sequential): Convolutional layers with strided convolutions
        fc (nn.Linear): Final linear layer to produce embeddings
    """
    
    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),      # 64x64 -> 64x64
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 64x64 -> 32x32
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16
            nn.ReLU(),
        )
        self.fc = nn.Linear(64 * 16 * 16, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the strided RGB encoder.
        
        Args:
            x (torch.Tensor): RGB input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: RGB embeddings of shape [batch_size, emb_dim]
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class LiDAREncoderStrided(nn.Module):
    """LiDAR encoder using strided convolutions instead of max pooling.
    
    This encoder uses strided convolutions for downsampling instead of max pooling
    operations, which can provide better feature preservation.
    
    Args:
        emb_dim (int): Dimension of the output embedding. Defaults to 256.
        
    Attributes:
        conv (nn.Sequential): Convolutional layers with strided convolutions
        fc (nn.Linear): Final linear layer to produce embeddings
    """
    
    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.fc = nn.Linear(64 * 16 * 16, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the strided LiDAR encoder.
        
        Args:
            x (torch.Tensor): LiDAR input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: LiDAR embeddings of shape [batch_size, emb_dim]
        """
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class IntermediateFusionClassifierStrided(nn.Module):
    """Intermediate fusion classifier using strided convolutions instead of max pooling.
    
    This model is similar to IntermediateFusionClassifier but uses strided convolutions
    for downsampling instead of max pooling operations.
    
    Args:
        fusion (str): Fusion strategy to use. Options are "concat", "add", or "hadamard".
            Defaults to "concat".
    
    Attributes:
        rgb_early (nn.Sequential): Early RGB processing layers with strided convolutions
        lidar_early (nn.Sequential): Early LiDAR processing layers with strided convolutions
        fusion (str): The fusion strategy being used
        shared (nn.Sequential): Shared processing layers after fusion
        fc (nn.Sequential): Final fully connected classification layers
    """
    
    def __init__(self, fusion: str = "concat") -> None:
        super().__init__()
        # Early per-modality stages: replace MaxPool2d(2) with stride-2 convolutions
        # This approach preserves more spatial information compared to max pooling
        self.rgb_early = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),                # 64x64 -> 64x64
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),     # 64x64 -> 32x32 (strided downsampling)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),               # 32x32 -> 32x32
            nn.ReLU(),
        )
        self.lidar_early = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),                # Same architecture for LiDAR
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),     # Strided downsampling
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        self.fusion = fusion
        # Channel calculation for fusion - same logic as regular intermediate fusion
        if fusion == "concat":
            in_ch = 128  # 64 + 64 channels after concatenation
        else:
            in_ch = 64   # Element-wise operations preserve channel count

        # Shared processing with mixed downsampling strategies
        self.shared = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1),  # 32x32 -> 16x16 (strided)
            nn.ReLU(),
            nn.Conv2d(in_ch, 128, kernel_size=3, padding=1),             # 16x16 -> 16x16
            nn.ReLU(),
            nn.MaxPool2d(2),                                             # 16x16 -> 8x8 (kept as max pooling)
        )

        self.fc = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),  # Final spatial size is 8x8
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def fuse_maps(self, f_rgb: torch.Tensor, f_lidar: torch.Tensor) -> torch.Tensor:
        """Fuse RGB and LiDAR feature maps using the specified fusion strategy.
        
        Args:
            f_rgb (torch.Tensor): RGB feature maps of shape [batch_size, channels, height, width]
            f_lidar (torch.Tensor): LiDAR feature maps of shape [batch_size, channels, height, width]
            
        Returns:
            torch.Tensor: Fused feature maps
            
        Raises:
            ValueError: If fusion strategy is not one of "concat", "add", or "hadamard"
        """
        if self.fusion == "concat":
            return torch.cat([f_rgb, f_lidar], dim=1)
        elif self.fusion == "add":
            return f_rgb + f_lidar
        elif self.fusion == "hadamard":
            return f_rgb * f_lidar
        else:
            raise ValueError(self.fusion)

    def forward(self, rgb: torch.Tensor, lidar: torch.Tensor) -> torch.Tensor:
        """Forward pass through the strided intermediate fusion classifier.
        
        Args:
            rgb (torch.Tensor): RGB input tensor of shape [batch_size, 4, height, width]
            lidar (torch.Tensor): LiDAR input tensor of shape [batch_size, 4, height, width]
            
        Returns:
            torch.Tensor: Classification logits of shape [batch_size, 2]
        """
        f_rgb = self.rgb_early(rgb)
        f_lidar = self.lidar_early(lidar)
        fused = self.fuse_maps(f_rgb, f_lidar)
        x = self.shared(fused)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class RGB2LiDARProjector(nn.Module):
    """Projector network that maps RGB embeddings to LiDAR embedding space.
    
    This network is used for contrastive learning to align RGB and LiDAR
    representations in a shared embedding space.
    
    Args:
        emb_dim (int): Dimension of the input and output embeddings. Defaults to 256.
        hidden_dim (int): Dimension of the hidden layer. Defaults to 512.
        
    Attributes:
        net (nn.Sequential): The projection network layers
    """
    
    def __init__(self, emb_dim: int = 256, hidden_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the projector network.
        
        Args:
            x (torch.Tensor): Input embeddings of shape [batch_size, emb_dim]
            
        Returns:
            torch.Tensor: Projected embeddings of shape [batch_size, emb_dim]
        """
        return self.net(x)

class LiDAREmbClassifier(nn.Module):
    """Classifier that operates on LiDAR embeddings for classification tasks.
    
    This classifier takes LiDAR embeddings as input and performs classification
    using fully connected layers with dropout for regularization.
    
    Args:
        emb_dim (int): Dimension of the input embeddings. Defaults to 256.
        num_classes (int): Number of output classes. Defaults to 2.
        
    Attributes:
        fc (nn.Sequential): Fully connected classification layers
    """
    
    def __init__(self, emb_dim: int = 256, num_classes: int = 2) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(emb_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the LiDAR embedding classifier.
        
        Args:
            x (torch.Tensor): LiDAR embeddings of shape [batch_size, emb_dim]
            
        Returns:
            torch.Tensor: Classification logits of shape [batch_size, num_classes]
        """
        return self.fc(x)