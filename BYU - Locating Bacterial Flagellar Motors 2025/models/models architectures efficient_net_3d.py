import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.architectures.building_blocks import SEBlock3D

class MBConv3D(nn.Module):
    """3D version of Mobile Inverted Bottleneck Conv Block with SE (MBConv)"""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 expand_ratio=6, se_ratio=0.25, dropout_rate=0.2):
        super(MBConv3D, self).__init__()
        
        self.use_residual = in_channels == out_channels and stride == 1
        expanded_channels = in_channels * expand_ratio
        
        # Layers
        layers = []
        
        # Expansion phase
        if expand_ratio != 1:
            layers.extend([
                # Pointwise expansion
                nn.Conv3d(in_channels, expanded_channels, kernel_size=1, bias=False),
                nn.BatchNorm3d(expanded_channels),
                nn.SiLU(inplace=True)
            ])
        
        # Depthwise convolution
        layers.extend([
            # Depthwise conv
            nn.Conv3d(expanded_channels, expanded_channels, kernel_size=kernel_size, 
                      stride=stride, padding=kernel_size//2, groups=expanded_channels, bias=False),
            nn.BatchNorm3d(expanded_channels),
            nn.SiLU(inplace=True)
        ])
        
        # Squeeze and Excitation
        if se_ratio > 0:
            se_channels = max(1, int(in_channels * se_ratio))
            layers.append(SEBlock3D(expanded_channels, reduction_ratio=expanded_channels//se_channels))
        
        # Pointwise linear projection
        layers.extend([
            nn.Conv3d(expanded_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels)
        ])
        
        self.block = nn.Sequential(*layers)
        self.dropout = nn.Dropout3d(dropout_rate)
        
    def forward(self, x):
        result = self.block(x)
        if self.use_residual:
            result = x + self.dropout(result)
        return result

class EfficientNet3D(nn.Module):
    """
    EfficientNet-inspired architecture for 3D motor detection
    with parameter-efficient design and strong performance.
    """
    
    def __init__(self, input_shape=(64, 64, 64), width_multiplier=1.0, 
                 depth_multiplier=1.0, dropout_rate=0.3):
        super(EfficientNet3D, self).__init__()
        
        # Base number of filters
        initial_filters = int(16 * width_multiplier)
        
        # First convolution layer
        self.conv_stem = nn.Sequential(
            nn.Conv3d(1, initial_filters, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(initial_filters),
            nn.SiLU(inplace=True)
        )
        
        # MBConv blocks configuration: (channels, kernel_size, stride, expansion_ratio, repeats)
        mbconv_config = [
            (initial_filters, 16, 3, 1, 1, 1),         # MBConv1 3x3
            (16, 24, 3, 2, 6, 2),                      # MBConv6 3x3
            (24, 40, 5, 2, 6, 2),                      # MBConv6 5x5
            (40, 80, 3, 2, 6, 3),                      # MBConv6 3x3
            (80, 112, 5, 1, 6, 3),                     # MBConv6 5x5
            (112, 192, 5, 2, 6, 4),                    # MBConv6 5x5
            (192, 320, 3, 1, 6, 1)                     # MBConv6 3x3
        ]
        
        # Adjust repeats based on depth multiplier
        mbconv_config = [
            (in_c, out_c, k, s, e, int(math.ceil(r * depth_multiplier)))
            for in_c, out_c, k, s, e, r in mbconv_config
        ]
        
        # Build MBConv blocks
        self.blocks = nn.ModuleList()
        for in_c, out_c, k, s, e, r in mbconv_config:
            # Adjust channels based on width multiplier
            out_c = int(out_c * width_multiplier)
            
            # First block with stride
            self.blocks.append(MBConv3D(in_c, out_c, kernel_size=k, stride=s, 
                                       expand_ratio=e, dropout_rate=dropout_rate))
            
            # Remaining blocks
            for _ in range(1, r):
                self.blocks.append(MBConv3D(out_c, out_c, kernel_size=k, stride=1,
                                           expand_ratio=e, dropout_rate=dropout_rate))
        
        # Last conv layer
        last_channels = int(1280 * width_multiplier)
        self.conv_head = nn.Sequential(
            nn.Conv3d(int(320 * width_multiplier), last_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(last_channels),
            nn.SiLU(inplace=True)
        )
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool3d(1)
        
        # Classification head
        self.fc_class = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(last_channels, 1),
            nn.Sigmoid()
        )
        
        # Regression head
        self.fc_reg = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(last_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 3)
        )
    
    def forward(self, x):
        # Add channel dimension if needed
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Stem
        x = self.conv_stem(x)
        
        # MBConv blocks
        for block in self.blocks:
            x = block(x)
        
        # Head
        x = self.conv_head(x)
        
        # Pooling
        x = self.gap(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Classification head
        has_motor = self.fc_class(x).squeeze(-1)
        
        # Regression head
        motor_loc = self.fc_reg(x)
        
        return has_motor, motor_loc