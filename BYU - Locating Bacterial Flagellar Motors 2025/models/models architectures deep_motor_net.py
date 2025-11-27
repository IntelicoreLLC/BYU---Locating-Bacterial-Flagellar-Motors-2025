import torch
import torch.nn as nn
import torch.nn.functional as F

from models.architectures.building_blocks import (
    Conv3DBlock, ResidualBlock3D, SpatialAttention3D, SEBlock3D
)

class DeepMotorNet(nn.Module):
    """
    Enhanced 3D CNN with residual connections and attention mechanisms
    for detecting flagellar motors in tomograms.
    """
    
    def __init__(self, input_shape=(64, 64, 64), initial_filters=24, dropout_rate=0.3):
        super(DeepMotorNet, self).__init__()
        
        self.input_shape = input_shape
        
        # Encoder with residual blocks and attention
        self.enc1 = nn.Sequential(
            Conv3DBlock(1, initial_filters, kernel_size=7, stride=1, padding=3),
            ResidualBlock3D(initial_filters, dropout_rate=dropout_rate)
        )
        
        self.enc2 = nn.Sequential(
            Conv3DBlock(initial_filters, initial_filters*2, kernel_size=3, stride=2, padding=1),
            ResidualBlock3D(initial_filters*2, dropout_rate=dropout_rate),
            SpatialAttention3D(initial_filters*2)
        )
        
        self.enc3 = nn.Sequential(
            Conv3DBlock(initial_filters*2, initial_filters*4, kernel_size=3, stride=2, padding=1),
            ResidualBlock3D(initial_filters*4, dropout_rate=dropout_rate),
            SEBlock3D(initial_filters*4)
        )
        
        self.enc4 = nn.Sequential(
            Conv3DBlock(initial_filters*4, initial_filters*8, kernel_size=3, stride=2, padding=1),
            ResidualBlock3D(initial_filters*8, dropout_rate=dropout_rate),
            SpatialAttention3D(initial_filters*8)
        )
        
        # Dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool3d(1)
        
        # Fully connected layers for classification and regression
        fc_size = initial_filters * 8
        
        # Classification head (motor present/absent)
        self.fc_class = nn.Sequential(
            nn.Linear(fc_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Regression head (motor coordinates)
        self.fc_reg = nn.Sequential(
            nn.Linear(fc_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 3)
        )
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, D, H, W)
            
        Returns:
            has_motor: Probability of motor presence
            motor_loc: Predicted 3D coordinates
        """
        # Add channel dimension if needed
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Encoder pathway
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        
        # Global average pooling
        x = self.gap(x4)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Classification head
        has_motor = self.fc_class(x).squeeze(-1)
        
        # Regression head
        motor_loc = self.fc_reg(x)
        
        return has_motor, motor_loc