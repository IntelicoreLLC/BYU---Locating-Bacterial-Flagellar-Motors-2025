import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv3DBlock(nn.Module):
    """Basic 3D convolution block with batch normalization and activation."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True, activation='relu'):
        super(Conv3DBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        
        # Batch normalization
        self.use_bn = use_bn
        if use_bn:
            self.bn = nn.BatchNorm3d(out_channels)
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.2, inplace=True)
        elif activation == 'gelu':
            self.activation = nn.GELU()
        elif activation == 'swish':
            self.activation = nn.SiLU(inplace=True)  # SiLU is Swish
        else:
            self.activation = nn.Identity()
    
    def forward(self, x):
        x = self.conv(x)
        if self.use_bn:
            x = self.bn(x)
        x = self.activation(x)
        return x

class ResidualBlock3D(nn.Module):
    """3D Residual block with skip connections for improved gradient flow."""
    
    def __init__(self, channels, kernel_size=3, stride=1, padding=1, dropout_rate=0.3):
        super(ResidualBlock3D, self).__init__()
        
        self.block1 = Conv3DBlock(
            channels, channels, kernel_size, stride, padding
        )
        self.block2 = Conv3DBlock(
            channels, channels, kernel_size, stride, padding, activation=None
        )
        self.dropout = nn.Dropout3d(p=dropout_rate)
        self.activation = nn.ReLU(inplace=True)
    
    def forward(self, x):
        residual = x
        out = self.block1(x)
        out = self.dropout(out)
        out = self.block2(out)
        out += residual  # Skip connection
        out = self.activation(out)
        return out

class SpatialAttention3D(nn.Module):
    """Spatial attention module for 3D data to focus on relevant regions."""
    
    def __init__(self, in_channels, reduction_ratio=8):
        super(SpatialAttention3D, self).__init__()
        
        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)
        
        self.channel_attention = nn.Sequential(
            nn.Conv3d(in_channels * 2, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.conv = nn.Conv3d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        # Channel attention
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)
        channel_out = self.channel_attention(torch.cat([avg_out, max_out], dim=1))
        x = x * channel_out
        
        # Spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_out = self.conv(torch.cat([avg_out, max_out], dim=1))
        spatial_out = self.sigmoid(spatial_out)
        
        # Apply attention
        x = x * spatial_out
        
        return x

class SEBlock3D(nn.Module):
    """3D Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, channels, reduction_ratio=16):
        super(SEBlock3D, self).__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction_ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction_ratio, channels, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y