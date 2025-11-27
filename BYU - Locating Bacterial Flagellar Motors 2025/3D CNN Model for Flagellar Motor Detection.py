import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv3DBlock(nn.Module):
    """Basic 3D convolution block with batch normalization and activation."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Conv3DBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class MotorDetectionNet(nn.Module):
    """
    3D CNN for detecting flagellar motors in tomograms.
    Outputs both binary classification (motor present) and 3D coordinates.
    """
    
    def __init__(self, input_shape=(64, 64, 64), initial_filters=16, dropout_rate=0.3):
        super(MotorDetectionNet, self).__init__()
        
        self.input_shape = input_shape
        
        # Encoder
        self.enc1 = Conv3DBlock(1, initial_filters)
        self.enc2 = Conv3DBlock(initial_filters, initial_filters*2)
        self.enc3 = Conv3DBlock(initial_filters*2, initial_filters*4)
        self.enc4 = Conv3DBlock(initial_filters*4, initial_filters*8)
        
        # Max pooling
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool3d(1)
        
        # Fully connected layers for classification and regression
        fc_size = initial_filters * 8
        
        # Classification head (motor present/absent)
        self.fc_class = nn.Sequential(
            nn.Linear(fc_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Regression head (motor coordinates)
        self.fc_reg = nn.Sequential(
            nn.Linear(fc_size, 128),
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
        
        # Encoder
        x = self.enc1(x)
        x = self.pool(x)
        
        x = self.enc2(x)
        x = self.pool(x)
        
        x = self.dropout(x)
        x = self.enc3(x)
        x = self.pool(x)
        
        x = self.dropout(x)
        x = self.enc4(x)
        
        # Global average pooling
        x = self.gap(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Classification head
        has_motor = self.fc_class(x).squeeze(-1)
        
        # Regression head
        motor_loc = self.fc_reg(x)
        
        return has_motor, motor_loc

class MotorUNet3D(nn.Module):
    """
    3D U-Net architecture for motor detection with skip connections.
    """
    
    def __init__(self, input_shape=(64, 64, 64), input_channels=1, initial_filters=16, dropout_rate=0.3):
        super(MotorUNet3D, self).__init__()
        
        self.input_shape = input_shape
        
        # Encoder
        self.enc1 = Conv3DBlock(input_channels, initial_filters)
        self.enc2 = Conv3DBlock(initial_filters, initial_filters*2)
        self.enc3 = Conv3DBlock(initial_filters*2, initial_filters*4)
        self.enc4 = Conv3DBlock(initial_filters*4, initial_filters*8)
        
        # Bridge
        self.bridge = Conv3DBlock(initial_filters*8, initial_filters*16)
        
        # Decoder
        self.dec4 = Conv3DBlock(initial_filters*24, initial_filters*8)
        self.dec3 = Conv3DBlock(initial_filters*12, initial_filters*4)
        self.dec2 = Conv3DBlock(initial_filters*6, initial_filters*2)
        self.dec1 = Conv3DBlock(initial_filters*3, initial_filters)
        
        # Max pooling
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # Upsampling
        self.up4 = nn.ConvTranspose3d(initial_filters*16, initial_filters*16, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose3d(initial_filters*8, initial_filters*8, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(initial_filters*4, initial_filters*4, kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose3d(initial_filters*2, initial_filters*2, kernel_size=2, stride=2)
        
        # Dropout
        self.dropout = nn.Dropout3d(p=dropout_rate)
        
        # Final convolution
        self.final = nn.Conv3d(initial_filters, 1, kernel_size=1)
        
        # Global average pooling
        self.gap = nn.AdaptiveAvgPool3d(1)
        
        # Fully connected layers for classification and regression
        fc_size = initial_filters * 16
        
        # Classification head (motor present/absent)
        self.fc_class = nn.Sequential(
            nn.Linear(fc_size, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        # Regression head (motor coordinates)
        self.fc_reg = nn.Sequential(
            nn.Linear(fc_size, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 3)
        )
    
    def forward(self, x):
        """
        Forward pass through the U-Net.
        
        Args:
            x: Input tensor of shape (batch_size, 1, D, H, W)
            
        Returns:
            has_motor: Probability of motor presence
            motor_loc: Predicted 3D coordinates
        """
        # Add channel dimension if needed
        if x.dim() == 4:
            x = x.unsqueeze(1)
        
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool(e4)
        
        # Bridge
        b = self.bridge(p4)
        
        # Features for classification/regression
        features = self.gap(b)
        features = features.view(features.size(0), -1)  # Flatten
        
        # Classification head
        has_motor = self.fc_class(features).squeeze(-1)
        
        # Regression head
        motor_loc = self.fc_reg(features)
        
        # Decoder (only used during training for auxiliary segmentation task)
        d4 = self.up4(b)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Final output (heatmap)
        heatmap = self.final(d1)
        
        return has_motor, motor_loc, heatmap

def weighted_binary_cross_entropy(pred, target, weight_pos=2.0):
    """
    Weighted binary cross entropy loss for imbalanced datasets.
    Puts more weight on positive samples.
    
    Args:
        pred: Predicted probabilities
        target: Ground truth (0 or 1)
        weight_pos: Weight for positive samples
    """
    loss = - (weight_pos * target * torch.log(pred + 1e-8) + 
              (1 - target) * torch.log(1 - pred + 1e-8))
    return loss.mean()

def motor_detection_loss(has_motor_pred, has_motor_true, 
                         motor_loc_pred, motor_loc_true, 
                         cls_weight=1.0, reg_weight=1.0):
    """
    Combined loss function for motor detection.
    
    Args:
        has_motor_pred: Predicted probability of motor presence
        has_motor_true: Ground truth of motor presence (0 or 1)
        motor_loc_pred: Predicted motor location
        motor_loc_true: Ground truth motor location
        cls_weight: Weight for classification loss
        reg_weight: Weight for regression loss
    """
    # Classification loss
    cls_loss = weighted_binary_cross_entropy(has_motor_pred, has_motor_true)
    
    # Regression loss (only for samples with motors)
    reg_loss = torch.tensor(0.0, device=has_motor_pred.device)
    if has_motor_true.sum() > 0:
        # Create a mask for samples with motors
        mask = has_motor_true.bool()
        
        # Apply mask to get predictions and ground truth for samples with motors
        loc_pred = motor_loc_pred[mask]
        loc_true = motor_loc_true[mask]
        
        # Mean squared error for location
        reg_loss = F.mse_loss(loc_pred, loc_true)
    
    # Combined loss
    total_loss = cls_weight * cls_loss + reg_weight * reg_loss
    
    return total_loss, cls_loss, reg_loss

class DiceLoss(nn.Module):
    """Dice loss for segmentation tasks."""
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        # Flatten predictions and targets
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice

def combined_detection_segmentation_loss(has_motor_pred, has_motor_true, 
                                        motor_loc_pred, motor_loc_true,
                                        heatmap_pred, heatmap_true,
                                        cls_weight=1.0, reg_weight=1.0, seg_weight=0.5):
    """
    Combined loss for detection and auxiliary segmentation.
    
    Args:
        has_motor_pred: Predicted probability of motor presence
        has_motor_true: Ground truth of motor presence (0 or 1)
        motor_loc_pred: Predicted motor location
        motor_loc_true: Ground truth motor location
        heatmap_pred: Predicted heatmap/segmentation
        heatmap_true: Ground truth heatmap/segmentation
        cls_weight: Weight for classification loss
        reg_weight: Weight for regression loss
        seg_weight: Weight for segmentation loss
    """
    # Detection loss
    det_loss, cls_loss, reg_loss = motor_detection_loss(
        has_motor_pred, has_motor_true, 
        motor_loc_pred, motor_loc_true, 
        cls_weight, reg_weight
    )
    
    # Segmentation loss
    dice_loss = DiceLoss()(heatmap_pred, heatmap_true)
    
    # Combined loss
    total_loss = det_loss + seg_weight * dice_loss
    
    return total_loss, cls_loss, reg_loss, dice_loss