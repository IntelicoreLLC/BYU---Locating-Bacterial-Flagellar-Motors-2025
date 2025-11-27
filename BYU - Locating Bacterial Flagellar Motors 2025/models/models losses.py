import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with imbalanced datasets.
    Focuses on hard examples by down-weighting easy examples.
    
    Reference: Lin et al., "Focal Loss for Dense Object Detection", 2017
    """
    
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean', pos_weight=None):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.pos_weight = pos_weight
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: Predictions from model (probabilities after sigmoid)
            targets: Ground truth labels (0 or 1)
        """
        # Apply sigmoid if inputs are logits
        if not (inputs.min() >= 0 and inputs.max() <= 1):
            inputs = torch.sigmoid(inputs)
        
        # Binary cross entropy
        bce = F.binary_cross_entropy(inputs, targets, reduction='none')
        
        # Focal weighting
        p_t = targets * inputs + (1 - targets) * (1 - inputs)
        alpha_t = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal_weight = alpha_t * (1 - p_t).pow(self.gamma)
        
        # Apply positive weight if specified
        if self.pos_weight is not None:
            focal_weight = focal_weight * (targets * (self.pos_weight - 1) + 1)
        
        loss = focal_weight * bce
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:  # 'none'
            return loss

class WingLoss(nn.Module):
    """
    Wing Loss for regression tasks with bounded outputs.
    More robust to outliers than L1 or L2 loss.
    
    Reference: Feng et al., "Wing Loss for Robust Facial Landmark Localisation with Convolutional Neural Networks", 2018
    """
    
    def __init__(self, omega=10.0, epsilon=2.0, max_distance=1000):
        super(WingLoss, self).__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.max_distance = max_distance  # Maximum distance beyond which we use L1 loss
    
    def forward(self, pred, target, has_motor=None):
        """
        Args:
            pred: Predicted coordinates
            target: Ground truth coordinates
            has_motor: Binary tensor indicating which samples have motors (optional)
        """
        # If has_motor is provided, only compute loss for samples with motors
        if has_motor is not None:
            mask = has_motor.bool()
            if mask.sum() == 0:  # No motors in batch
                return torch.tensor(0.0, device=pred.device)
            
            pred = pred[mask]
            target = target[mask]
        
        # Compute absolute difference
        diff = torch.abs(pred - target)
        
        # Apply max distance threshold to avoid extreme outliers
        diff = torch.clamp(diff, max=self.max_distance)
        
        # Wing loss formula
        condition = diff < self.omega
        loss = torch.where(
            condition,
            self.omega * torch.log(1 + diff / self.epsilon),
            diff - self.omega + self.omega * torch.log(1 + self.omega / self.epsilon)
        )
        
        return loss.mean()

class DiceLoss(nn.Module):
    """
    Dice loss for segmentation tasks.
    
    Args:
        smooth (float): Small constant to avoid division by zero
    """
    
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

class CombinedMotorLoss(nn.Module):
    """
    Combined loss for motor detection with classification, regression, and
    optional segmentation components.
    
    Supports flexible loss functions and weighting.
    """
    
    def __init__(self, cls_weight=1.0, reg_weight=1.0, seg_weight=0.5,
                 cls_loss_type='focal', reg_loss_type='wing', reg_apply_to_positive=True):
        super(CombinedMotorLoss, self).__init__()
        
        self.cls_weight = cls_weight
        self.reg_weight = reg_weight
        self.seg_weight = seg_weight
        self.reg_apply_to_positive = reg_apply_to_positive
        
        # Classification loss
        if cls_loss_type == 'focal':
            self.cls_loss_fn = FocalLoss(alpha=0.25, gamma=2.0, pos_weight=2.0)
        elif cls_loss_type == 'bce':
            self.cls_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))
        else:
            raise ValueError(f"Unsupported classification loss: {cls_loss_type}")
        
        # Regression loss
        if reg_loss_type == 'wing':
            self.reg_loss_fn = WingLoss(omega=10.0, epsilon=2.0)
        elif reg_loss_type == 'l1':
            self.reg_loss_fn = nn.L1Loss()
        elif reg_loss_type == 'mse':
            self.reg_loss_fn = nn.MSELoss()
        elif reg_loss_type == 'smooth_l1':
            self.reg_loss_fn = nn.SmoothL1Loss(beta=1.0)
        else:
            raise ValueError(f"Unsupported regression loss: {reg_loss_type}")
        
        # Segmentation loss
        self.seg_loss_fn = DiceLoss()
    
    def forward(self, has_motor_pred, has_motor_true, motor_loc_pred, motor_loc_true,
                heatmap_pred=None, heatmap_true=None):
        """
        Forward pass for combined loss.
        
        Args:
            has_motor_pred: Predicted probability of motor presence
            has_motor_true: Ground truth of motor presence
            motor_loc_pred: Predicted motor location
            motor_loc_true: Ground truth motor location
            heatmap_pred: Predicted heatmap (optional)
            heatmap_true: Ground truth heatmap (optional)
        
        Returns:
            tuple: (total_loss, cls_loss, reg_loss, seg_loss)
        """
        # Classification loss
        cls_loss = self.cls_loss_fn(has_motor_pred, has_motor_true)
        
        # Regression loss (only for samples with motors)
        reg_loss = torch.tensor(0.0, device=has_motor_pred.device)
        if self.reg_apply_to_positive and has_motor_true.sum() > 0:
            reg_loss = self.reg_loss_fn(motor_loc_pred, motor_loc_true, has_motor_true)
        elif not self.reg_apply_to_positive:
            reg_loss = self.reg_loss_fn(motor_loc_pred, motor_loc_true)
        
        # Segmentation loss (if applicable)
        seg_loss = torch.tensor(0.0, device=has_motor_pred.device)
        if heatmap_pred is not None and heatmap_true is not None:
            seg_loss = self.seg_loss_fn(heatmap_pred, heatmap_true)
        
        # Combined loss
        total_loss = (self.cls_weight * cls_loss + 
                      self.reg_weight * reg_loss + 
                      self.seg_weight * seg_loss)
        
        return total_loss, cls_loss, reg_loss, seg_loss

class AdaptiveWingLoss(nn.Module):
    """
    Adaptive Wing Loss for more accurate regression.
    Provides stronger gradients for small errors and robust behavior for outliers.
    
    Reference: Wang et al., "Adaptive Wing Loss for Robust Face Alignment via Heatmap Regression", 2019
    """
    
    def __init__(self, alpha=2.1, omega=14, epsilon=1, theta=0.5):
        super(AdaptiveWingLoss, self).__init__()
        self.alpha = alpha
        self.omega = omega
        self.epsilon = epsilon
        self.theta = theta
    
    def forward(self, pred, target, has_motor=None):
        """
        Args:
            pred: Predicted coordinates
            target: Ground truth coordinates
            has_motor: Binary tensor indicating which samples have motors (optional)
        """
        # If has_motor is provided, only compute loss for samples with motors
        if has_motor is not None:
            mask = has_motor.bool()
            if mask.sum() == 0:  # No motors in batch
                return torch.tensor(0.0, device=pred.device)
            
            pred = pred[mask]
            target = target[mask]
        
        # Calculate the absolute error
        delta = torch.abs(target - pred)
        
        # Constants used in AWing
        A = self.omega * (1 / (1 + torch.pow(self.theta / self.epsilon, self.alpha - target))) * \
            (self.alpha - target) * (torch.pow(self.theta / self.epsilon, self.alpha - target - 1)) * (1 / self.epsilon)
        
        C = self.theta * A - self.omega * torch.log(1 + torch.pow(self.theta / self.epsilon, self.alpha - target))
        
        # Calculate loss with the AWing formula
        losses = torch.where(
            delta < self.theta,
            self.omega * torch.log(1 + torch.pow(delta / self.epsilon, self.alpha - target)),
            A * delta - C
        )
        
        return losses.mean()