# Setup script for competition submission
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import mrcfile
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm

# Set up argument parser
parser = argparse.ArgumentParser(description='Setup for Flagellar Motor Detection Competition')
parser.add_argument('--train', action='store_true', help='Train model before submission')
parser.add_argument('--model_path', type=str, default=None, help='Path to pre-trained model')
parser.add_argument('--output_dir', type=str, default='./', help='Output directory for submission')
args = parser.parse_args()

# Create output directory
output_dir = Path(args.output_dir)
output_dir.mkdir(parents=True, exist_ok=True)

# Define required files
required_files = [
    'data_pipeline.py',
    'model_architecture.py',
    'training_pipeline.py',
    'main.py',
    'inference.py',
    'submission.py'
]

# Create data_pipeline.py
data_pipeline_code = """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import mrcfile
import seaborn as sns
from tqdm.notebook import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import os

# Constants
ANGSTROM_THRESHOLD = 1000  # Threshold for true positive in Angstroms

class TomogramDataset(Dataset):
    \"\"\"Dataset for loading tomogram data with motor locations.\"\"\"
    
    def __init__(self, root_dir, label_file=None, transform=None, is_test=False):
        \"\"\"
        Args:
            root_dir (str): Directory with all the tomogram .mrc files
            label_file (str): Path to CSV file with motor locations
            transform (callable, optional): Optional transform to be applied on a sample
            is_test (bool): Whether this is a test dataset (no labels)
        \"\"\"
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_test = is_test
        
        # Get list of all tomogram files
        self.tomo_files = list(self.root_dir.glob("*.mrc"))
        self.tomo_ids = [f.stem for f in self.tomo_files]
        
        self.labels = None
        if not is_test and label_file is not None:
            # Load motor locations from CSV
            self.labels = pd.read_csv(label_file)
            # Convert tomo_id to string to match file names
            self.labels['tomo_id'] = self.labels['tomo_id'].astype(str)
            # Create a dictionary for quick lookup
            self.label_dict = {row['tomo_id']: (row['Motor axis 0'], 
                                               row['Motor axis 1'], 
                                               row['Motor axis 2']) 
                              for _, row in self.labels.iterrows()}
    
    def __len__(self):
        return len(self.tomo_files)
    
    def __getitem__(self, idx):
        tomo_path = self.tomo_files[idx]
        tomo_id = self.tomo_ids[idx]
        
        # Load tomogram
        with mrcfile.open(tomo_path) as mrc:
            # Convert to numpy array and normalize to [0, 1]
            data = mrc.data.astype(np.float32)
            data = (data - data.min()) / (data.max() - data.min() + 1e-8)
        
        sample = {'tomo_id': tomo_id, 'data': data}
        
        # Add labels if available
        if not self.is_test and self.labels is not None:
            if tomo_id in self.label_dict:
                motor_loc = np.array(self.label_dict[tomo_id], dtype=np.float32)
                # Check if no motor (-1, -1, -1)
                has_motor = not np.all(motor_loc == -1)
                sample['has_motor'] = has_motor
                sample['motor_loc'] = motor_loc
            else:
                # No motor found in labels
                sample['has_motor'] = False
                sample['motor_loc'] = np.array([-1, -1, -1], dtype=np.float32)
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample

def visualize_tomogram_slices(tomogram, motor_loc=None, num_slices=5, figsize=(15, 10)):
    \"\"\"
    Visualize multiple slices of a tomogram with optional motor location marker.
    
    Args:
        tomogram (np.ndarray): 3D tomogram data
        motor_loc (tuple, optional): Motor location as (x, y, z)
        num_slices (int): Number of slices to display
        figsize (tuple): Figure size
    \"\"\"
    has_motor = motor_loc is not None and not np.all(np.array(motor_loc) == -1)
    
    fig, axes = plt.subplots(1, num_slices, figsize=figsize)
    
    depth, height, width = tomogram.shape
    
    # Choose slices evenly spaced or centered around motor if present
    if has_motor:
        motor_z = int(motor_loc[2])
        start_slice = max(0, motor_z - (num_slices // 2))
        end_slice = min(depth, motor_z + (num_slices // 2) + 1)
        
        # Adjust if we're at the boundaries
        if start_slice == 0:
            end_slice = min(num_slices, depth)
        if end_slice == depth:
            start_slice = max(0, depth - num_slices)
            
        slices = np.linspace(start_slice, end_slice - 1, num_slices).astype(int)
    else:
        slices = np.linspace(0, depth - 1, num_slices).astype(int)
    
    for i, slice_idx in enumerate(slices):
        ax = axes[i] if num_slices > 1 else axes
        im = ax.imshow(tomogram[slice_idx], cmap='gray')
        ax.set_title(f'Slice {slice_idx}')
        
        # Mark motor location if it's on this slice
        if has_motor and abs(slice_idx - motor_loc[2]) < 5:  # Within 5 slices
            motor_x, motor_y = motor_loc[0], motor_loc[1]
            if 0 <= motor_x < width and 0 <= motor_y < height:
                ax.plot(motor_x, motor_y, 'r+', markersize=10)
                ax.set_title(f'Slice {slice_idx} (Motor)')
    
    plt.tight_layout()
    return fig

def compute_f2_score(y_true, y_pred, threshold=ANGSTROM_THRESHOLD):
    \"\"\"
    Compute F2 score for the competition metric.
    
    Args:
        y_true (np.ndarray): Ground truth locations, shape (N, 3)
        y_pred (np.ndarray): Predicted locations, shape (N, 3)
        threshold (float): Distance threshold for true positive
    
    Returns:
        float: F2 score
    \"\"\"
    beta = 2
    
    TP = FP = FN = 0
    
    for i in range(len(y_true)):
        true_loc = y_true[i]
        pred_loc = y_pred[i]
        
        # Check if ground truth has no motor (-1, -1, -1)
        true_has_motor = not np.all(true_loc == -1)
        # Check if prediction has no motor (-1, -1, -1)
        pred_has_motor = not np.all(pred_loc == -1)
        
        if true_has_motor and pred_has_motor:
            # Calculate Euclidean distance
            distance = np.sqrt(np.sum((true_loc - pred_loc) ** 2))
            if distance <= threshold:
                TP += 1
            else:
                FN += 1  # Predicted a motor but too far from true location
        elif true_has_motor and not pred_has_motor:
            FN += 1  # Missed a motor
        elif not true_has_motor and pred_has_motor:
            FP += 1  # False motor prediction
        # else: true negative, not counted in F-score
    
    # Calculate F2 score
    if TP == 0:
        return 0.0
    
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    
    f2 = ((1 + beta**2) * precision * recall) / ((beta**2 * precision) + recall) if ((beta**2 * precision) + recall) > 0 else 0
    
    return f2

def preprocess_tomogram(tomogram, normalize=True, denoise=False, sigma=1.0):
    \"\"\"
    Preprocess tomogram data.
    
    Args:
        tomogram (np.ndarray): 3D tomogram data
        normalize (bool): Whether to normalize intensity values
        denoise (bool): Whether to apply Gaussian filtering
        sigma (float): Sigma for Gaussian filter
    
    Returns:
        np.ndarray: Preprocessed tomogram
    \"\"\"
    # Make a copy to avoid modifying the original
    processed = tomogram.copy()
    
    # Normalize to [0, 1] range
    if normalize:
        processed = (processed - processed.min()) / (processed.max() - processed.min() + 1e-8)
    
    # Apply Gaussian filtering for denoising
    if denoise:
        from scipy.ndimage import gaussian_filter
        processed = gaussian_filter(processed, sigma=sigma)
    
    return processed
"""

# Create model_architecture.py
model_architecture_code = """
import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv3DBlock(nn.Module):
    \"\"\"Basic 3D convolution block with batch normalization and activation.\"\"\"
    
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
    \"\"\"
    3D CNN for detecting flagellar motors in tomograms.
    Outputs both binary classification (motor present) and 3D coordinates.
    \"\"\"
    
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
        \"\"\"
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, D, H, W)
            
        Returns:
            has_motor: Probability of motor presence
            motor_loc: Predicted 3D coordinates
        \"\"\"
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
    \"\"\"
    3D U-Net architecture for motor detection with skip connections.
    \"\"\"
    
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
        \"\"\"
        Forward pass through the U-Net.
        
        Args:
            x: Input tensor of shape (batch_size, 1, D, H, W)
            
        Returns:
            has_motor: Probability of motor presence
            motor_loc: Predicted 3D coordinates
        \"\"\"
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
    \"\"\"
    Weighted binary cross entropy loss for imbalanced datasets.
    Puts more weight on positive samples.
    
    Args:
        pred: Predicted probabilities
        target: Ground truth (0 or 1)
        weight_pos: Weight for positive samples
    \"\"\"
    loss = - (weight_pos * target * torch.log(pred + 1e-8) + 
              (1 - target) * torch.log(1 - pred + 1e-8))
    return loss.mean()

def motor_detection_loss(has_motor_pred, has_motor_true, 
                         motor_loc_pred, motor_loc_true, 
                         cls_weight=1.0, reg_weight=1.0):
    \"\"\"
    Combined loss function for motor detection.
    
    Args:
        has_motor_pred: Predicted probability of motor presence
        has_motor_true: Ground truth of motor presence (0 or 1)
        motor_loc_pred: Predicted motor location
        motor_loc_true: Ground truth motor location
        cls_weight: Weight for classification loss
        reg_weight: Weight for regression loss
    \"\"\"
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
    \"\"\"Dice loss for segmentation tasks.\"\"\"
    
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
    \"\"\"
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
    \"\"\"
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
"""

# Create training_pipeline.py
training_pipeline_code = """
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
import time
import os
from pathlib import Path

def create_gaussian_target(size, coords, sigma=2.0):
    \"\"\"
    Create a 3D Gaussian heatmap centered at the given coordinates.
    
    Args:
        size (tuple): Shape of the target volume (D, H, W)
        coords (tuple): Center coordinates (x, y, z)
        sigma (float): Standard deviation of the Gaussian
    
    Returns:
        np.ndarray: Gaussian heatmap
    \"\"\"
    z, y, x = np.ogrid[:size[0], :size[1], :size[2]]
    
    # Convert coords from (x, y, z) to (z, y, x) for numpy indexing
    center_x, center_y, center_z = coords
    
    # Create Gaussian
    g = np.exp(-(((x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2) / (2 * sigma ** 2)))
    
    # Normalize to [0, 1]
    g = g / g.max()
    
    return g

class ResizeAndNormalize:
    \"\"\"
    Resize tomogram to a fixed size and normalize values.
    \"\"\"
    
    def __init__(self, output_size=(64, 64, 64)):
        self.output_size = output_size
    
    def __call__(self, sample):
        import scipy.ndimage as ndimage
        
        tomo_id = sample['tomo_id']
        data = sample['data']
        
        # Get current dimensions
        d, h, w = data.shape
        
        # Calculate resize factors
        factors = (self.output_size[0] / d, 
                   self.output_size[1] / h, 
                   self.output_size[2] / w)
        
        # Resize tomogram
        resized_data = ndimage.zoom(data, factors, order=1)
        
        # Create a new sample with the resized data
        new_sample = {'tomo_id': tomo_id, 'data': resized_data}
        
        # Add labels if available
        if 'has_motor' in sample:
            new_sample['has_motor'] = sample['has_motor']
            
            if sample['has_motor']:
                # Scale motor location to match new dimensions
                orig_motor_loc = sample['motor_loc']
                new_motor_loc = np.array([
                    orig_motor_loc[0] * factors[2],  # x
                    orig_motor_loc[1] * factors[1],  # y
                    orig_motor_loc[2] * factors[0]   # z
                ])
                new_sample['motor_loc'] = new_motor_loc
                
                # Create Gaussian heatmap
                heatmap = create_gaussian_target(self.output_size, new_motor_loc)
                new_sample['heatmap'] = heatmap
            else:
                # No motor
                new_sample['motor_loc'] = np.array([-1, -1, -1], dtype=np.float32)
                new_sample['heatmap'] = np.zeros(self.output_size, dtype=np.float32)
        
        return new_sample

class ToTensor:
    \"\"\"Convert numpy arrays to PyTorch tensors.\"\"\"
    
    def __call__(self, sample):
        tomo_id = sample['tomo_id']
        data = torch.from_numpy(sample['data']).float()
        
        # Create new sample with tensor data
        new_sample = {'tomo_id': tomo_id, 'data': data}
        
        # Add labels if available
        if 'has_motor' in sample:
            new_sample['has_motor'] = torch.tensor(float(sample['has_motor']))
            new_sample['motor_loc'] = torch.from_numpy(sample['motor_loc']).float()
            
            if 'heatmap' in sample:
                new_sample['heatmap'] = torch.from_numpy(sample['heatmap']).float()
        
        return new_sample

def train_model(model, train_loader, val_loader, criterion, optimizer, 
                device, num_epochs=10, save_dir='models', 
                save_best=True, scheduler=None, early_stopping_patience=5):
    \"\"\"
    Train the motor detection model.
    
    Args:
        model: PyTorch model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run training on
        num_epochs: Number of training epochs
        save_dir: Directory to save model checkpoints
        save_best: Whether to save only the best model
        scheduler: Learning rate scheduler
        early_stopping_patience: Number of epochs to wait for improvement before stopping
    
    Returns:
        dict: Training history
    \"\"\"
    # Create directory for model checkpoints
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize variables
    best_f2 = 0.0
    epochs_without_improvement = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'train_cls_loss': [], 'val_cls_loss': [],
        'train_reg_loss': [], 'val_reg_loss': [],
        'train_f2': [], 'val_f2': []
    }
    
    # Check if model outputs heatmap (3 outputs) or not (2 outputs)
    outputs_heatmap = hasattr(model, 'final')
    
    # Training loop
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_cls_loss = 0.0
        train_reg_loss = 0.0
        train_preds = []
        train_targets = []
        
        # Create progress bar
        train_pbar = tqdm(train_loader, desc=f'Training epoch {epoch+1}')
        
        for batch in train_pbar:
            # Move data to device
            data = batch['data'].to(device)
            has_motor = batch['has_motor'].to(device)
            motor_loc = batch['motor_loc'].to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            if outputs_heatmap:
                heatmap = batch['heatmap'].unsqueeze(1).to(device)  # Add channel dimension
                has_motor_pred, motor_loc_pred, heatmap_pred = model(data)
                loss, cls_loss, reg_loss, _ = combined_detection_segmentation_loss(
                    has_motor_pred, has_motor, 
                    motor_loc_pred, motor_loc, 
                    heatmap_pred, heatmap
                )
            else:
                has_motor_pred, motor_loc_pred = model(data)
                loss, cls_loss, reg_loss = motor_detection_loss(
                    has_motor_pred, has_motor,