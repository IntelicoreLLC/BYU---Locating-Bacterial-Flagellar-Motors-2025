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
    """Dataset for loading tomogram data with motor locations."""
    
    def __init__(self, root_dir, label_file=None, transform=None, is_test=False):
        """
        Args:
            root_dir (str): Directory with all the tomogram .mrc files
            label_file (str): Path to CSV file with motor locations
            transform (callable, optional): Optional transform to be applied on a sample
            is_test (bool): Whether this is a test dataset (no labels)
        """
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
    """
    Visualize multiple slices of a tomogram with optional motor location marker.
    
    Args:
        tomogram (np.ndarray): 3D tomogram data
        motor_loc (tuple, optional): Motor location as (x, y, z)
        num_slices (int): Number of slices to display
        figsize (tuple): Figure size
    """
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
    """
    Compute F2 score for the competition metric.
    
    Args:
        y_true (np.ndarray): Ground truth locations, shape (N, 3)
        y_pred (np.ndarray): Predicted locations, shape (N, 3)
        threshold (float): Distance threshold for true positive
    
    Returns:
        float: F2 score
    """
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
    """
    Preprocess tomogram data.
    
    Args:
        tomogram (np.ndarray): 3D tomogram data
        normalize (bool): Whether to normalize intensity values
        denoise (bool): Whether to apply Gaussian filtering
        sigma (float): Sigma for Gaussian filter
    
    Returns:
        np.ndarray: Preprocessed tomogram
    """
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

# Example usage
def explore_dataset(dataset, num_samples=3):
    """
    Explore a few samples from the dataset.
    
    Args:
        dataset: TomogramDataset instance
        num_samples: Number of samples to visualize
    """
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        tomo_id = sample['tomo_id']
        data = sample['data']
        
        print(f"Tomogram ID: {tomo_id}")
        print(f"Shape: {data.shape}")
        print(f"Value range: [{data.min():.4f}, {data.max():.4f}]")
        
        motor_loc = None
        if 'has_motor' in sample:
            has_motor = sample['has_motor']
            motor_loc = sample['motor_loc'] if has_motor else None
            print(f"Has motor: {has_motor}")
            if has_motor:
                print(f"Motor location: {motor_loc}")
        
        fig = visualize_tomogram_slices(data, motor_loc)
        plt.show()
        print("-" * 50)

# Example data loading
def load_and_prepare_data(data_dir, label_file, test_size=0.2, random_state=42):
    """
    Load and prepare data for training.
    
    Args:
        data_dir: Directory containing tomogram .mrc files
        label_file: Path to CSV file with motor locations
        test_size: Fraction of data to use for validation
        random_state: Random seed for reproducibility
    
    Returns:
        train_dataset, val_dataset: Datasets for training and validation
    """
    # Create full dataset
    full_dataset = TomogramDataset(data_dir, label_file)
    
    # Split into train and validation
    train_indices, val_indices = train_test_split(
        range(len(full_dataset)), 
        test_size=test_size, 
        random_state=random_state
    )
    
    # Create subset datasets
    from torch.utils.data import Subset
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    return train_dataset, val_dataset