import numpy as np
import pandas as pd
import mrcfile
import torch
from torch.utils.data import Dataset
from pathlib import Path
import logging
import traceback
from scipy import ndimage
import random
from tqdm import tqdm

logger = logging.getLogger(__name__)

class RobustTomogramDataset(Dataset):
    """
    A robust dataset for loading and preprocessing tomogram data with error handling.
    
    Features:
    - Error resilience with fallback options
    - Data validation and filtering
    - Progress tracking during initialization
    - Metadata caching for faster reloading
    - Dynamic augmentation pipeline
    """
    
    def __init__(self, root_dir, label_file=None, transform=None, is_test=False, 
                 precompute=False, cache_dir=None, filter_invalid=True,
                 verbose=True):
        """
        Initialize the dataset.
        
        Args:
            root_dir (str): Directory with all the tomogram .mrc files
            label_file (str, optional): Path to CSV file with motor locations
            transform (callable, optional): Transform to apply to samples
            is_test (bool): Whether this is a test dataset without labels
            precompute (bool): Whether to precompute and cache data
            cache_dir (str, optional): Directory for caching preprocessed data
            filter_invalid (bool): Whether to filter out invalid tomograms
            verbose (bool): Whether to print progress information
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.is_test = is_test
        self.precompute = precompute
        self.filter_invalid = filter_invalid
        self.verbose = verbose
        
        # Set cache directory
        if cache_dir is not None:
            self.cache_dir = Path(cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.cache_dir = None
        
        # Get list of all tomogram files
        self.tomo_files = list(self.root_dir.glob("*.mrc"))
        
        if not self.tomo_files:
            raise FileNotFoundError(f"No .mrc files found in {self.root_dir}")
        
        self.tomo_ids = [f.stem for f in self.tomo_files]
        
        if verbose:
            logger.info(f"Found {len(self.tomo_files)} tomogram files")
        
        # Load motor locations from CSV if available
        self.labels = None
        self.label_dict = {}
        
        if not is_test and label_file is not None:
            try:
                self.labels = pd.read_csv(label_file)
                # Convert tomo_id to string to match file names
                self.labels['tomo_id'] = self.labels['tomo_id'].astype(str)
                
                # Create a dictionary for quick lookup
                self.label_dict = {
                    row['tomo_id']: (
                        row['Motor axis 0'], 
                        row['Motor axis 1'], 
                        row['Motor axis 2']
                    ) 
                    for _, row in self.labels.iterrows()
                }
                
                if verbose:
                    logger.info(f"Loaded {len(self.label_dict)} motor locations from {label_file}")
            except Exception as e:
                logger.error(f"Error loading label file: {e}")
                if not is_test:
                    raise
        
        # Filter invalid tomograms if specified
        if filter_invalid and not is_test:
            self._filter_invalid_tomograms()
        
        # Precompute and cache data if specified
        self.cached_data = {}
        if precompute:
            self._precompute_data()
    
    def _filter_invalid_tomograms(self):
        """Filter out tomograms with invalid or missing labels."""
        valid_tomo_files = []
        valid_tomo_ids = []
        
        if self.verbose:
            logger.info("Filtering invalid tomograms...")
            iterable = tqdm(zip(self.tomo_files, self.tomo_ids), total=len(self.tomo_files))
        else:
            iterable = zip(self.tomo_files, self.tomo_ids)
        
        for tomo_file, tomo_id in iterable:
            # Check if tomogram has valid label
            has_valid_label = tomo_id in self.label_dict
            
            # Try to open the tomogram file
            try:
                with mrcfile.open(tomo_file) as mrc:
                    # Check if tomogram has valid dimensions
                    if len(mrc.data.shape) != 3:
                        if self.verbose:
                            logger.warning(f"Skipping {tomo_id}: invalid dimensions {mrc.data.shape}")
                        continue
                    
                    # Check if tomogram has valid values
                    if np.isnan(mrc.data).any() or np.isinf(mrc.data).any():
                        if self.verbose:
                            logger.warning(f"Skipping {tomo_id}: contains NaN or Inf values")
                        continue
                    
                    # Check if tomogram has zero variance
                    if np.var(mrc.data) < 1e-6:
                        if self.verbose:
                            logger.warning(f"Skipping {tomo_id}: zero variance")
                        continue
                    
                    # All checks passed, keep the tomogram
                    valid_tomo_files.append(tomo_file)
                    valid_tomo_ids.append(tomo_id)
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Skipping {tomo_id}: {str(e)}")
        
        # Update dataset with valid tomograms
        self.tomo_files = valid_tomo_files
        self.tomo_ids = valid_tomo_ids
        
        if self.verbose:
            logger.info(f"Kept {len(self.tomo_files)} valid tomograms after filtering")
    
    def _precompute_data(self):
        """Precompute and cache all tomogram data."""
        if self.verbose:
            logger.info("Precomputing and caching tomogram data...")
            iterable = tqdm(zip(self.tomo_files, self.tomo_ids), total=len(self.tomo_files))
        else:
            iterable = zip(self.tomo_files, self.tomo_ids)
        
        for tomo_file, tomo_id in iterable:
            try:
                # Load tomogram
                with mrcfile.open(tomo_file) as mrc:
                    # Convert to numpy array and normalize to [0, 1]
                    data = mrc.data.astype(np.float32)
                    data = (data - data.min()) / (data.max() - data.min() + 1e-8)
                
                # Cache the data
                self.cached_data[tomo_id] = data
                
                # Save to cache directory if specified
                if self.cache_dir is not None:
                    cache_file = self.cache_dir / f"{tomo_id}.npy"
                    np.save(cache_file, data)
            except Exception as e:
                logger.error(f"Error precomputing {tomo_id}: {e}")
                # Use empty data as fallback
                self.cached_data[tomo_id] = np.zeros((1, 1, 1), dtype=np.float32)
    
    def __len__(self):
        return len(self.tomo_files)
    
    def __getitem__(self, idx):
        tomo_path = self.tomo_files[idx]
        tomo_id = self.tomo_ids[idx]
        
        try:
            # Check if data is already cached
            if tomo_id in self.cached_data:
                data = self.cached_data[tomo_id]
            elif self.cache_dir is not None:
                # Try to load from cache directory
                cache_file = self.cache_dir / f"{tomo_id}.npy"
                if cache_file.exists():
                    data = np.load(cache_file)
                else:
                    # Load from MRC file
                    with mrcfile.open(tomo_path) as mrc:
                        data = mrc.data.astype(np.float32)
                        data = (data - data.min()) / (data.max() - data.min() + 1e-8)
            else:
                # Load from MRC file
                with mrcfile.open(tomo_path) as mrc:
                    data = mrc.data.astype(np.float32)
                    data = (data - data.min()) / (data.max() - data.min() + 1e-8)
        except Exception as e:
            logger.error(f"Error loading {tomo_id}: {e}\n{traceback.format_exc()}")
            # Use empty data as fallback
            data = np.zeros((64, 64, 64), dtype=np.float32)
        
        # Create sample dictionary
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
        
        # Apply transform if specified
        if self.transform:
            sample = self.transform(sample)
        
        return sample

def create_gaussian_target(size, coords, sigma=2.0):
    """
    Create a 3D Gaussian heatmap centered at the given coordinates.
    
    Args:
        size (tuple): Shape of the target volume (D, H, W)
        coords (tuple): Center coordinates (x, y, z)
        sigma (float): Standard deviation of the Gaussian
    
    Returns:
        np.ndarray: Gaussian heatmap
    """
    z, y, x = np.ogrid[:size[0], :size[1], :size[2]]
    
    # Convert coords from (x, y, z) to (z, y, x) for numpy indexing
    center_x, center_y, center_z = coords
    
    # Create Gaussian
    g = np.exp(-(((x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2) / (2 * sigma ** 2)))
    
    # Normalize to [0, 1]
    g = g / g.max()
    
    return g

class ResizeWithMotorCoordinates:
    """
    Resize tomogram to a fixed size and update motor coordinates.
    
    Also creates a Gaussian heatmap for the motor location.
    """
    
    def __init__(self, output_size=(64, 64, 64), sigma=2.0):
        self.output_size = output_size
        self.sigma = sigma
    
    def __call__(self, sample):
        tomo_id = sample['tomo_id']
        data = sample['data']
        has_motor = sample.get('has_motor', None)
        motor_loc = sample.get('motor_loc', None).copy() if has_motor is not None else None
        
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
        if has_motor is not None:
            new_sample['has_motor'] = has_motor
            
            if has_motor:
                # Scale motor location to match new dimensions
                new_motor_loc = np.array([
                    motor_loc[0] * factors[2],  # x
                    motor_loc[1] * factors[1],  # y
                    motor_loc[2] * factors[0]   # z
                ])
                new_sample['motor_loc'] = new_motor_loc
                
                # Create Gaussian heatmap
                heatmap = create_gaussian_target(self.output_size, new_motor_loc, sigma=self.sigma)
                new_sample['heatmap'] = heatmap
            else:
                # No motor
                new_sample['motor_loc'] = np.array([-1, -1, -1], dtype=np.float32)
                new_sample['heatmap'] = np.zeros(self.output_size, dtype=np.float32)
        
        return new_sample

class ToTensor:
    """Convert numpy arrays to PyTorch tensors."""
    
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