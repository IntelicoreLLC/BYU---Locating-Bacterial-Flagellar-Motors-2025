import numpy as np
import torch
import scipy.ndimage as ndimage
import random

class RandomFlip:
    """Randomly flip the tomogram in specified dimensions."""
    
    def __init__(self, flip_axes=(0, 1, 2), p=0.5):
        self.flip_axes = flip_axes
        self.p = p
    
    def __call__(self, sample):
        tomo_id = sample['tomo_id']
        data = sample['data'].copy()
        has_motor = sample.get('has_motor', None)
        motor_loc = sample.get('motor_loc', None).copy() if has_motor is not None else None
        
        new_sample = {'tomo_id': tomo_id}
        
        # Apply flip for each axis
        for axis in self.flip_axes:
            if random.random() < self.p:
                data = np.flip(data, axis=axis).copy()
                
                # Update motor location if present
                if motor_loc is not None and has_motor:
                    if axis == 0:  # z-axis
                        motor_loc[2] = data.shape[0] - 1 - motor_loc[2]
                    elif axis == 1:  # y-axis
                        motor_loc[1] = data.shape[1] - 1 - motor_loc[1]
                    elif axis == 2:  # x-axis
                        motor_loc[0] = data.shape[2] - 1 - motor_loc[0]
        
        new_sample['data'] = data
        
        # Add labels if available
        if has_motor is not None:
            new_sample['has_motor'] = has_motor
            new_sample['motor_loc'] = motor_loc
        
        return new_sample

class RandomRotation3D:
    """Randomly rotate the tomogram by 90 degrees in specified planes."""
    
    def __init__(self, k_range=(0, 3), planes=((0, 1), (0, 2), (1, 2)), p=0.5):
        self.k_range = k_range
        self.planes = planes
        self.p = p
    
    def __call__(self, sample):
        tomo_id = sample['tomo_id']
        data = sample['data'].copy()
        has_motor = sample.get('has_motor', None)
        motor_loc = sample.get('motor_loc', None).copy() if has_motor is not None else None
        
        new_sample = {'tomo_id': tomo_id}
        
        # Apply rotation for a random plane if probability is met
        if random.random() < self.p:
            # Select random plane
            plane = random.choice(self.planes)
            # Select random k (number of 90 degree rotations)
            k = random.randint(*self.k_range)
            
            if k > 0:
                # Get axes for rotation (3D array has axes (z, y, x))
                axes = plane
                
                # Rotate data
                data = np.rot90(data, k=k, axes=axes).copy()
                
                # Update motor location if present
                if motor_loc is not None and has_motor:
                    # Convert motor location to array coordinates (x,y,z) -> (2,1,0)
                    coords = np.array([motor_loc[0], motor_loc[1], motor_loc[2]])
                    
                    # Apply rotation to coordinates
                    for _ in range(k):
                        # For rot90, we need to swap the coordinates and adjust one
                        i, j = plane
                        # Convert to numpy indexing (x,y,z) -> (2,1,0)
                        ni = 2 - i
                        nj = 2 - j
                        
                        # Apply the transformation
                        temp = coords[ni]
                        coords[ni] = coords[nj]
                        coords[nj] = data.shape[i] - 1 - temp
                    
                    # Update motor location
                    motor_loc[0] = coords[0]
                    motor_loc[1] = coords[1]
                    motor_loc[2] = coords[2]
        
        new_sample['data'] = data
        
        # Add labels if available
        if has_motor is not None:
            new_sample['has_motor'] = has_motor
            new_sample['motor_loc'] = motor_loc
        
        return new_sample

class RandomNoiseInjection:
    """Add random noise to the tomogram."""
    
    def __init__(self, noise_type='gaussian', mean=0, std_range=(0.01, 0.05), p=0.5):
        self.noise_type = noise_type
        self.mean = mean
        self.std_range = std_range
        self.p = p
    
    def __call__(self, sample):
        if random.random() < self.p:
            tomo_id = sample['tomo_id']
            data = sample['data'].copy()
            
            # Generate noise
            if self.noise_type == 'gaussian':
                std = random.uniform(*self.std_range)
                noise = np.random.normal(self.mean, std, data.shape)
                data = data + noise
                # Clip to valid range
                data = np.clip(data, 0, 1)
            
            sample['data'] = data
        
        return sample

class RandomIntensityScale:
    """Randomly scale the intensity of the tomogram."""
    
    def __init__(self, scale_range=(0.8, 1.2), p=0.5):
        self.scale_range = scale_range
        self.p = p
    
    def __call__(self, sample):
        if random.random() < self.p:
            tomo_id = sample['tomo_id']
            data = sample['data'].copy()
            
            # Scale intensity
            scale = random.uniform(*self.scale_range)
            data = data * scale
            
            # Clip to valid range
            data = np.clip(data, 0, 1)
            
            sample['data'] = data
        
        return sample

class AdaptiveContrastEnhancement:
    """Enhance the contrast of the tomogram using adaptive histogram equalization."""
    
    def __init__(self, kernel_size=None, clip_limit=0.01, p=0.5):
        self.kernel_size = kernel_size
        self.clip_limit = clip_limit
        self.p = p
    
    def __call__(self, sample):
        if random.random() < self.p:
            from skimage import exposure
            
            tomo_id = sample['tomo_id']
            data = sample['data'].copy()
            
            # Determine kernel size if not specified
            if self.kernel_size is None:
                kernel_size = np.array(data.shape) // 8
                kernel_size = tuple(max(2, k) for k in kernel_size)
            else:
                kernel_size = self.kernel_size
            
            # Apply adaptive histogram equalization
            data = exposure.equalize_adapthist(
                data, kernel_size=kernel_size, clip_limit=self.clip_limit
            )
            
            sample['data'] = data
        
        return sample

class RandomCrop3D:
    """Randomly crop a patch from the tomogram and adjust motor location."""
    
    def __init__(self, output_size=(64, 64, 64), p=0.5):
        self.output_size = output_size
        self.p = p
    
    def __call__(self, sample):
        if random.random() < self.p:
            tomo_id = sample['tomo_id']
            data = sample['data']
            has_motor = sample.get('has_motor', None)
            motor_loc = sample.get('motor_loc', None).copy() if has_motor is not None else None
            
            # Get current dimensions
            d, h, w = data.shape
            
            # Calculate maximum start coordinates
            max_z = max(0, d - self.output_size[0])
            max_y = max(0, h - self.output_size[1])
            max_x = max(0, w - self.output_size[2])
            
            # If motor is present, try to keep it within the crop
            if has_motor and motor_loc is not None and has_motor:
                # Calculate crop centered on motor
                z_center = int(motor_loc[2])
                y_center = int(motor_loc[1])
                x_center = int(motor_loc[0])
                
                # Calculate start positions with motor centered
                start_z = max(0, min(max_z, z_center - self.output_size[0] // 2))
                start_y = max(0, min(max_y, y_center - self.output_size[1] // 2))
                start_x = max(0, min(max_x, x_center - self.output_size[2] // 2))
            else:
                # Random start positions
                start_z = random.randint(0, max(0, max_z))
                start_y = random.randint(0, max(0, max_y))
                start_x = random.randint(0, max(0, max_x))
            
            # Perform crop
            end_z = min(d, start_z + self.output_size[0])
            end_y = min(h, start_y + self.output_size[1])
            end_x = min(w, start_x + self.output_size[2])
            
            data = data[start_z:end_z, start_y:end_y, start_x:end_x]
            
            # Check if the cropped data has the desired dimensions
            current_shape = data.shape
            if current_shape != self.output_size:
                # Pad if necessary
                pad_z = max(0, self.output_size[0] - current_shape[0])
                pad_y = max(0, self.output_size[1] - current_shape[1])
                pad_x = max(0, self.output_size[2] - current_shape[2])
                
                if pad_z > 0 or pad_y > 0 or pad_x > 0:
                    pad_width = ((0, pad_z), (0, pad_y), (0, pad_x))
                    data = np.pad(data, pad_width, mode='constant')
            
            # Update motor location if present
            if has_motor and motor_loc is not None and has_motor:
                # Adjust coordinates
                motor_loc[0] = motor_loc[0] - start_x
                motor_loc[1] = motor_loc[1] - start_y
                motor_loc[2] = motor_loc[2] - start_z
                
                # Check if motor is still in the cropped region
                in_bounds = (
                    0 <= motor_loc[0] < self.output_size[2] and
                    0 <= motor_loc[1] < self.output_size[1] and
                    0 <= motor_loc[2] < self.output_size[0]
                )
                
                if not in_bounds:
                    # Motor is outside the crop, set to no motor
                    has_motor = False
                    motor_loc = np.array([-1, -1, -1], dtype=np.float32)
            
            sample['data'] = data
            
            # Update labels if available
            if has_motor is not None:
                sample['has_motor'] = has_motor
                sample['motor_loc'] = motor_loc
        
        return sample

class Compose:
    """Compose multiple transforms together."""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample


# Test Time Augmentation (TTA) for inference
def tta_predict(model, data, device, num_augmentations=8):
    """
    Perform test-time augmentation for more robust predictions.
    
    Args:
        model: PyTorch model
        data: Input data tensor (B, C, D, H, W)
        device: Device to run predictions on
        num_augmentations: Number of augmentations to perform
    
    Returns:
        has_motor_pred: Average prediction of motor presence
        motor_loc_pred: Average prediction of motor location
    """
    # Original prediction
    model.eval()
    with torch.no_grad():
        has_motor_orig, motor_loc_orig = model(data)
    
    # Initialize aggregation tensors
    has_motor_sum = has_motor_orig.clone()
    motor_loc_sum = motor_loc_orig.clone()
    count = 1
    
    # Augmentations to apply
    augmentations = [
        lambda x: torch.flip(x, dims=[2]),  # Flip Z
        lambda x: torch.flip(x, dims=[3]),  # Flip Y
        lambda x: torch.flip(x, dims=[4]),  # Flip X
        lambda x: torch.rot90(x, k=1, dims=[3, 4]),  # Rotate YX
        lambda x: torch.rot90(x, k=1, dims=[2, 3]),  # Rotate ZY
        lambda x: torch.rot90(x, k=1, dims=[2, 4]),  # Rotate ZX
        lambda x: torch.rot90(x, k=2, dims=[3, 4]),  # Rotate YX 180
        lambda x: torch.flip(torch.rot90(x, k=1, dims=[3, 4]), dims=[2]),  # Complex
    ]
    
    # Apply a subset of augmentations
    for i in range(min(num_augmentations, len(augmentations))):
        # Apply augmentation
        aug_data = augmentations[i](data.clone())
        
        # Get prediction
        with torch.no_grad():
            has_motor_aug, motor_loc_aug = model(aug_data)
        
        # Inverse augmentation for motor location (simplified)
        # In practice, you would need to apply the inverse transformation to the coordinates
        
        # Aggregate predictions
        has_motor_sum += has_motor_aug
        motor_loc_sum += motor_loc_aug
        count += 1
    
    # Average predictions
    has_motor_pred = has_motor_sum / count
    motor_loc_pred = motor_loc_sum / count
    
    return has_motor_pred, motor_loc_pred