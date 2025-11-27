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

class ResizeAndNormalize:
    """
    Resize tomogram to a fixed size and normalize values.
    """
    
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

def train_model(model, train_loader, val_loader, criterion, optimizer, 
                device, num_epochs=10, save_dir='models', 
                save_best=True, scheduler=None, early_stopping_patience=5):
    """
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
    """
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
                    motor_loc_pred, motor_loc
                )
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Update metrics
            train_loss += loss.item() * data.size(0)
            train_cls_loss += cls_loss.item() * data.size(0)
            train_reg_loss += reg_loss.item() * data.size(0)
            
            # Store predictions and targets for F2 score
            has_motor_np = has_motor.cpu().numpy()
            has_motor_pred_np = (has_motor_pred.cpu().detach().numpy() > 0.5).astype(float)
            motor_loc_np = motor_loc.cpu().numpy()
            motor_loc_pred_np = motor_loc_pred.cpu().detach().numpy()
            
            # Convert to format for F2 score
            for i in range(len(has_motor_np)):
                if has_motor_np[i] > 0.5:
                    train_targets.append(motor_loc_np[i])
                else:
                    train_targets.append(np.array([-1, -1, -1]))
                
                if has_motor_pred_np[i] > 0.5:
                    train_preds.append(motor_loc_pred_np[i])
                else:
                    train_preds.append(np.array([-1, -1, -1]))
            
            # Update progress bar
            train_pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        train_loss = train_loss / len(train_loader.dataset)
        train_cls_loss = train_cls_loss / len(train_loader.dataset)
        train_reg_loss = train_reg_loss / len(train_loader.dataset)
        train_f2 = compute_f2_score(np.array(train_targets), np.array(train_preds))
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_cls_loss = 0.0
        val_reg_loss = 0.0
        val_preds = []
        val_targets = []
        
        # Create progress bar
        val_pbar = tqdm(val_loader, desc=f'Validation epoch {epoch+1}')
        
        with torch.no_grad():
            for batch in val_pbar:
                # Move data to device
                data = batch['data'].to(device)
                has_motor = batch['has_motor'].to(device)
                motor_loc = batch['motor_loc'].to(device)
                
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
                        motor_loc_pred, motor_loc
                    )
                
                # Update metrics
                val_loss += loss.item() * data.size(0)
                val_cls_loss += cls_loss.item() * data.size(0)
                val_reg_loss += reg_loss.item() * data.size(0)
                
                # Store predictions and targets for F2 score
                has_motor_np = has_motor.cpu().numpy()
                has_motor_pred_np = (has_motor_pred.cpu().numpy() > 0.5).astype(float)
                motor_loc_np = motor_loc.cpu().numpy()
                motor_loc_pred_np = motor_loc_pred.cpu().numpy()
                
                # Convert to format for F2 score
                for i in range(len(has_motor_np)):
                    if has_motor_np[i] > 0.5:
                        val_targets.append(motor_loc_np[i])
                    else:
                        val_targets.append(np.array([-1, -1, -1]))
                    
                    if has_motor_pred_np[i] > 0.5:
                        val_preds.append(motor_loc_pred_np[i])
                    else:
                        val_preds.append(np.array([-1, -1, -1]))
                
                # Update progress bar
                val_pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        val_loss = val_loss / len(val_loader.dataset)
        val_cls_loss = val_cls_loss / len(val_loader.dataset)
        val_reg_loss = val_reg_loss / len(val_loader.dataset)
        val_f2 = compute_f2_score(np.array(val_targets), np.array(val_preds))
        
        # Update learning rate
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Print epoch metrics
        print(f'Train Loss: {train_loss:.4f}, Train F2: {train_f2:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Val F2: {val_f2:.4f}')
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_cls_loss'].append(train_cls_loss)
        history['val_cls_loss'].append(val_cls_loss)
        history['train_reg_loss'].append(train_reg_loss)
        history['val_reg_loss'].append(val_reg_loss)
        history['train_f2'].append(train_f2)
        history['val_f2'].append(val_f2)
        
        # Save model checkpoint
        if val_f2 > best_f2:
            best_f2 = val_f2
            epochs_without_improvement = 0
            
            # Save model
            model_path = save_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_f2': val_f2,
                'history': history
            }, model_path)
            
            print(f'Saved best model with F2 score: {val_f2:.4f}')
        else:
            epochs_without_improvement += 1
            
            # Save model if not saving only the best
            if not save_best:
                model_path = save_dir / f'model_epoch_{epoch+1}.pth'
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_f2': val_f2,
                    'history': history
                }, model_path)
        
        # Early stopping
        if epochs_without_improvement >= early_stopping_patience:
            print(f'Early stopping after {epoch+1} epochs without improvement.')
            break
        
        print()
    
    return history

def plot_training_history(history, figsize=(15, 10)):
    """
    Plot training history.
    
    Args:
        history: Dictionary containing training history
        figsize: Figure size
    """
    plt.figure(figsize=figsize)
    
    # Plot loss
    plt.subplot(2, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot classification loss
    plt.subplot(2, 2, 2)
    plt.plot(history['train_cls_loss'], label='Train Cls Loss')
    plt.plot(history['val_cls_loss'], label='Val Cls Loss')
    plt.title('Classification Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot regression loss
    plt.subplot(2, 2, 3)
    plt.plot(history['train_reg_loss'], label='Train Reg Loss')
    plt.plot(history['val_reg_loss'], label='Val Reg Loss')
    plt.title('Regression Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot F2 score
    plt.subplot(2, 2, 4)
    plt.plot(history['train_f2'], label='Train F2')
    plt.plot(history['val_f2'], label='Val F2')
    plt.title('F2 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F2 Score')
    plt.legend()
    
    plt.tight_layout()
    
    return plt.gcf()

def predict(model, data_loader, device):
    """
    Make predictions with the trained model.
    
    Args:
        model: Trained PyTorch model
        data_loader: DataLoader for test data
        device: Device to run predictions on
    
    Returns:
        DataFrame: Predictions in the required submission format
    """
    import pandas as pd
    
    model.eval()
    predictions = []
    
    # Create progress bar
    pbar = tqdm(data_loader, desc='Making predictions')
    
    with torch.no_grad():
        for batch in pbar:
            # Move data to device
            data = batch['data'].to(device)
            tomo_ids = batch['tomo_id']
            
            # Forward pass
            if hasattr(model, 'final'):  # Model with heatmap output
                has_motor_pred, motor_loc_pred, _ = model(data)
            else:
                has_motor_pred, motor_loc_pred = model(data)
            
            # Convert to numpy
            has_motor_pred_np = (has_motor_pred.cpu().numpy() > 0.5).astype(float)
            motor_loc_pred_np = motor_loc_pred.cpu().numpy()
            
            # Create predictions
            for i in range(len(tomo_ids)):
                if has_motor_pred_np[i] > 0.5:
                    pred = {
                        'tomo_id': tomo_ids[i],
                        'Motor axis 0': motor_loc_pred_np[i, 0],
                        'Motor axis 1': motor_loc_pred_np[i, 1],
                        'Motor axis 2': motor_loc_pred_np[i, 2]
                    }
                else:
                    pred = {
                        'tomo_id': tomo_ids[i],
                        'Motor axis 0': -1,
                        'Motor axis 1': -1,
                        'Motor axis 2': -1
                    }
                
                predictions.append(pred)
    
    # Create DataFrame
    df = pd.DataFrame(predictions)
    
    return df

def create_submission(model, test_loader, device, output_path='submission.csv'):
    """
    Create a submission file for the competition.
    
    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        device: Device to run predictions on
        output_path: Path to save the submission file
    """
    # Make predictions
    df = predict(model, test_loader, device)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f'Submission saved to {output_path}')
    
    return df

def load_best_model(model, save_dir='models'):
    """
    Load the best model from checkpoints.
    
    Args:
        model: PyTorch model
        save_dir: Directory containing model checkpoints
    
    Returns:
        model, history
    """
    save_dir = Path(save_dir)
    model_path = save_dir / 'best_model.pth'
    
    if not model_path.exists():
        raise FileNotFoundError(f'No model checkpoint found at {model_path}')
    
    # Load checkpoint
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    history = checkpoint['history']
    
    print(f'Loaded model from epoch {checkpoint["epoch"]+1} with F2 score: {checkpoint["val_f2"]:.4f}')
    
    return model, history