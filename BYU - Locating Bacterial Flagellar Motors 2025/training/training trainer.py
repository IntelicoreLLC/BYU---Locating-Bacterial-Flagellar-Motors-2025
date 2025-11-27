import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
import os
from pathlib import Path
import logging
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler

# Import project modules
from models.losses import CombinedMotorLoss
from data.augmentation import tta_predict

def create_optimizer(model, optimizer_type='adam', learning_rate=1e-4, weight_decay=1e-5, momentum=0.9):
    """
    Create an optimizer for the model.
    
    Args:
        model: PyTorch model
        optimizer_type: Type of optimizer ('adam', 'sgd', or 'adamw')
        learning_rate: Learning rate
        weight_decay: Weight decay factor
        momentum: Momentum factor (for SGD)
    
    Returns:
        torch.optim.Optimizer
    """
    if optimizer_type.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    elif optimizer_type.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

def create_scheduler(optimizer, scheduler_type='cosine', epochs=30, steps_per_epoch=None, **kwargs):
    """
    Create a learning rate scheduler.
    
    Args:
        optimizer: PyTorch optimizer
        scheduler_type: Type of scheduler
        epochs: Total number of epochs
        steps_per_epoch: Number of steps per epoch (for step-based schedulers)
        **kwargs: Additional scheduler-specific parameters
    
    Returns:
        torch.optim.lr_scheduler._LRScheduler
    """
    if scheduler_type.lower() == 'cosine':
        warmup_epochs = kwargs.get('warmup_epochs', 0)
        warmup_start_lr = kwargs.get('warmup_start_lr', 1e-6)
        
        if warmup_epochs > 0:
            # Create a cosine scheduler with warmup
            return CosineAnnealingWithWarmup(
                optimizer,
                total_epochs=epochs,
                warmup_epochs=warmup_epochs,
                min_lr=kwargs.get('min_lr', 1e-7),
                warmup_start_lr=warmup_start_lr
            )
        else:
            # Standard cosine annealing
            return optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=kwargs.get('min_lr', 1e-7)
            )
    elif scheduler_type.lower() == 'step':
        step_size = kwargs.get('step_size', epochs // 3)
        gamma = kwargs.get('gamma', 0.1)
        return optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
    elif scheduler_type.lower() == 'reduce_on_plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get('mode', 'min'),
            factor=kwargs.get('factor', 0.5),
            patience=kwargs.get('patience', 3),
            min_lr=kwargs.get('min_lr', 1e-7),
            verbose=True
        )
    elif scheduler_type.lower() == 'none' or scheduler_type is None:
        return None
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

class CosineAnnealingWithWarmup:
    """
    Cosine annealing with warmup learning rate scheduler.
    
    Combines a linear warmup with cosine annealing.
    """
    
    def __init__(self, optimizer, total_epochs, warmup_epochs=5, min_lr=1e-7, warmup_start_lr=1e-6):
        self.optimizer = optimizer
        self.total_epochs = total_epochs
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        
        # Get initial learning rates
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        
        # Create cosine annealing scheduler (will be used after warmup)
        self.cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_epochs - warmup_epochs,
            eta_min=min_lr
        )
        
        # Current epoch
        self.last_epoch = -1
    
    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # Linear warmup
            alpha = epoch / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                warmup_lr = self.warmup_start_lr + alpha * (self.base_lrs[i] - self.warmup_start_lr)
                group['lr'] = warmup_lr
        else:
            # Cosine annealing
            self.cosine_scheduler.step(epoch - self.warmup_epochs)
    
    def get_last_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

class MotorTrainer:
    """
    Trainer class for flagellar motor detection models.
    
    Handles training, validation, testing, and logging.
    """
    
    def __init__(self, model, config, device):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model
            config: Configuration manager
            device: Device to run on
        """
        self.model = model
        self.config = config
        self.device = device
        
        # Create directories
        self.save_dir = Path(config.get('logging.save_dir', 'models'))
        self.log_dir = Path(config.get('logging.log_dir', 'logs'))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.experiment_name = config.get('logging.experiment_name', 'default')
        self.experiment_dir = self.save_dir / self.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir / self.experiment_name))
        
        # Create logger
        self.logger = logging.getLogger(self.experiment_name)
        self.logger.setLevel(logging.INFO)
        
        # Create file handler
        fh = logging.FileHandler(self.log_dir / f"{self.experiment_name}.log")
        fh.setLevel(logging.INFO)
        
        # Create console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        # Add handlers to logger
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
        
        # Create loss function
        self.criterion = CombinedMotorLoss(
            cls_weight=config.get('training.cls_weight', 1.0),
            reg_weight=config.get('training.reg_weight', 1.0),
            seg_weight=config.get('training.seg_weight', 0.5),
            cls_loss_type=config.get('training.cls_loss_type', 'focal'),
            reg_loss_type=config.get('training.reg_loss_type', 'wing')
        )
        
        # Create optimizer
        self.optimizer = create_optimizer(
            model,
            optimizer_type=config.get('training.optimizer', 'adam'),
            learning_rate=config.get('training.learning_rate', 1e-4),
            weight_decay=config.get('training.weight_decay', 1e-5)
        )
        
        # Create scheduler
        self.scheduler = create_scheduler(
            self.optimizer,
            scheduler_type=config.get('training.lr_scheduler', 'cosine'),
            epochs=config.get('training.num_epochs', 30),
            warmup_epochs=config.get('training.warmup_epochs', 5)
        )
        
        # Initialize history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_cls_loss': [], 'val_cls_loss': [],
            'train_reg_loss': [], 'val_reg_loss': [],
            'train_seg_loss': [], 'val_seg_loss': [],
            'train_f2': [], 'val_f2': [],
            'learning_rates': []
        }
        
        # Grad scaler for mixed precision training
        self.use_mixed_precision = config.get('training.use_mixed_precision', False)
        self.scaler = GradScaler() if self.use_mixed_precision else None
        
        # Early stopping parameters
        self.best_f2 = 0.0
        self.best_epoch = -1
        self.early_stopping_patience = config.get('training.early_stopping_patience', 7)
        self.epochs_without_improvement = 0
        
        # Log configuration
        self.logger.info(f"Initialized trainer for experiment: {self.experiment_name}")
        self.logger.info(f"Model: {type(model).__name__}")
        self.logger.info(f"Optimizer: {type(self.optimizer).__name__}, LR: {config.get('training.learning_rate')}")
        self.logger.info(f"Scheduler: {config.get('training.lr_scheduler')}")
        self.logger.info(f"Mixed precision: {self.use_mixed_precision}")
    
    def train(self, train_loader, val_loader=None, compute_f2_func=None, num_epochs=None):
        """
        Train the model.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            compute_f2_func: Function to compute F2 score
            num_epochs: Number of epochs to train for (overrides config)
        
        Returns:
            dict: Training history
        """
        if num_epochs is None:
            num_epochs = self.config.get('training.num_epochs', 30)
        
        self.logger.info(f"Starting training for {num_epochs} epochs")
        
        # Check if model outputs heatmap (3 outputs)
        outputs_heatmap = hasattr(self.model, 'final')
        
        # Training loop
        for epoch in range(num_epochs):
            self.logger.info(f"Epoch {epoch+1}/{num_epochs}")
            epoch_start_time = time.time()
            
            # Set model to training mode
            self.model.train()
            
            # Initialize metrics
            train_loss = 0.0
            train_cls_loss = 0.0
            train_reg_loss = 0.0
            train_seg_loss = 0.0
            train_preds = []
            train_targets = []
            
            # Create progress bar
            train_pbar = tqdm(train_loader, desc=f"Training epoch {epoch+1}")
            
            for batch_idx, batch in enumerate(train_pbar):
                # Move data to device
                data = batch['data'].to(self.device)
                has_motor = batch['has_motor'].to(self.device)
                motor_loc = batch['motor_loc'].to(self.device)
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                # Forward pass with mixed precision if enabled
                if self.use_mixed_precision:
                    with autocast():
                        if outputs_heatmap:
                            heatmap = batch['heatmap'].unsqueeze(1).to(self.device)  # Add channel dimension
                            has_motor_pred, motor_loc_pred, heatmap_pred = self.model(data)
                            loss, cls_loss, reg_loss, seg_loss = self.criterion(
                                has_motor_pred, has_motor, 
                                motor_loc_pred, motor_loc, 
                                heatmap_pred, heatmap
                            )
                        else:
                            has_motor_pred, motor_loc_pred = self.model(data)
                            loss, cls_loss, reg_loss, seg_loss = self.criterion(
                                has_motor_pred, has_motor, 
                                motor_loc_pred, motor_loc
                            )
                    
                    # Backward pass with scaler
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    # Standard forward pass
                    if outputs_heatmap:
                        heatmap = batch['heatmap'].unsqueeze(1).to(self.device)  # Add channel dimension
                        has_motor_pred, motor_loc_pred, heatmap_pred = self.model(data)
                        loss, cls_loss, reg_loss, seg_loss = self.criterion(
                            has_motor_pred, has_motor, 
                            motor_loc_pred, motor_loc, 
                            heatmap_pred, heatmap
                        )
                    else:
                        has_motor_pred, motor_loc_pred = self.model(data)
                        loss, cls_loss, reg_loss, seg_loss = self.criterion(
                            has_motor_pred, has_motor, 
                            motor_loc_pred, motor_loc
                        )
                    
                    # Backward pass
                    loss.backward()
                    self.optimizer.step()
                
                # Update metrics
                train_loss += loss.item() * data.size(0)
                train_cls_loss += cls_loss.item() * data.size(0)
                train_reg_loss += reg_loss.item() * data.size(0)
                if outputs_heatmap:
                    train_seg_loss += seg_loss.item() * data.size(0)
                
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
                train_pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'cls': f"{cls_loss.item():.4f}",
                    'reg': f"{reg_loss.item():.4f}"
                })
                
                # Log to TensorBoard
                if batch_idx % self.config.get('logging.log_interval', 10) == 0:
                    global_step = epoch * len(train_loader) + batch_idx
                    self.writer.add_scalar('train/batch_loss', loss.item(), global_step)
                    self.writer.add_scalar('train/batch_cls_loss', cls_loss.item(), global_step)
                    self.writer.add_scalar('train/batch_reg_loss', reg_loss.item(), global_step)
                    if outputs_heatmap:
                        self.writer.add_scalar('train/batch_seg_loss', seg_loss.item(), global_step)
            
            # Calculate epoch metrics
            train_loss = train_loss / len(train_loader.dataset)
            train_cls_loss = train_cls_loss / len(train_loader.dataset)
            train_reg_loss = train_reg_loss / len(train_loader.dataset)
            train_seg_loss = train_seg_loss / len(train_loader.dataset)
            
            # Calculate F2 score
            train_f2 = 0.0
            if compute_f2_func is not None:
                train_f2 = compute_f2_func(np.array(train_targets), np.array(train_preds))
            
            # Validation phase
            val_loss = 0.0
            val_cls_loss = 0.0
            val_reg_loss = 0.0
            val_seg_loss = 0.0
            val_f2 = 0.0
            
            if val_loader is not None:
                # Set model to evaluation mode
                self.model.eval()
                
                val_preds = []
                val_targets = []
                
                # Create progress bar
                val_pbar = tqdm(val_loader, desc=f"Validation epoch {epoch+1}")
                
                with torch.no_grad():
                    for batch in val_pbar:
                        # Move data to device
                        data = batch['data'].to(self.device)
                        has_motor = batch['has_motor'].to(self.device)
                        motor_loc = batch['motor_loc'].to(self.device)
                        
                        # Forward pass
                        if outputs_heatmap:
                            heatmap = batch['heatmap'].unsqueeze(1).to(self.device)  # Add channel dimension
                            has_motor_pred, motor_loc_pred, heatmap_pred = self.model(data)
                            loss, cls_loss, reg_loss, seg_loss = self.criterion(
                                has_motor_pred, has_motor, 
                                motor_loc_pred, motor_loc, 
                                heatmap_pred, heatmap
                            )
                        else:
                            has_motor_pred, motor_loc_pred = self.model(data)
                            loss, cls_loss, reg_loss, seg_loss = self.criterion(
                                has_motor_pred, has_motor, 
                                motor_loc_pred, motor_loc
                            )
                        
                        # Update metrics
                        val_loss += loss.item() * data.size(0)
                        val_cls_loss += cls_loss.item() * data.size(0)
                        val_reg_loss += reg_loss.item() * data.size(0)
                        if outputs_heatmap:
                            val_seg_loss += seg_loss.item() * data.size(0)
                        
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
                        val_pbar.set_postfix({
                            'loss': f"{loss.item():.4f}",
                            'cls': f"{cls_loss.item():.4f}",
                            'reg': f"{reg_loss.item():.4f}"
                        })
                
                # Calculate epoch metrics
                val_loss = val_loss / len(val_loader.dataset)
                val_cls_loss = val_cls_loss / len(val_loader.dataset)
                val_reg_loss = val_reg_loss / len(val_loader.dataset)
                val_seg_loss = val_seg_loss / len(val_loader.dataset)
                
                # Calculate F2 score
                if compute_f2_func is not None:
                    val_f2 = compute_f2_func(np.array(val_targets), np.array(val_preds))
            
            # Update scheduler
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_cls_loss'].append(train_cls_loss)
            self.history['val_cls_loss'].append(val_cls_loss)
            self.history['train_reg_loss'].append(train_reg_loss)
            self.history['val_reg_loss'].append(val_reg_loss)
            self.history['train_seg_loss'].append(train_seg_loss)
            self.history['val_seg_loss'].append(val_seg_loss)
            self.history['train_f2'].append(train_f2)
            self.history['val_f2'].append(val_f2)
            self.history['learning_rates'].append(current_lr)
            
            # Log to TensorBoard
            self.writer.add_scalar('train/loss', train_loss, epoch)
            self.writer.add_scalar('train/cls_loss', train_cls_loss, epoch)
            self.writer.add_scalar('train/reg_loss', train_reg_loss, epoch)
            self.writer.add_scalar('train/seg_loss', train_seg_loss, epoch)
            self.writer.add_scalar('train/f2', train_f2, epoch)
            self.writer.add_scalar('val/loss', val_loss, epoch)
            self.writer.add_scalar('val/cls_loss', val_cls_loss, epoch)
            self.writer.add_scalar('val/reg_loss', val_reg_loss, epoch)
            self.writer.add_scalar('val/seg_loss', val_seg_loss, epoch)
            self.writer.add_scalar('val/f2', val_f2, epoch)
            self.writer.add_scalar('learning_rate', current_lr, epoch)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Print epoch metrics
            self.logger.info(f"Epoch {epoch+1}/{num_epochs} completed in {epoch_time:.2f}s")
            self.logger.info(f"Train Loss: {train_loss:.4f}, Train F2: {train_f2:.4f}")
            if val_loader is not None:
                self.logger.info(f"Val Loss: {val_loss:.4f}, Val F2: {val_f2:.4f}")
            self.logger.info(f"Learning Rate: {current_lr:.6f}")
            
            # Save checkpoint
            is_best = False
            if val_loader is not None and val_f2 > self.best_f2:
                self.best_f2 = val_f2
                self.best_epoch = epoch
                is_best = True
                self.epochs_without_improvement = 0
                
                # Save best model
                self.save_checkpoint(epoch, is_best=True)
                
                self.logger.info(f"New best model with F2 score: {val_f2:.4f}")
            else:
                self.epochs_without_improvement += 1
                
                # Save regular checkpoint
                if epoch % self.config.get('logging.checkpoint_interval', 5) == 0:
                    self.save_checkpoint(epoch)
            
            # Early stopping
            if (self.epochs_without_improvement >= self.early_stopping_patience and
                epoch >= self.config.get('training.min_epochs', 10)):
                self.logger.info(f"Early stopping after {epoch+1} epochs without improvement")
                self.logger.info(f"Best model at epoch {self.best_epoch+1} with F2 score: {self.best_f2:.4f}")
                break
        
        # Final log
        self.logger.info(f"Training completed")
        if val_loader is not None:
            self.logger.info(f"Best model at epoch {self.best_epoch+1} with F2 score: {self.best_f2:.4f}")
        
        # Close TensorBoard writer
        self.writer.close()
        
        return self.history
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save a model checkpoint.
        
        Args:
            epoch: Current epoch
            is_best: Whether this is the best model so far
        """
        # Create checkpoint directory
        checkpoint_dir = self.experiment_dir / 'checkpoints'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Checkpoint filename
        if is_best:
            checkpoint_path = checkpoint_dir / 'best_model.pth'
        else:
            checkpoint_path = checkpoint_dir / f'model_epoch_{epoch+1}.pth'
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler is not None else None,
            'history': self.history,
            'best_f2': self.best_f2,
            'best_epoch': self.best_epoch,
            'config': self.config.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        # Save config
        config_path = self.experiment_dir / 'config.yaml'
        if not config_path.exists():
            self.config.save_config(config_path)
    
    def load_checkpoint(self, checkpoint_path=None, load_best=False):
        """
        Load a model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            load_best: Whether to load the best model
        
        Returns:
            epoch: Epoch of the loaded checkpoint
        """
        if checkpoint_path is None:
            checkpoint_dir = self.experiment_dir / 'checkpoints'
            if load_best:
                checkpoint_path = checkpoint_dir / 'best_model.pth'
            else:
                # Find latest checkpoint
                checkpoints = list(checkpoint_dir.glob('model_epoch_*.pth'))
                if not checkpoints:
                    raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
                checkpoint_path = max(checkpoints, key=lambda p: int(p.stem.split('_')[-1]))
        
        # Load checkpoint
        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load history
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        # Load best metrics
        if 'best_f2' in checkpoint:
            self.best_f2 = checkpoint['best_f2']
        
        if 'best_epoch' in checkpoint:
            self.best_epoch = checkpoint['best_epoch']
        
        self.logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']+1}")
        
        return checkpoint['epoch']
    
    def predict(self, data_loader, use_tta=False, return_probs=False):
        """
        Make predictions with the model.
        
        Args:
            data_loader: DataLoader for test data
            use_tta: Whether to use test-time augmentation
            return_probs: Whether to return probability scores
        
        Returns:
            predictions: List of predictions
        """
        # Set model to evaluation mode
        self.model.eval()
        
        predictions = []
        
        # Create progress bar
        pbar = tqdm(data_loader, desc='Making predictions')
        
        with torch.no_grad():
            for batch in pbar:
                # Move data to device
                data = batch['data'].to(self.device)
                tomo_ids = batch['tomo_id']
                
                # Forward pass
                if use_tta:
                    has_motor_pred, motor_loc_pred = tta_predict(
                        self.model, 
                        data, 
                        self.device,
                        num_augmentations=self.config.get('inference.num_tta_augmentations', 8)
                    )
                else:
                    if hasattr(self.model, 'final'):  # Model with heatmap output
                        has_motor_pred, motor_loc_pred, _ = self.model(data)
                    else:
                        has_motor_pred, motor_loc_pred = self.model(data)
                
                # Convert to numpy
                has_motor_pred_np = has_motor_pred.cpu().numpy()
                motor_loc_pred_np = motor_loc_pred.cpu().numpy()
                
                # Create predictions
                for i in range(len(tomo_ids)):
                    # Apply threshold
                    threshold = self.config.get('inference.confidence_threshold', 0.5)
                    has_motor = has_motor_pred_np[i] > threshold
                    
                    if has_motor:
                        pred = {
                            'tomo_id': tomo_ids[i],
                            'Motor axis 0': float(motor_loc_pred_np[i, 0]),
                            'Motor axis 1': float(motor_loc_pred_np[i, 1]),
                            'Motor axis 2': float(motor_loc_pred_np[i, 2])
                        }
                    else:
                        pred = {
                            'tomo_id': tomo_ids[i],
                            'Motor axis 0': -1,
                            'Motor axis 1': -1,
                            'Motor axis 2': -1
                        }
                    
                    # Add probability if requested
                    if return_probs:
                        pred['probability'] = float(has_motor_pred_np[i])
                    
                    predictions.append(pred)
        
        return predictions
    
    def evaluate(self, data_loader, compute_f2_func):
        """
        Evaluate the model.
        
        Args:
            data_loader: DataLoader for evaluation data
            compute_f2_func: Function to compute F2 score
        
        Returns:
            dict: Evaluation metrics
        """
        # Set model to evaluation mode
        self.model.eval()
        
        # Initialize metrics
        eval_loss = 0.0
        eval_cls_loss = 0.0
        eval_reg_loss = 0.0
        eval_seg_loss = 0.0
        
        # Check if model outputs heatmap
        outputs_heatmap = hasattr(self.model, 'final')
        
        preds = []
        targets = []
        
        # Create progress bar
        pbar = tqdm(data_loader, desc='Evaluating')
        
        with torch.no_grad():
            for batch in pbar:
                # Move data to device
                data = batch['data'].to(self.device)
                has_motor = batch['has_motor'].to(self.device)
                motor_loc = batch['motor_loc'].to(self.device)
                
                # Forward pass
                if outputs_heatmap:
                    heatmap = batch['heatmap'].unsqueeze(1).to(self.device)  # Add channel dimension
                    has_motor_pred, motor_loc_pred, heatmap_pred = self.model(data)
                    loss, cls_loss, reg_loss, seg_loss = self.criterion(
                        has_motor_pred, has_motor, 
                        motor_loc_pred, motor_loc, 
                        heatmap_pred, heatmap
                    )
                else:
                    has_motor_pred, motor_loc_pred = self.model(data)
                    loss, cls_loss, reg_loss, seg_loss = self.criterion(
                        has_motor_pred, has_motor, 
                        motor_loc_pred, motor_loc
                    )
                
                # Update metrics
                eval_loss += loss.item() * data.size(0)
                eval_cls_loss += cls_loss.item() * data.size(0)
                eval_reg_loss += reg_loss.item() * data.size(0)
                if outputs_heatmap:
                    eval_seg_loss += seg_loss.item() * data.size(0)
                
                # Store predictions and targets for F2 score
                has_motor_np = has_motor.cpu().numpy()
                has_motor_pred_np = (has_motor_pred.cpu().numpy() > 0.5).astype(float)
                motor_loc_np = motor_loc.cpu().numpy()
                motor_loc_pred_np = motor_loc_pred.cpu().numpy()
                
                # Convert to format for F2 score
                for i in range(len(has_motor_np)):
                    if has_motor_np[i] > 0.5:
                        targets.append(motor_loc_np[i])
                    else:
                        targets.append(np.array([-1, -1, -1]))
                    
                    if has_motor_pred_np[i] > 0.5:
                        preds.append(motor_loc_pred_np[i])
                    else:
                        preds.append(np.array([-1, -1, -1]))
        
        # Calculate metrics
        eval_loss = eval_loss / len(data_loader.dataset)
        eval_cls_loss = eval_cls_loss / len(data_loader.dataset)
        eval_reg_loss = eval_reg_loss / len(data_loader.dataset)
        eval_seg_loss = eval_seg_loss / len(data_loader.dataset)
        
        # Calculate F2 score
        eval_f2 = compute_f2_func(np.array(targets), np.array(preds))
        
        # Log results
        self.logger.info(f"Evaluation results:")
        self.logger.info(f"Loss: {eval_loss:.4f}")
        self.logger.info(f"Classification Loss: {eval_cls_loss:.4f}")
        self.logger.info(f"Regression Loss: {eval_reg_loss:.4f}")
        if outputs_heatmap:
            self.logger.info(f"Segmentation Loss: {eval_seg_loss:.4f}")
        self.logger.info(f"F2 Score: {eval_f2:.4f}")
        
        return {
            'loss': eval_loss,
            'cls_loss': eval_cls_loss,
            'reg_loss': eval_reg_loss,
            'seg_loss': eval_seg_loss,
            'f2': eval_f2
        }

def plot_training_history(history, figsize=(15, 10)):
    """
    Plot training history.
    
    Args:
        history: Dictionary containing training history
        figsize: Figure size
    
    Returns:
        matplotlib.figure.Figure
    """
    fig = plt.figure(figsize=figsize)
    
    # Plot loss
    plt.subplot(3, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot classification loss
    plt.subplot(3, 2, 2)
    plt.plot(history['train_cls_loss'], label='Train Cls Loss')
    plt.plot(history['val_cls_loss'], label='Val Cls Loss')
    plt.title('Classification Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot regression loss
    plt.subplot(3, 2, 3)
    plt.plot(history['train_reg_loss'], label='Train Reg Loss')
    plt.plot(history['val_reg_loss'], label='Val Reg Loss')
    plt.title('Regression Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot segmentation loss
    plt.subplot(3, 2, 4)
    plt.plot(history['train_seg_loss'], label='Train Seg Loss')
    plt.plot(history['val_seg_loss'], label='Val Seg Loss')
    plt.title('Segmentation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot F2 score
    plt.subplot(3, 2, 5)
    plt.plot(history['train_f2'], label='Train F2')
    plt.plot(history['val_f2'], label='Val F2')
    plt.title('F2 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F2 Score')
    plt.legend()
    
    # Plot learning rate
    plt.subplot(3, 2, 6)
    plt.plot(history['learning_rates'])
    plt.title('Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    
    plt.tight_layout()
    
    return fig