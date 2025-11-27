import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import logging
from tqdm import tqdm
from pathlib import Path
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold
import matplotlib.pyplot as plt
from collections import defaultdict

# Import project modules
from training.trainer import MotorTrainer
from models.model_registry import get_model, get_model_parameters
from utils.config_manager import ConfigManager

class CrossValidation:
    """
    Cross-validation for model evaluation.
    
    Supports different CV strategies:
    - k-fold: Random k-fold cross-validation
    - stratified: Stratified k-fold based on motor presence
    - group: Group k-fold based on tomogram groups
    """
    
    def __init__(self, dataset, config, device, compute_f2_func=None):
        """
        Initialize cross-validation.
        
        Args:
            dataset: Dataset for cross-validation
            config: Configuration manager
            device: Device to run on
            compute_f2_func: Function to compute F2 score
        """
        self.dataset = dataset
        self.config = config
        self.device = device
        self.compute_f2_func = compute_f2_func
        
        # Create logger
        self.experiment_name = config.get('logging.experiment_name', 'default')
        self.logger = logging.getLogger(f"{self.experiment_name}_cv")
        self.logger.setLevel(logging.INFO)
        
        # Create file handler
        log_dir = Path(config.get('logging.log_dir', 'logs'))
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{self.experiment_name}_cv.log")
        fh.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        
        # Add handler to logger
        self.logger.addHandler(fh)
        
        # CV parameters
        self.n_splits = config.get('cross_validation.n_splits', 5)
        self.cv_strategy = config.get('cross_validation.strategy', 'stratified')
        self.random_state = config.get('cross_validation.random_seed', 42)
        
        # Results
        self.results = {}
        self.models = []
    
    def run(self):
        """Run cross-validation and return results."""
        self.logger.info(f"Starting {self.n_splits}-fold cross-validation with {self.cv_strategy} strategy")
        
        # Get indices for each fold
        folds = self._get_folds()
        
        # Results for each fold
        self.fold_histories = []
        self.fold_scores = []
        
        # Run training and evaluation for each fold
        for fold_idx, (train_indices, val_indices) in enumerate(folds):
            self.logger.info(f"Starting fold {fold_idx+1}/{self.n_splits}")
            
            # Create datasets for this fold
            train_subset = Subset(self.dataset, train_indices)
            val_subset = Subset(self.dataset, val_indices)
            
            self.logger.info(f"Fold {fold_idx+1}: {len(train_subset)} train samples, {len(val_subset)} validation samples")
            
            # Create data loaders
            train_loader = DataLoader(
                train_subset,
                batch_size=self.config.get('data.batch_size', 4),
                shuffle=True,
                num_workers=self.config.get('data.num_workers', 4),
                pin_memory=True
            )
            
            val_loader = DataLoader(
                val_subset,
                batch_size=self.config.get('data.batch_size', 4),
                shuffle=False,
                num_workers=self.config.get('data.num_workers', 4),
                pin_memory=True
            )
            
            # Create model for this fold
            model_type = self.config.get('model.type', 'deepmotor')
            model_params = get_model_parameters(model_type)
            model_params.update({
                key.replace('model.', ''): value
                for key, value in self.config.config.items()
                if key.startswith('model.') and key != 'model.type'
            })
            
            model = get_model(model_type, **model_params)
            model = model.to(self.device)
            
            # Set experiment name for this fold
            fold_experiment_name = f"{self.experiment_name}_fold{fold_idx+1}"
            fold_config = ConfigManager(default_config=self.config.config)
            fold_config.set('logging.experiment_name', fold_experiment_name)
            
            # Create trainer for this fold
            trainer = MotorTrainer(model, fold_config, self.device)
            
            # Train model
            history = trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                compute_f2_func=self.compute_f2_func,
                num_epochs=self.config.get('training.num_epochs', 30)
            )
            
            # Evaluate model
            eval_metrics = trainer.evaluate(val_loader, self.compute_f2_func)
            
            # Store results
            self.fold_histories.append(history)
            self.fold_scores.append(eval_metrics)
            self.models.append(model)
            
            self.logger.info(f"Fold {fold_idx+1} completed with F2 score: {eval_metrics['f2']:.4f}")
        
        # Compute aggregate results
        self._compute_aggregate_results()
        
        return self.results
    
    def _get_folds(self):
        """Get fold indices based on the selected strategy."""
        n_samples = len(self.dataset)
        
        if self.cv_strategy == 'kfold':
            # Regular k-fold
            kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            return list(kf.split(range(n_samples)))
        
        elif self.cv_strategy == 'stratified':
            # Stratified k-fold based on motor presence
            has_motor = np.zeros(n_samples)
            for i in range(n_samples):
                sample = self.dataset[i]
                if 'has_motor' in sample:
                    has_motor[i] = sample['has_motor']
            
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            return list(skf.split(range(n_samples), has_motor))
        
        elif self.cv_strategy == 'group':
            # Group k-fold based on tomogram groups
            # Assumes tomogram IDs have a group prefix
            groups = []
            for i in range(n_samples):
                sample = self.dataset[i]
                tomo_id = sample['tomo_id']
                # Extract group from tomogram ID (customize this based on your ID format)
                group = tomo_id.split('_')[0]
                groups.append(group)
            
            gkf = GroupKFold(n_splits=min(self.n_splits, len(set(groups))))
            return list(gkf.split(range(n_samples), groups=groups))
        
        else:
            raise ValueError(f"Unsupported CV strategy: {self.cv_strategy}")
    
    def _compute_aggregate_results(self):
        """Compute aggregate results across all folds."""
        # Calculate mean and standard deviation of metrics
        metrics = ['loss', 'cls_loss', 'reg_loss', 'seg_loss', 'f2']
        
        for metric in metrics:
            values = [fold_score[metric] for fold_score in self.fold_scores]
            self.results[f'mean_{metric}'] = np.mean(values)
            self.results[f'std_{metric}'] = np.std(values)
        
        # Log aggregate results
        self.logger.info("Cross-validation completed")
        self.logger.info(f"Mean F2 score: {self.results['mean_f2']:.4f} ± {self.results['std_f2']:.4f}")
        self.logger.info(f"Mean loss: {self.results['mean_loss']:.4f} ± {self.results['std_loss']:.4f}")
    
    def plot_fold_histories(self, figsize=(15, 10)):
        """Plot training histories for all folds."""
        if not self.fold_histories:
            raise ValueError("No fold histories available. Run cross-validation first.")
        
        fig = plt.figure(figsize=figsize)
        
        # Get metrics to plot
        metrics = ['train_loss', 'val_loss', 'train_f2', 'val_f2', 
                   'train_cls_loss', 'val_cls_loss', 'train_reg_loss', 'val_reg_loss']
        
        # Plot each metric
        for i, metric in enumerate(metrics[:4]):  # Only plot the first 4 metrics
            plt.subplot(2, 2, i+1)
            
            # Plot each fold
            for fold_idx, history in enumerate(self.fold_histories):
                plt.plot(history[metric], label=f'Fold {fold_idx+1}')
            
            # Add mean across folds
            mean_values = np.mean([history[metric] for history in self.fold_histories], axis=0)
            plt.plot(mean_values, 'k--', linewidth=2, label='Mean')
            
            plt.title(metric)
            plt.xlabel('Epoch')
            plt.ylabel('Value')
            plt.legend()
        
        plt.tight_layout()
        
        # Save figure
        save_dir = Path(self.config.get('logging.save_dir', 'models'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        fig.savefig(save_dir / f"{self.experiment_name}_cv_history.png")
        
        return fig
    
    def create_ensemble(self, checkpoint_dir=None):
        """
        Create an ensemble from the trained models.
        
        Args:
            checkpoint_dir: Directory to load models from (if not using models in memory)
        
        Returns:
            EnsembleModel
        """
        if not self.models and checkpoint_dir is None:
            raise ValueError("No models available and no checkpoint directory specified")
        
        from inference.ensemble import EnsembleModel
        
        # Create ensemble
        ensemble = EnsembleModel(
            models=self.models if self.models else None,
            checkpoint_dir=checkpoint_dir,
            model_type=self.config.get('model.type', 'deepmotor'),
            model_params=get_model_parameters(self.config.get('model.type', 'deepmotor')),
            device=self.device,
            ensemble_method=self.config.get('inference.ensemble_method', 'weighted_avg')
        )
        
        return ensemble