import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path
import joblib
import yaml

# Import project modules
from training.trainer import MotorTrainer
from models.model_registry import get_model, get_model_parameters
from utils.config_manager import ConfigManager

class HyperparameterOptimizer:
    """
    Hyperparameter optimization using Optuna.
    
    Features:
    - Bayesian optimization with TPE sampler
    - Pruning of unpromising trials
    - Visualization of optimization results
    - Saving and loading of optimization history
    """
    
    def __init__(self, dataset, config, device, compute_f2_func=None):
        """
        Initialize hyperparameter optimizer.
        
        Args:
            dataset: Dataset for training and validation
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
        self.logger = logging.getLogger(f"{self.experiment_name}_hpo")
        self.logger.setLevel(logging.INFO)
        
        # Create file handler
        log_dir = Path(config.get('logging.log_dir', 'logs'))
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{self.experiment_name}_hpo.log")
        fh.setLevel(logging.INFO)
        
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        
        # Add handler to logger
        self.logger.addHandler(fh)
        
        # HPO parameters
        self.n_trials = config.get('hyperparameter_search.n_trials', 20)
        self.timeout = config.get('hyperparameter_search.timeout', None)
        self.metric = config.get('hyperparameter_search.metric', 'f2')
        self.direction = config.get('hyperparameter_search.direction', 'maximize')
        self.val_split = config.get('data.val_split', 0.2)
        self.random_state = config.get('hyperparameter_search.random_seed', 42)
        
        # Study and results
        self.study = None
        self.best_params = None
        self.best_value = None
        self.best_model = None
    
    def _create_model(self, trial):
        """
        Create a model with hyperparameters suggested by Optuna.
        
        Args:
            trial: Optuna trial
        
        Returns:
            PyTorch model
        """
        # Model type
        model_types = ['basic', 'unet', 'deepmotor', 'efficient', 'vit3d']
        model_weights = [1, 2, 3, 2, 1]  # Weights to prioritize certain models
        model_type = trial.suggest_categorical('model_type', model_types, weights=model_weights)
        
        # Get base parameters for the model
        model_params = get_model_parameters(model_type).copy()
        
        # Suggest model-specific hyperparameters
        if model_type in ['basic', 'unet', 'deepmotor']:
            model_params['initial_filters'] = trial.suggest_categorical('initial_filters', [16, 24, 32, 48])
        
        if model_type == 'efficient':
            model_params['width_multiplier'] = trial.suggest_float('width_multiplier', 0.8, 1.2)
            model_params['depth_multiplier'] = trial.suggest_float('depth_multiplier', 0.8, 1.2)
        
        if model_type == 'vit3d':
            model_params['patch_size'] = trial.suggest_categorical('patch_size', [4, 8])
            model_params['embed_dim'] = trial.suggest_categorical('embed_dim', [384, 512, 768])
            model_params['depth'] = trial.suggest_int('depth', 6, 12)
            model_params['num_heads'] = trial.suggest_categorical('num_heads', [6, 8, 12, 16])
        
        # Common hyperparameters
        model_params['dropout_rate'] = trial.suggest_float('dropout_rate', 0.1, 0.5)
        
        # Create model
        model = get_model(model_type, **model_params)
        model = model.to(self.device)
        
        return model, model_type, model_params
    
    def _suggest_training_params(self, trial):
        """Suggest training hyperparameters."""
        training_params = {}
        
        # Learning rate
        training_params['learning_rate'] = trial.suggest_float('learning_rate', 1e-5, 1e-3, log=True)
        
        # Optimizer
        training_params['optimizer'] = trial.suggest_categorical('optimizer', ['adam', 'adamw', 'sgd'])
        
        # Weight decay
        training_params['weight_decay'] = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
        
        # Learning rate scheduler
        training_params['lr_scheduler'] = trial.suggest_categorical('lr_scheduler', ['cosine', 'step', 'reduce_on_plateau'])
        
        # Loss weights
        training_params['cls_weight'] = trial.suggest_float('cls_weight', 0.5, 2.0)
        training_params['reg_weight'] = trial.suggest_float('reg_weight', 0.5, 2.0)
        
        # Batch size
        training_params['batch_size'] = trial.suggest_categorical('batch_size', [4, 8, 16, 32])
        
        return training_params
    
    def _objective(self, trial):
        """
        Objective function for Optuna.
        
        Args:
            trial: Optuna trial
        
        Returns:
            Metric value to optimize
        """
        # Create model
        model, model_type, model_params = self._create_model(trial)
        
        # Suggest training hyperparameters
        training_params = self._suggest_training_params(trial)
        
        self.logger.info(f"Trial {trial.number}: model_type={model_type}, "
                         f"learning_rate={training_params['learning_rate']}, "
                         f"batch_size={training_params['batch_size']}")
        
        # Create training and validation datasets
        train_size = int((1 - self.val_split) * len(self.dataset))
        val_size = len(self.dataset) - train_size
        
        train_dataset, val_dataset = random_split(
            self.dataset, 
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.random_state)
        )
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=training_params['batch_size'],
            shuffle=True,
            num_workers=self.config.get('data.num_workers', 4),
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=training_params['batch_size'],
            shuffle=False,
            num_workers=self.config.get('data.num_workers', 4),
            pin_memory=True
        )
        
        # Create trial-specific configuration
        trial_config = ConfigManager(default_config=self.config.config)
        
        # Update with model parameters
        for key, value in model_params.items():
            trial_config.set(f'model.{key}', value)
        
        # Update with training parameters
        for key, value in training_params.items():
            trial_config.set(f'training.{key}', value)
        
        # Set experiment name for this trial
        trial_experiment_name = f"{self.experiment_name}_trial{trial.number}"
        trial_config.set('logging.experiment_name', trial_experiment_name)
        
        # Set fixed number of epochs for trials (lower than final training)
        trial_epochs = self.config.get('hyperparameter_search.epochs', 10)
        trial_config.set('training.num_epochs', trial_epochs)
        
        # Create trainer
        trainer = MotorTrainer(model, trial_config, self.device)
        
        # Train for a few epochs
        try:
            history = trainer.train(
                train_loader=train_loader,
                val_loader=val_loader,
                compute_f2_func=self.compute_f2_func,
                num_epochs=trial_epochs
            )
            
            # Extract the metric to optimize
            if self.metric == 'f2':
                metric_value = history['val_f2'][-1]
            elif self.metric == 'loss':
                metric_value = history['val_loss'][-1]
            else:
                metric_value = history[f'val_{self.metric}'][-1]
            
            # Report intermediate values for pruning
            for epoch in range(len(history['val_f2'])):
                intermediate_value = history['val_f2'][epoch]
                trial.report(intermediate_value, epoch)
                
                # Prune trial if unpromising
                if trial.should_prune():
                    self.logger.info(f"Trial {trial.number} pruned at epoch {epoch+1}")
                    raise optuna.TrialPruned()
        
        except Exception as e:
            self.logger.error(f"Error in trial {trial.number}: {str(e)}")
            raise
        
        return metric_value
    
    def run(self):
        """Run hyperparameter optimization and return best parameters."""
        self.logger.info(f"Starting hyperparameter optimization with {self.n_trials} trials")
        
        # Create study
        storage_name = self.config.get('hyperparameter_search.storage', None)
        study_name = self.config.get('hyperparameter_search.study_name', self.experiment_name)
        
        # Create pruner and sampler
        pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=5)
        sampler = TPESampler(seed=self.random_state)
        
        # Create or load study
        self.study = optuna.create_study(
            study_name=study_name,
            storage=storage_name,
            load_if_exists=True,
            pruner=pruner,
            sampler=sampler,
            direction=self.direction
        )
        
        # Run optimization
        self.study.optimize(
            self._objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            show_progress_bar=True
        )
        
        # Get best parameters
        self.best_params = self.study.best_params
        self.best_value = self.study.best_value
        
        self.logger.info(f"Hyperparameter optimization completed")
        self.logger.info(f"Best parameters: {self.best_params}")
        self.logger.info(f"Best {self.metric}: {self.best_value}")
        
        # Save results
        self._save_results()
        
        # Create best model
        self._create_best_model()
        
        return self.best_params
    
    def _save_results(self):
        """Save optimization results."""
        save_dir = Path(self.config.get('logging.save_dir', 'models'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save study
        study_path = save_dir / f"{self.experiment_name}_study.pkl"
        joblib.dump(self.study, study_path)
        
        # Save best parameters
        params_path = save_dir / f"{self.experiment_name}_best_params.yaml"
        with open(params_path, 'w') as f:
            yaml.dump(self.best_params, f)
        
        # Plot optimization history
        fig = optuna.visualization.plot_optimization_history(self.study)
        fig.write_image(str(save_dir / f"{self.experiment_name}_optimization_history.png"))
        
        # Plot parameter importances
        fig = optuna.visualization.plot_param_importances(self.study)
        fig.write_image(str(save_dir / f"{self.experiment_name}_param_importances.png"))
        
        # Plot slice plots for important parameters
        for param in self.best_params.keys():
            try:
                fig = optuna.visualization.plot_slice(self.study, params=[param])
                fig.write_image(str(save_dir / f"{self.experiment_name}_slice_{param}.png"))
            except Exception as e:
                self.logger.warning(f"Could not create slice plot for {param}: {str(e)}")
    
    def _create_best_model(self):
        """Create model with best parameters."""
        # Extract model type and parameters
        model_type = self.best_params.get('model_type', self.config.get('model.type', 'deepmotor'))
        
        # Get base parameters for the model
        model_params = get_model_parameters(model_type).copy()
        
        # Update with best parameters
        for key, value in self.best_params.items():
            if key in model_params:
                model_params[key] = value
        
        # Create model
        self.best_model = get_model(model_type, **model_params)
        self.best_model = self.best_model.to(self.device)
        
        return self.best_model
    
    def create_config_with_best_params(self):
        """Create a new configuration with the best parameters."""
        if self.best_params is None:
            raise ValueError("No best parameters available. Run optimization first.")
        
        # Create new configuration
        best_config = ConfigManager(default_config=self.config.config)
        
        # Extract model type
        model_type = self.best_params.get('model_type', self.config.get('model.type', 'deepmotor'))
        best_config.set('model.type', model_type)
        
        # Update model parameters
        model_params = get_model_parameters(model_type)
        for key in model_params.keys():
            if key in self.best_params:
                best_config.set(f'model.{key}', self.best_params[key])
        
        # Update training parameters
        training_params = [
            'learning_rate', 'optimizer', 'weight_decay', 'lr_scheduler',
            'cls_weight', 'reg_weight', 'batch_size'
        ]
        
        for param in training_params:
            if param in self.best_params:
                best_config.set(f'training.{param}', self.best_params[param])
        
        return best_config
    
    def train_final_model(self):
        """Train a final model with the best parameters on the full dataset."""
        if self.best_params is None:
            raise ValueError("No best parameters available. Run optimization first.")
        
        self.logger.info("Training final model with best parameters")
        
        # Create configuration with best parameters
        best_config = self.create_config_with_best_params()
        
        # Create data loaders
        train_loader = DataLoader(
            self.dataset,
            batch_size=best_config.get('training.batch_size', 4),
            shuffle=True,
            num_workers=best_config.get('data.num_workers', 4),
            pin_memory=True
        )
        
        # Set experiment name for final model
        final_experiment_name = f"{self.experiment_name}_final"
        best_config.set('logging.experiment_name', final_experiment_name)
        
        # Create trainer
        trainer = MotorTrainer(self.best_model, best_config, self.device)
        
        # Train model
        history = trainer.train(
            train_loader=train_loader,
            val_loader=None,  # No validation set for final training
            compute_f2_func=self.compute_f2_func,
            num_epochs=best_config.get('training.num_epochs', 30)
        )
        
        self.logger.info("Final model training completed")
        
        return trainer, history