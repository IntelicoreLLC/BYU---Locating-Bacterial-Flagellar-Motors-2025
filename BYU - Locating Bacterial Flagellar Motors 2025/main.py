#!/usr/bin/env python3

import os
import sys
import argparse
import logging
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import yaml

# Import project modules
from utils.config_manager import ConfigManager, create_argparser, get_config_from_args
from models.model_registry import get_model, get_model_parameters
from data.datasets import RobustTomogramDataset, ResizeWithMotorCoordinates, ToTensor
from data.augmentation import (
    RandomFlip, RandomRotation3D, RandomNoiseInjection, 
    RandomIntensityScale, AdaptiveContrastEnhancement, Compose
)
from training.trainer import MotorTrainer
from training.cross_validation import CrossValidation
from training.hyperparameter_search import HyperparameterOptimizer
from inference.ensemble import EnsembleModel

def setup_logging(log_dir, experiment_name):
    """Set up logging for the experiment."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(experiment_name)
    logger.setLevel(logging.INFO)
    
    # Create file handler
    fh = logging.FileHandler(log_dir / f"{experiment_name}.log")
    fh.setLevel(logging.INFO)
    
    # Create console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger

def compute_f2_score(y_true, y_pred, threshold=1000):
    """
    Compute F2 score for motor detection.
    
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

def create_data_loaders(config, transforms=None):
    """Create data loaders for training, validation, and testing."""
    logger = logging.getLogger(config.get('logging.experiment_name', 'default'))
    
    # Set up transforms
    if transforms is None:
        # Default transforms
        if config.get('data.use_augmentation', True):
            train_transforms = Compose([
                ResizeWithMotorCoordinates(output_size=(
                    config.get('data.input_size', 64),
                    config.get('data.input_size', 64),
                    config.get('data.input_size', 64)
                )),
                RandomFlip(p=0.5),
                RandomRotation3D(p=0.5),
                RandomNoiseInjection(p=0.3),
                RandomIntensityScale(p=0.3),
                ToTensor()
            ])
        else:
            train_transforms = Compose([
                ResizeWithMotorCoordinates(output_size=(
                    config.get('data.input_size', 64),
                    config.get('data.input_size', 64),
                    config.get('data.input_size', 64)
                )),
                ToTensor()
            ])
        
        val_transforms = Compose([
            ResizeWithMotorCoordinates(output_size=(
                config.get('data.input_size', 64),
                config.get('data.input_size', 64),
                config.get('data.input_size', 64)
            )),
            ToTensor()
        ])
    else:
        train_transforms, val_transforms = transforms
    
    # Create datasets
    train_dataset = RobustTomogramDataset(
        root_dir=config.get('data.train_dir', 'data/train'),
        label_file=config.get('data.label_file', 'data/train_labels.csv'),
        transform=train_transforms,
        is_test=False,
        precompute=config.get('data.precompute', False),
        cache_dir=config.get('data.cache_dir', None),
        filter_invalid=config.get('data.filter_invalid', True),
        verbose=True
    )
    
    # Split into train and validation
    train_size = int((1 - config.get('data.val_split', 0.2)) * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    from torch.utils.data import random_split
    
    train_subset, val_subset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.get('data.random_seed', 42))
    )
    
    # Override transform for validation subset
    val_dataset = RobustTomogramDataset(
        root_dir=config.get('data.train_dir', 'data/train'),
        label_file=config.get('data.label_file', 'data/train_labels.csv'),
        transform=val_transforms,
        is_test=False,
        precompute=config.get('data.precompute', False),
        cache_dir=config.get('data.cache_dir', None),
        filter_invalid=config.get('data.filter_invalid', True),
        verbose=True
    )
    
    # Get indices from val_subset to create a proper validation dataset
    val_indices = val_subset.indices
    from torch.utils.data import Subset
    val_dataset = Subset(val_dataset, val_indices)
    
    # Create test dataset if test directory exists
    test_dir = config.get('data.test_dir', 'data/test')
    test_dataset = None
    
    if Path(test_dir).exists():
        test_dataset = RobustTomogramDataset(
            root_dir=test_dir,
            transform=val_transforms,
            is_test=True,
            precompute=config.get('data.precompute', False),
            cache_dir=config.get('data.cache_dir', None),
            filter_invalid=False,
            verbose=True
        )
    
    logger.info(f"Created datasets: {len(train_subset)} train, {len(val_dataset)} validation")
    if test_dataset:
        logger.info(f"Test dataset: {len(test_dataset)} samples")
    
    # Create data loaders
    train_loader = DataLoader(
        train_subset,
        batch_size=config.get('data.batch_size', 4),
        shuffle=True,
        num_workers=config.get('data.num_workers', 4),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.get('data.batch_size', 4),
        shuffle=False,
        num_workers=config.get('data.num_workers', 4),
        pin_memory=True
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.get('data.batch_size', 4),
            shuffle=False,
            num_workers=config.get('data.num_workers', 4),
            pin_memory=True
        )
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'train_dataset': train_subset,
        'val_dataset': val_dataset,
        'test_dataset': test_dataset
    }

def train_model(config, data_loaders=None):
    """Train a model with the given configuration."""
    logger = logging.getLogger(config.get('logging.experiment_name', 'default'))
    logger.info("Starting model training")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Set random seed
    torch.manual_seed(config.get('random_seed', 42))
    np.random.seed(config.get('random_seed', 42))
    
    # Create data loaders if not provided
    if data_loaders is None:
        data_loaders = create_data_loaders(config)
    
    train_loader = data_loaders['train_loader']
    val_loader = data_loaders['val_loader']
    
    # Create model
    model_type = config.get('model.type', 'deepmotor')
    model_params = get_model_parameters(model_type)
    
    # Update model parameters from config
    for key, value in config.config.items():
        if key.startswith('model.') and key != 'model.type':
            param_key = key.replace('model.', '')
            if param_key in model_params:
                model_params[param_key] = value
    
    model = get_model(model_type, **model_params)
    model = model.to(device)
    
    logger.info(f"Created {model_type} model with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Create trainer
    trainer = MotorTrainer(model, config, device)
    
    # Train model
    start_time = time.time()
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        compute_f2_func=compute_f2_score,
        num_epochs=config.get('training.num_epochs', 30)
    )
    training_time = time.time() - start_time
    
    logger.info(f"Model training completed in {training_time:.2f} seconds")
    logger.info(f"Best validation F2 score: {trainer.best_f2:.4f} at epoch {trainer.best_epoch+1}")
    
    return trainer, history

def evaluate_model(trainer, data_loader):
    """Evaluate a trained model."""
    logger = logging.getLogger(trainer.experiment_name)
    logger.info("Evaluating model")
    
    # Evaluate model
    eval_metrics = trainer.evaluate(data_loader, compute_f2_score)
    
    logger.info(f"Evaluation results:")
    for metric, value in eval_metrics.items():
        logger.info(f"{metric}: {value:.4f}")
    
    return eval_metrics

def generate_predictions(trainer, data_loader, output_path=None):
    """Generate predictions for a test dataset."""
    logger = logging.getLogger(trainer.experiment_name)
    logger.info("Generating predictions")
    
    # Generate predictions
    predictions = trainer.predict(
        data_loader=data_loader,
        use_tta=trainer.config.get('inference.use_tta', False)
    )
    
    # Create DataFrame
    df = pd.DataFrame(predictions)
    
    # Save to CSV if output path is provided
    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")
    
    return df

def run_cross_validation(config, full_dataset=None):
    """Run cross-validation for model evaluation."""
    logger = logging.getLogger(config.get('logging.experiment_name', 'default'))
    logger.info("Starting cross-validation")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Set random seed
    torch.manual_seed(config.get('random_seed', 42))
    np.random.seed(config.get('random_seed', 42))
    
    # Create dataset if not provided
    if full_dataset is None:
        # Set up transforms
        transforms = Compose([
            ResizeWithMotorCoordinates(output_size=(
                config.get('data.input_size', 64),
                config.get('data.input_size', 64),
                config.get('data.input_size', 64)
            )),
            ToTensor()
        ])
        
        full_dataset = RobustTomogramDataset(
            root_dir=config.get('data.train_dir', 'data/train'),
            label_file=config.get('data.label_file', 'data/train_labels.csv'),
            transform=transforms,
            is_test=False,
            precompute=config.get('data.precompute', False),
            cache_dir=config.get('data.cache_dir', None),
            filter_invalid=config.get('data.filter_invalid', True),
            verbose=True
        )
    
    # Create cross-validation
    cv = CrossValidation(
        dataset=full_dataset,
        config=config,
        device=device,
        compute_f2_func=compute_f2_score
    )
    
    # Run cross-validation
    results = cv.run()
    
    # Plot results
    cv.plot_fold_histories()
    
    # Log results
    logger.info(f"Cross-validation completed with mean F2 score: {results['mean_f2']:.4f} ± {results['std_f2']:.4f}")
    
    # Create ensemble model
    ensemble = cv.create_ensemble()
    
    return cv, ensemble

def run_hyperparameter_optimization(config, full_dataset=None):
    """Run hyperparameter optimization."""
    logger = logging.getLogger(config.get('logging.experiment_name', 'default'))
    logger.info("Starting hyperparameter optimization")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Set random seed
    torch.manual_seed(config.get('random_seed', 42))
    np.random.seed(config.get('random_seed', 42))
    
    # Create dataset if not provided
    if full_dataset is None:
        # Set up transforms
        transforms = Compose([
            ResizeWithMotorCoordinates(output_size=(
                config.get('data.input_size', 64),
                config.get('data.input_size', 64),
                config.get('data.input_size', 64)
            )),
            ToTensor()
        ])
        
        full_dataset = RobustTomogramDataset(
            root_dir=config.get('data.train_dir', 'data/train'),
            label_file=config.get('data.label_file', 'data/train_labels.csv'),
            transform=transforms,
            is_test=False,
            precompute=config.get('data.precompute', False),
            cache_dir=config.get('data.cache_dir', None),
            filter_invalid=config.get('data.filter_invalid', True),
            verbose=True
        )
    
    # Create hyperparameter optimizer
    hpo = HyperparameterOptimizer(
        dataset=full_dataset,
        config=config,
        device=device,
        compute_f2_func=compute_f2_score
    )
    
    # Run hyperparameter optimization
    best_params = hpo.run()
    
    # Create best config
    best_config = hpo.create_config_with_best_params()
    
    # Train final model
    if config.get('hyperparameter_search.train_final', True):
        trainer, history = hpo.train_final_model()
    
    logger.info(f"Hyperparameter optimization completed with best {hpo.metric}: {hpo.best_value:.4f}")
    logger.info(f"Best parameters: {best_params}")
    
    return hpo, best_config

def create_ensemble_from_checkpoints(config, checkpoint_dir=None):
    """Create an ensemble model from multiple checkpoints."""
    logger = logging.getLogger(config.get('logging.experiment_name', 'default'))
    logger.info("Creating ensemble model from checkpoints")
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Get checkpoint directory
    if checkpoint_dir is None:
        checkpoint_dir = Path(config.get('logging.save_dir', 'models')) / config.get('logging.experiment_name', 'default') / 'checkpoints'
    
    # Create ensemble
    ensemble = EnsembleModel(
        checkpoint_dir=checkpoint_dir,
        model_type=config.get('model.type', 'deepmotor'),
        model_params=get_model_parameters(config.get('model.type', 'deepmotor')),
        device=device,
        ensemble_method=config.get('inference.ensemble_method', 'weighted_avg')
    )
    
    return ensemble

def main():
    """Main entry point for the script."""
    # Parse command-line arguments
    config = get_config_from_args()
    
    # Setup logging
    logger = setup_logging(
        config.get('logging.log_dir', 'logs'),
        config.get('logging.experiment_name', 'default')
    )
    
    logger.info(f"Starting {config.get('mode', 'train')} mode")
    
    # Handle different modes
    if config.get('mode') == 'train':
        # Train a model
        trainer, history = train_model(config)
        
        # Evaluate on validation set
        data_loaders = create_data_loaders(config)
        eval_metrics = evaluate_model(trainer, data_loaders['val_loader'])
        
        # Generate predictions for test set if available
        if data_loaders['test_loader'] is not None:
            output_path = config.get('output_file', 'predictions.csv')
            predictions = generate_predictions(trainer, data_loaders['test_loader'], output_path)
    
    elif config.get('mode') == 'evaluate':
        # Evaluate a trained model
        logger.info("Loading model for evaluation")
        
        # Create data loaders
        data_loaders = create_data_loaders(config)
        
        # Create model
        model_type = config.get('model.type', 'deepmotor')
        model_params = get_model_parameters(model_type)
        
        # Update model parameters from config
        for key, value in config.config.items():
            if key.startswith('model.') and key != 'model.type':
                param_key = key.replace('model.', '')
                if param_key in model_params:
                    model_params[param_key] = value
        
        model = get_model(model_type, **model_params)
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
        model = model.to(device)
        
        # Create trainer
        trainer = MotorTrainer(model, config, device)
        
        # Load checkpoint
        checkpoint_path = config.get('checkpoint')
        if checkpoint_path:
            trainer.load_checkpoint(checkpoint_path)
        else:
            trainer.load_checkpoint(load_best=True)
        
        # Evaluate on validation set
        eval_metrics = evaluate_model(trainer, data_loaders['val_loader'])
    
    elif config.get('mode') == 'predict':
        # Generate predictions for test set
        logger.info("Loading model for prediction")
        
        # Create data loaders
        data_loaders = create_data_loaders(config)
        
        # Create model
        model_type = config.get('model.type', 'deepmotor')
        model_params = get_model_parameters(model_type)
        
        # Update model parameters from config
        for key, value in config.config.items():
            if key.startswith('model.') and key != 'model.type':
                param_key = key.replace('model.', '')
                if param_key in model_params:
                    model_params[param_key] = value
        
        model = get_model(model_type, **model_params)
        
        # Set device
        device = torch.device('cuda' if torch.cuda.is_available() and config.get('use_gpu', True) else 'cpu')
        model = model.to(device)
        
        # Create trainer
        trainer = MotorTrainer(model, config, device)
        
        # Load checkpoint
        checkpoint_path = config.get('checkpoint')
        if checkpoint_path:
            trainer.load_checkpoint(checkpoint_path)
        else:
            trainer.load_checkpoint(load_best=True)
        
        # Generate predictions for test set
        output_path = config.get('output_file', 'predictions.csv')
        predictions = generate_predictions(trainer, data_loaders['test_loader'], output_path)
    
    elif config.get('mode') == 'cv':
        # Run cross-validation
        cv, ensemble = run_cross_validation(config)
        
        # Optionally create and save ensemble predictions
        if config.get('cross_validation.create_ensemble', True):
            # Create data loaders
            data_loaders = create_data_loaders(config)
            
            # Train meta-model if using stacking
            if config.get('inference.ensemble_method', 'weighted_avg') == 'stacking':
                ensemble.fit_meta_model(data_loaders['val_loader'])
            
            # Generate predictions for test set
            output_path = config.get('output_file', 'ensemble_predictions.csv')
            if data_loaders['test_loader'] is not None:
                predictions = ensemble.predict(
                    data_loaders['test_loader'],
                    use_tta=config.get('inference.use_tta', False)
                )
                pd.DataFrame(predictions).to_csv(output_path, index=False)
    
    elif config.get('mode') == 'hpo':
        # Run hyperparameter optimization
        hpo, best_config = run_hyperparameter_optimization(config)
        
        # Save best config
        best_config_path = Path(config.get('logging.save_dir', 'models')) / f"{config.get('logging.experiment_name', 'default')}_best_config.yaml"
        best_config.save_config(best_config_path)
    
    elif config.get('mode') == 'ensemble':
        # Create ensemble from multiple checkpoints
        ensemble = create_ensemble_from_checkpoints(config)
        
        # Create data loaders
        data_loaders = create_data_loaders(config)
        
        # Train meta-model if using stacking
        if config.get('inference.ensemble_method', 'weighted_avg') == 'stacking':
            ensemble.fit_meta_model(data_loaders['val_loader'])
        
        # Generate predictions for test set
        output_path = config.get('output_file', 'ensemble_predictions.csv')
        if data_loaders['test_loader'] is not None:
            predictions = ensemble.predict(
                data_loaders['test_loader'],
                use_tta=config.get('inference.use_tta', False)
            )
            pd.DataFrame(predictions).to_csv(output_path, index=False)
    
    else:
        logger.error(f"Unsupported mode: {config.get('mode')}")
        return 1
    
    logger.info("Done")
    return 0

if __name__ == '__main__':
    sys.exit(main())