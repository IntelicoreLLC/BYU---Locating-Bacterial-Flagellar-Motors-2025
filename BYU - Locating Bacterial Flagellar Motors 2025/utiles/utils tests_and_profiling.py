import os
import time
import numpy as np
import torch
import torch.nn as nn
import unittest
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import logging
from tqdm import tqdm

# Import project modules
from utils.config_manager import ConfigManager
from models.model_registry import get_model, get_model_parameters
from data.datasets import RobustTomogramDataset, ResizeWithMotorCoordinates, ToTensor
from data.augmentation import RandomFlip, RandomRotation3D
from training.trainer import MotorTrainer

class ModelPerformanceTester:
    """
    Test model performance, runtime, and correctness.
    
    Features:
    - Runtime profiling
    - Parameter counting
    - Memory usage analysis
    - Correctness tests
    - Submission validation
    """
    
    def __init__(self, model=None, device=None, logger=None):
        """
        Initialize tester.
        
        Args:
            model: PyTorch model
            device: Device to run on
            logger: Logger for recording results
        """
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.logger = logger or logging.getLogger('model_tester')
    
    def set_model(self, model):
        """Set the model to test."""
        self.model = model
        return self
    
    def count_parameters(self):
        """Count the number of parameters in the model."""
        if self.model is None:
            raise ValueError("Model not set")
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        result = {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'non_trainable_params': total_params - trainable_params,
            'param_size_mb': total_params * 4 / (1024 * 1024)  # 4 bytes per float32 parameter
        }
        
        self.logger.info(f"Model parameters: {result['total_params']:,} total, {result['trainable_params']:,} trainable")
        self.logger.info(f"Parameter size: {result['param_size_mb']:.2f} MB")
        
        return result
    
    def test_forward_pass(self, input_shape=(1, 1, 64, 64, 64)):
        """Test forward pass with random input."""
        if self.model is None:
            raise ValueError("Model not set")
        
        self.model.eval()
        
        # Create random input
        x = torch.randn(input_shape).to(self.device)
        
        # Run forward pass
        with torch.no_grad():
            try:
                start_time = time.time()
                outputs = self.model(x)
                forward_time = time.time() - start_time
                
                # Check outputs
                has_motor = None
                motor_loc = None
                
                if isinstance(outputs, tuple):
                    if len(outputs) >= 2:
                        has_motor, motor_loc = outputs[:2]
                
                result = {
                    'forward_time': forward_time,
                    'has_motor_shape': has_motor.shape if has_motor is not None else None,
                    'motor_loc_shape': motor_loc.shape if motor_loc is not None else None,
                    'success': True
                }
                
                self.logger.info(f"Forward pass test successful: {forward_time*1000:.2f} ms")
                
                return result
            except Exception as e:
                self.logger.error(f"Forward pass test failed: {str(e)}")
                return {
                    'forward_time': None,
                    'has_motor_shape': None,
                    'motor_loc_shape': None,
                    'success': False,
                    'error': str(e)
                }
    
    def profile_inference_time(self, data_loader, num_batches=10, use_amp=False):
        """
        Profile inference time on a dataset.
        
        Args:
            data_loader: DataLoader for test data
            num_batches: Number of batches to run (or None for all)
            use_amp: Whether to use automatic mixed precision
        
        Returns:
            dict: Profiling results
        """
        if self.model is None:
            raise ValueError("Model not set")
        
        self.model.eval()
        
        # Track timings
        batch_times = []
        
        # Set up AMP if requested
        if use_amp:
            from torch.cuda.amp import autocast
        
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if num_batches is not None and i >= num_batches:
                    break
                
                # Move data to device
                data = batch['data'].to(self.device)
                
                # Warm up
                if i == 0:
                    if use_amp:
                        with autocast():
                            if hasattr(self.model, 'final'):  # Model with heatmap output
                                _, _, _ = self.model(data)
                            else:
                                _, _ = self.model(data)
                    else:
                        if hasattr(self.model, 'final'):  # Model with heatmap output
                            _, _, _ = self.model(data)
                        else:
                            _, _ = self.model(data)
                    
                    # Synchronize GPU
                    if self.device.type == 'cuda':
                        torch.cuda.synchronize()
                
                # Time forward pass
                start_time = time.time()
                
                if use_amp:
                    with autocast():
                        if hasattr(self.model, 'final'):  # Model with heatmap output
                            _, _, _ = self.model(data)
                        else:
                            _, _ = self.model(data)
                else:
                    if hasattr(self.model, 'final'):  # Model with heatmap output
                        _, _, _ = self.model(data)
                    else:
                        _, _ = self.model(data)
                
                # Synchronize GPU
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                batch_time = time.time() - start_time
                batch_times.append(batch_time)
        
        # Calculate statistics
        batch_times = np.array(batch_times)
        
        result = {
            'mean_time': batch_times.mean(),
            'median_time': np.median(batch_times),
            'min_time': batch_times.min(),
            'max_time': batch_times.max(),
            'std_time': batch_times.std(),
            'total_time': batch_times.sum(),
            'num_batches': len(batch_times),
            'batch_size': data_loader.batch_size,
            'samples_per_second': data_loader.batch_size / batch_times.mean()
        }
        
        self.logger.info(f"Inference profiling: {result['samples_per_second']:.2f} samples/sec, "
                         f"{result['mean_time']*1000:.2f} ms/batch")
        
        return result
    
    def measure_memory_usage(self, input_shape=(1, 1, 64, 64, 64)):
        """Measure memory usage during inference."""
        if self.model is None:
            raise ValueError("Model not set")
        
        if self.device.type != 'cuda':
            self.logger.warning("Memory usage measurement only available on CUDA devices")
            return {
                'success': False,
                'error': 'Not a CUDA device'
            }
        
        self.model.eval()
        
        # Create random input
        x = torch.randn(input_shape).to(self.device)
        
        # Clear cache
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        
        # Record memory before
        memory_before = torch.cuda.memory_allocated(self.device)
        
        # Run forward pass
        with torch.no_grad():
            try:
                if hasattr(self.model, 'final'):  # Model with heatmap output
                    _, _, _ = self.model(x)
                else:
                    _, _ = self.model(x)
                
                # Record memory after
                memory_after = torch.cuda.memory_allocated(self.device)
                memory_peak = torch.cuda.max_memory_allocated(self.device)
                
                result = {
                    'memory_before_mb': memory_before / (1024 * 1024),
                    'memory_after_mb': memory_after / (1024 * 1024),
                    'memory_peak_mb': memory_peak / (1024 * 1024),
                    'memory_used_mb': (memory_after - memory_before) / (1024 * 1024),
                    'success': True
                }
                
                self.logger.info(f"Memory usage: {result['memory_used_mb']:.2f} MB, Peak: {result['memory_peak_mb']:.2f} MB")
                
                return result
            except Exception as e:
                self.logger.error(f"Memory usage measurement failed: {str(e)}")
                return {
                    'success': False,
                    'error': str(e)
                }
    
    def estimate_competition_runtime(self, data_loader, test_size=100):
        """
        Estimate total runtime for competition dataset.
        
        Args:
            data_loader: DataLoader for test data
            test_size: Number of files in competition test set
        
        Returns:
            dict: Estimated runtime
        """
        # Run profiling
        profile_result = self.profile_inference_time(data_loader)
        
        # Calculate estimated runtime
        batch_size = data_loader.batch_size
        time_per_sample = profile_result['mean_time'] / batch_size
        
        estimated_time = test_size * time_per_sample
        
        result = {
            'time_per_sample': time_per_sample,
            'estimated_time': estimated_time,
            'estimated_time_minutes': estimated_time / 60,
            'estimated_time_hours': estimated_time / 3600,
            'test_size': test_size
        }
        
        self.logger.info(f"Estimated competition runtime: {result['estimated_time_hours']:.2f} hours "
                         f"({result['estimated_time_minutes']:.2f} minutes)")
        
        return result

class SubmissionValidator:
    """Validate submission format and content."""
    
    def __init__(self, logger=None):
        """
        Initialize validator.
        
        Args:
            logger: Logger for recording results
        """
        self.logger = logger or logging.getLogger('submission_validator')
    
    def validate_submission(self, submission_path):
        """
        Validate submission file.
        
        Args:
            submission_path: Path to submission file
        
        Returns:
            dict: Validation results
        """
        self.logger.info(f"Validating submission: {submission_path}")
        
        try:
            # Load submission file
            submission = pd.read_csv(submission_path)
            
            # Check required columns
            required_columns = ['tomo_id', 'Motor axis 0', 'Motor axis 1', 'Motor axis 2']
            missing_columns = [col for col in required_columns if col not in submission.columns]
            
            if missing_columns:
                self.logger.error(f"Missing columns: {missing_columns}")
                return {
                    'success': False,
                    'error': f"Missing columns: {missing_columns}"
                }
            
            # Check for duplicates
            duplicates = submission['tomo_id'].duplicated()
            if duplicates.any():
                duplicate_ids = submission.loc[duplicates, 'tomo_id'].values
                self.logger.error(f"Duplicate tomo_ids: {duplicate_ids}")
                return {
                    'success': False,
                    'error': f"Duplicate tomo_ids: {duplicate_ids[:10]}"
                }
            
            # Check for invalid values
            invalid_coords = (
                (submission['Motor axis 0'] != -1) &
                (submission['Motor axis 1'] == -1 | submission['Motor axis 2'] == -1)
            ) | (
                (submission['Motor axis 0'] == -1) &
                (submission['Motor axis 1'] != -1 | submission['Motor axis 2'] != -1)
            )
            
            if invalid_coords.any():
                invalid_ids = submission.loc[invalid_coords, 'tomo_id'].values
                self.logger.error(f"Invalid coordinates: {invalid_ids}")
                return {
                    'success': False,
                    'error': f"Invalid coordinates: {invalid_ids[:10]}"
                }
            
            # Count predictions
            total_predictions = len(submission)
            motor_present = (submission['Motor axis 0'] != -1).sum()
            motor_absent = total_predictions - motor_present
            
            # Validation passed
            result = {
                'success': True,
                'total_predictions': total_predictions,
                'motor_present': motor_present,
                'motor_absent': motor_absent,
                'motor_present_pct': motor_present / total_predictions * 100
            }
            
            self.logger.info(f"Validation passed: {result['total_predictions']} predictions, "
                             f"{result['motor_present']} motors ({result['motor_present_pct']:.2f}%)")
            
            return result
        
        except Exception as e:
            self.logger.error(f"Validation failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def compare_submissions(self, submission1_path, submission2_path):
        """
        Compare two submission files.
        
        Args:
            submission1_path: Path to first submission file
            submission2_path: Path to second submission file
        
        Returns:
            dict: Comparison results
        """
        self.logger.info(f"Comparing submissions: {submission1_path} vs {submission2_path}")
        
        try:
            # Validate both submissions
            validation1 = self.validate_submission(submission1_path)
            validation2 = self.validate_submission(submission2_path)
            
            if not validation1['success'] or not validation2['success']:
                return {
                    'success': False,
                    'error': 'Validation failed for one or both submissions'
                }
            
            # Load submissions
            submission1 = pd.read_csv(submission1_path)
            submission2 = pd.read_csv(submission2_path)
            
            # Merge submissions
            merged = pd.merge(
                submission1, submission2,
                on='tomo_id',
                suffixes=('_1', '_2')
            )
            
            # Check for missing entries
            missing_in_1 = set(submission2['tomo_id']) - set(submission1['tomo_id'])
            missing_in_2 = set(submission1['tomo_id']) - set(submission2['tomo_id'])
            
            # Compare motor presence
            motor_1 = merged['Motor axis 0_1'] != -1
            motor_2 = merged['Motor axis 0_2'] != -1
            
            agreement = motor_1 == motor_2
            disagreement = ~agreement
            
            # Calculate distances for samples where both have motors
            both_have_motor = motor_1 & motor_2
            distances = np.sqrt(
                (merged.loc[both_have_motor, 'Motor axis 0_1'] - merged.loc[both_have_motor, 'Motor axis 0_2']) ** 2 +
                (merged.loc[both_have_motor, 'Motor axis 1_1'] - merged.loc[both_have_motor, 'Motor axis 1_2']) ** 2 +
                (merged.loc[both_have_motor, 'Motor axis 2_1'] - merged.loc[both_have_motor, 'Motor axis 2_2']) ** 2
            )
            
            # Compute results
            result = {
                'success': True,
                'total_compared': len(merged),
                'missing_in_1': len(missing_in_1),
                'missing_in_2': len(missing_in_2),
                'agreement': agreement.sum(),
                'agreement_pct': agreement.mean() * 100,
                'agreement_motor_present': (motor_1 & motor_2).sum(),
                'agreement_motor_absent': (~motor_1 & ~motor_2).sum(),
                'disagreement': disagreement.sum(),
                'disagreement_pct': disagreement.mean() * 100,
                'only_in_1': (motor_1 & ~motor_2).sum(),
                'only_in_2': (~motor_1 & motor_2).sum(),
                'median_distance': np.median(distances) if len(distances) > 0 else None,
                'mean_distance': np.mean(distances) if len(distances) > 0 else None,
                'max_distance': np.max(distances) if len(distances) > 0 else None,
                'min_distance': np.min(distances) if len(distances) > 0 else None
            }
            
            self.logger.info(f"Comparison results: {result['agreement_pct']:.2f}% agreement, "
                             f"{result['disagreement_pct']:.2f}% disagreement")
            
            if result['median_distance'] is not None:
                self.logger.info(f"Median distance between matching motors: {result['median_distance']:.2f}")
            
            return result
        
        except Exception as e:
            self.logger.error(f"Comparison failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def merge_submissions(self, submissions, output_path, method='majority'):
        """
        Merge multiple submissions.
        
        Args:
            submissions: List of submission file paths
            output_path: Path to save merged submission
            method: Merging method ('majority', 'average', 'weighted')
        
        Returns:
            dict: Merging results
        """
        self.logger.info(f"Merging {len(submissions)} submissions using {method} method")
        
        try:
            # Validate all submissions
            all_valid = True
            dfs = []
            
            for submission_path in submissions:
                validation = self.validate_submission(submission_path)
                if not validation['success']:
                    all_valid = False
                    self.logger.error(f"Validation failed for {submission_path}")
                else:
                    dfs.append(pd.read_csv(submission_path))
            
            if not all_valid:
                return {
                    'success': False,
                    'error': 'Validation failed for one or more submissions'
                }
            
            # Get all unique tomo_ids
            all_ids = set()
            for df in dfs:
                all_ids.update(df['tomo_id'])
            
            # Initialize merged submission
            merged = pd.DataFrame({'tomo_id': list(all_ids)})
            
            # Apply merging method
            if method == 'majority':
                # Majority voting
                all_has_motor = {}
                all_coordinates = {tomo_id: [] for tomo_id in all_ids}
                
                for df in dfs:
                    for _, row in df.iterrows():
                        tomo_id = row['tomo_id']
                        has_motor = row['Motor axis 0'] != -1
                        
                        if tomo_id not in all_has_motor:
                            all_has_motor[tomo_id] = []
                        
                        all_has_motor[tomo_id].append(has_motor)
                        
                        if has_motor:
                            all_coordinates[tomo_id].append([
                                row['Motor axis 0'],
                                row['Motor axis 1'],
                                row['Motor axis 2']
                            ])
                
                # Apply majority voting
                for tomo_id in all_ids:
                    votes = all_has_motor.get(tomo_id, [])
                    has_motor = sum(votes) > len(votes) / 2
                    
                    if has_motor and all_coordinates[tomo_id]:
                        # Average coordinates
                        coords = np.mean(all_coordinates[tomo_id], axis=0)
                        
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 0'] = coords[0]
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 1'] = coords[1]
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 2'] = coords[2]
                    else:
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 0'] = -1
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 1'] = -1
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 2'] = -1
            
            elif method == 'average':
                # Average probabilities
                all_probs = {tomo_id: [] for tomo_id in all_ids}
                all_coordinates = {tomo_id: [] for tomo_id in all_ids}
                
                for df in dfs:
                    for _, row in df.iterrows():
                        tomo_id = row['tomo_id']
                        has_motor = row['Motor axis 0'] != -1
                        
                        # Use binary probabilities
                        all_probs[tomo_id].append(1.0 if has_motor else 0.0)
                        
                        if has_motor:
                            all_coordinates[tomo_id].append([
                                row['Motor axis 0'],
                                row['Motor axis 1'],
                                row['Motor axis 2']
                            ])
                
                # Apply averaging
                for tomo_id in all_ids:
                    probs = all_probs.get(tomo_id, [])
                    avg_prob = np.mean(probs) if probs else 0.0
                    has_motor = avg_prob > 0.5
                    
                    if has_motor and all_coordinates[tomo_id]:
                        # Average coordinates
                        coords = np.mean(all_coordinates[tomo_id], axis=0)
                        
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 0'] = coords[0]
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 1'] = coords[1]
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 2'] = coords[2]
                    else:
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 0'] = -1
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 1'] = -1
                        merged.loc[merged['tomo_id'] == tomo_id, 'Motor axis 2'] = -1
            
            # Save merged submission
            merged.to_csv(output_path, index=False)
            
            # Count predictions
            total_predictions = len(merged)
            motor_present = (merged['Motor axis 0'] != -1).sum()
            motor_absent = total_predictions - motor_present
            
            # Merging results
            result = {
                'success': True,
                'total_predictions': total_predictions,
                'motor_present': motor_present,
                'motor_absent': motor_absent,
                'motor_present_pct': motor_present / total_predictions * 100,
                'output_path': output_path
            }
            
            self.logger.info(f"Merging completed: {result['total_predictions']} predictions, "
                             f"{result['motor_present']} motors ({result['motor_present_pct']:.2f}%)")
            
            return result
        
        except Exception as e:
            self.logger.error(f"Merging failed: {str(e)}")
            return {
                'success': False,
                'error': str(e)
            }

# Run unit tests
class ModelTests(unittest.TestCase):
    """Unit tests for model functionality."""
    
    def setUp(self):
        """Set up test case."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create a simple model for testing
        self.model_type = 'basic'
        self.model_params = get_model_parameters(self.model_type)
        self.model = get_model(self.model_type, **self.model_params)
        self.model.to(self.device)
    
    def test_model_creation(self):
        """Test that model can be created."""
        model = get_model(self.model_type, **self.model_params)
        self.assertIsNotNone(model)
    
    def test_forward_pass(self):
        """Test forward pass with random input."""
        self.model.eval()
        x = torch.randn(2, 1, 64, 64, 64).to(self.device)
        
        with torch.no_grad():
            has_motor, motor_loc = self.model(x)
        
        self.assertEqual(has_motor.shape, (2,))
        self.assertEqual(motor_loc.shape, (2, 3))
        
        # Check value ranges
        self.assertTrue(torch.all(has_motor >= 0))
        self.assertTrue(torch.all(has_motor <= 1))
    
    def test_model_trainable(self):
        """Test that model is trainable."""
        self.model.train()
        x = torch.randn(2, 1, 64, 64, 64).to(self.device)
        
        # Test with dummy target
        has_motor_target = torch.tensor([0., 1.]).to(self.device)
        motor_loc_target = torch.tensor([[-1., -1., -1.], [32., 32., 32.]]).to(self.device)
        
        # Forward pass
        has_motor, motor_loc = self.model(x)
        
        # Compute loss
        loss = nn.BCELoss()(has_motor, has_motor_target) + \
               nn.MSELoss()(motor_loc, motor_loc_target)
        
        # Check that gradients are computed
        loss.backward()
        
        # Check that gradients exist
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad)
                self.assertFalse(torch.all(param.grad == 0))

if __name__ == '__main__':
    # Run unit tests
    unittest.main()