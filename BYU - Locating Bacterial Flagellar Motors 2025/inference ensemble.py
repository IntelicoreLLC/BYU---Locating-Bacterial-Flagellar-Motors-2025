import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import logging
from tqdm import tqdm
from pathlib import Path
import glob

from models.model_registry import get_model, get_model_parameters
from data.augmentation import tta_predict

class EnsembleModel:
    """
    Ensemble of multiple models for improved predictions.
    
    Supports different ensemble methods:
    - average: Simple averaging of predictions
    - weighted_avg: Weighted averaging based on model performance
    - majority_vote: Majority voting for classification
    - stacking: Meta-model trained on base model predictions
    """
    
    def __init__(self, models=None, checkpoint_dir=None, model_type=None, model_params=None,
                 device=None, ensemble_method='weighted_avg', weights=None):
        """
        Initialize ensemble model.
        
        Args:
            models: List of pre-loaded models (optional)
            checkpoint_dir: Directory containing model checkpoints (optional)
            model_type: Type of models to load (if loading from checkpoints)
            model_params: Parameters for models (if loading from checkpoints)
            device: Device to run on
            ensemble_method: Method for ensembling predictions
            weights: Weights for each model (only for weighted_avg)
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.ensemble_method = ensemble_method
        self.weights = weights
        
        # Set up logging
        self.logger = logging.getLogger('ensemble')
        self.logger.setLevel(logging.INFO)
        
        # Load or use provided models
        if models is not None:
            self.models = models
        elif checkpoint_dir is not None:
            if model_type is None:
                raise ValueError("model_type must be specified when loading from checkpoints")
            
            self.models = self._load_models_from_checkpoints(
                checkpoint_dir, model_type, model_params
            )
        else:
            raise ValueError("Either models or checkpoint_dir must be provided")
        
        self.num_models = len(self.models)
        
        # Initialize default weights if not provided
        if self.weights is None and self.ensemble_method == 'weighted_avg':
            self.weights = [1.0 / self.num_models] * self.num_models
        
        # Set up meta-model for stacking if needed
        self.meta_model = None
        if self.ensemble_method == 'stacking':
            self.meta_model = self._create_meta_model()
        
        self.logger.info(f"Initialized ensemble with {self.num_models} models using {ensemble_method} method")
    
    def _load_models_from_checkpoints(self, checkpoint_dir, model_type, model_params):
        """Load models from checkpoint files."""
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_paths = list(checkpoint_dir.glob('**/*.pth'))
        
        if not checkpoint_paths:
            raise FileNotFoundError(f"No checkpoint files found in {checkpoint_dir}")
        
        self.logger.info(f"Loading {len(checkpoint_paths)} models from {checkpoint_dir}")
        
        models = []
        
        for checkpoint_path in tqdm(checkpoint_paths, desc="Loading models"):
            try:
                # Create model instance
                model_params = model_params or get_model_parameters(model_type)
                model = get_model(model_type, **model_params)
                
                # Load checkpoint
                checkpoint = torch.load(checkpoint_path, map_location=self.device)
                
                # Apply weights
                model.load_state_dict(checkpoint['model_state_dict'])
                
                # Move to device and set to eval mode
                model = model.to(self.device)
                model.eval()
                
                models.append(model)
                
                self.logger.debug(f"Loaded model from {checkpoint_path}")
            except Exception as e:
                self.logger.warning(f"Error loading model from {checkpoint_path}: {str(e)}")
        
        return models
    
    def _create_meta_model(self):
        """Create meta-model for stacking ensemble."""
        # A simple MLP for stacking
        meta_model = nn.Sequential(
            nn.Linear(self.num_models * 4, 32),  # Each base model produces 4 values (has_motor + 3 coordinates)
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 4)  # Output: has_motor + 3 coordinates
        )
        
        meta_model = meta_model.to(self.device)
        return meta_model
    
    def fit_meta_model(self, data_loader, compute_f2_func=None):
        """Train meta-model for stacking ensemble."""
        if self.ensemble_method != 'stacking':
            self.logger.warning("Meta-model training is only needed for stacking ensemble")
            return
        
        if self.meta_model is None:
            self.meta_model = self._create_meta_model()
        
        self.logger.info("Training meta-model for stacking ensemble")
        
        # Collect base model predictions
        X_meta = []
        y_meta = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Collecting base model predictions"):
                # Move data to device
                data = batch['data'].to(self.device)
                has_motor = batch['has_motor'].to(self.device)
                motor_loc = batch['motor_loc'].to(self.device)
                
                # Base model predictions
                batch_predictions = []
                for model in self.models:
                    if hasattr(model, 'final'):  # Model with heatmap output
                        has_motor_pred, motor_loc_pred, _ = model(data)
                    else:
                        has_motor_pred, motor_loc_pred = model(data)
                    
                    # Collect predictions
                    preds = torch.cat([has_motor_pred.unsqueeze(1), motor_loc_pred], dim=1)
                    batch_predictions.append(preds)
                
                # Stack predictions from all models
                X_batch = torch.cat(batch_predictions, dim=1)
                
                # Ground truth
                y_batch = torch.cat([has_motor.unsqueeze(1), motor_loc], dim=1)
                
                X_meta.append(X_batch)
                y_meta.append(y_batch)
        
        # Concatenate all batches
        X_meta = torch.cat(X_meta, dim=0)
        y_meta = torch.cat(y_meta, dim=0)
        
        # Create dataset for meta-model
        from torch.utils.data import TensorDataset, DataLoader
        meta_dataset = TensorDataset(X_meta, y_meta)
        meta_loader = DataLoader(meta_dataset, batch_size=32, shuffle=True)
        
        # Train meta-model
        optimizer = torch.optim.Adam(self.meta_model.parameters(), lr=1e-4)
        criterion = nn.MSELoss()
        
        self.meta_model.train()
        for epoch in range(30):
            epoch_loss = 0.0
            
            for X_batch, y_batch in meta_loader:
                # Zero gradients
                optimizer.zero_grad()
                
                # Forward pass
                outputs = self.meta_model(X_batch)
                
                # Compute loss
                loss = criterion(outputs, y_batch)
                
                # Backward pass and optimize
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item() * X_batch.size(0)
            
            epoch_loss = epoch_loss / len(meta_dataset)
            self.logger.debug(f"Epoch {epoch+1}/30, Loss: {epoch_loss:.6f}")
        
        self.logger.info("Meta-model training completed")
    
    def predict(self, data_loader, use_tta=False, return_individual=False):
        """
        Make predictions with the ensemble model.
        
        Args:
            data_loader: DataLoader for test data
            use_tta: Whether to use test-time augmentation
            return_individual: Whether to return individual model predictions
        
        Returns:
            predictions: List of predictions
        """
        ensemble_predictions = []
        individual_predictions = [] if return_individual else None
        
        # Create progress bar
        pbar = tqdm(data_loader, desc='Making ensemble predictions')
        
        with torch.no_grad():
            for batch in pbar:
                # Move data to device
                data = batch['data'].to(self.device)
                tomo_ids = batch['tomo_id']
                
                # Get predictions from each model
                batch_predictions = []
                
                for model_idx, model in enumerate(self.models):
                    # Forward pass
                    if use_tta:
                        has_motor_pred, motor_loc_pred = tta_predict(model, data, self.device)
                    else:
                        if hasattr(model, 'final'):  # Model with heatmap output
                            has_motor_pred, motor_loc_pred, _ = model(data)
                        else:
                            has_motor_pred, motor_loc_pred = model(data)
                    
                    # Store predictions
                    model_preds = []
                    
                    for i in range(len(tomo_ids)):
                        pred = {
                            'tomo_id': tomo_ids[i],
                            'has_motor_prob': float(has_motor_pred[i].cpu().numpy()),
                            'has_motor': float(has_motor_pred[i].cpu().numpy() > 0.5),
                            'motor_loc': motor_loc_pred[i].cpu().numpy()
                        }
                        model_preds.append(pred)
                    
                    batch_predictions.append(model_preds)
                
                # Combine predictions using the specified method
                if self.ensemble_method == 'average':
                    combined_preds = self._average_predictions(batch_predictions)
                elif self.ensemble_method == 'weighted_avg':
                    combined_preds = self._weighted_average_predictions(batch_predictions)
                elif self.ensemble_method == 'majority_vote':
                    combined_preds = self._majority_vote_predictions(batch_predictions)
                elif self.ensemble_method == 'stacking':
                    combined_preds = self._stacking_predictions(data)
                else:
                    raise ValueError(f"Unsupported ensemble method: {self.ensemble_method}")
                
                # Add to results
                ensemble_predictions.extend(combined_preds)
                
                # Store individual predictions if requested
                if return_individual:
                    for i in range(len(tomo_ids)):
                        individual_pred = {
                            'tomo_id': tomo_ids[i],
                            'model_predictions': [batch_predictions[m][i] for m in range(len(self.models))]
                        }
                        individual_predictions.append(individual_pred)
        
        if return_individual:
            return ensemble_predictions, individual_predictions
        else:
            return ensemble_predictions
    
    def _average_predictions(self, batch_predictions):
        """Average predictions from multiple models."""
        combined_preds = []
        
        # Process each sample in the batch
        for i in range(len(batch_predictions[0])):
            tomo_id = batch_predictions[0][i]['tomo_id']
            
            # Average has_motor probabilities
            has_motor_probs = np.array([
                batch_predictions[m][i]['has_motor_prob'] for m in range(self.num_models)
            ])
            avg_has_motor_prob = has_motor_probs.mean()
            avg_has_motor = avg_has_motor_prob > 0.5
            
            # Average motor locations
            motor_locs = np.array([
                batch_predictions[m][i]['motor_loc'] for m in range(self.num_models)
            ])
            
            # Only average locations for models that predict a motor
            if avg_has_motor:
                # Find models that predict a motor
                motor_present = has_motor_probs > 0.5
                
                if np.any(motor_present):
                    # Average only positive predictions
                    avg_motor_loc = motor_locs[motor_present].mean(axis=0)
                else:
                    # If no model predicts a motor, use average of all
                    avg_motor_loc = motor_locs.mean(axis=0)
            else:
                # No motor predicted
                avg_motor_loc = np.array([-1, -1, -1], dtype=np.float32)
            
            # Create combined prediction
            combined_pred = {
                'tomo_id': tomo_id,
                'Motor axis 0': float(avg_motor_loc[0]) if avg_has_motor else -1,
                'Motor axis 1': float(avg_motor_loc[1]) if avg_has_motor else -1,
                'Motor axis 2': float(avg_motor_loc[2]) if avg_has_motor else -1,
                'probability': float(avg_has_motor_prob)
            }
            
            combined_preds.append(combined_pred)
        
        return combined_preds
    
    def _weighted_average_predictions(self, batch_predictions):
        """Weighted average predictions from multiple models."""
        combined_preds = []
        
        # Process each sample in the batch
        for i in range(len(batch_predictions[0])):
            tomo_id = batch_predictions[0][i]['tomo_id']
            
            # Weighted average has_motor probabilities
            has_motor_probs = np.array([
                batch_predictions[m][i]['has_motor_prob'] for m in range(self.num_models)
            ])
            weighted_has_motor_prob = np.average(has_motor_probs, weights=self.weights)
            weighted_has_motor = weighted_has_motor_prob > 0.5
            
            # Weighted average motor locations
            motor_locs = np.array([
                batch_predictions[m][i]['motor_loc'] for m in range(self.num_models)
            ])
            
            # Only average locations for models that predict a motor
            if weighted_has_motor:
                # Find models that predict a motor
                motor_present = has_motor_probs > 0.5
                
                if np.any(motor_present):
                    # Use only positive predictions with their weights
                    model_weights = np.array(self.weights)[motor_present]
                    model_weights = model_weights / model_weights.sum()  # Normalize
                    weighted_motor_loc = np.average(motor_locs[motor_present], weights=model_weights, axis=0)
                else:
                    # If no model predicts a motor, use weighted average of all
                    weighted_motor_loc = np.average(motor_locs, weights=self.weights, axis=0)
            else:
                # No motor predicted
                weighted_motor_loc = np.array([-1, -1, -1], dtype=np.float32)
            
            # Create combined prediction
            combined_pred = {
                'tomo_id': tomo_id,
                'Motor axis 0': float(weighted_motor_loc[0]) if weighted_has_motor else -1,
                'Motor axis 1': float(weighted_motor_loc[1]) if weighted_has_motor else -1,
                'Motor axis 2': float(weighted_motor_loc[2]) if weighted_has_motor else -1,
                'probability': float(weighted_has_motor_prob)
            }
            
            combined_preds.append(combined_pred)
        
        return combined_preds
    
    def _majority_vote_predictions(self, batch_predictions):
        """Majority vote predictions from multiple models."""
        combined_preds = []
        
        # Process each sample in the batch
        for i in range(len(batch_predictions[0])):
            tomo_id = batch_predictions[0][i]['tomo_id']
            
            # Count votes for motor presence
            has_motor_votes = np.array([
                batch_predictions[m][i]['has_motor'] for m in range(self.num_models)
            ])
            majority_has_motor = has_motor_votes.sum() > self.num_models / 2
            
            # Average probabilities
            has_motor_probs = np.array([
                batch_predictions[m][i]['has_motor_prob'] for m in range(self.num_models)
            ])
            avg_has_motor_prob = has_motor_probs.mean()
            
            # Average motor locations
            motor_locs = np.array([
                batch_predictions[m][i]['motor_loc'] for m in range(self.num_models)
            ])
            
            # Only average locations for models that predict a motor
            if majority_has_motor:
                # Find models that predict a motor
                motor_present = has_motor_votes > 0.5
                
                if np.any(motor_present):
                    # Average only positive predictions
                    avg_motor_loc = motor_locs[motor_present].mean(axis=0)
                else:
                    # If no model predicts a motor, use average of all
                    avg_motor_loc = motor_locs.mean(axis=0)
            else:
                # No motor predicted
                avg_motor_loc = np.array([-1, -1, -1], dtype=np.float32)
            
            # Create combined prediction
            combined_pred = {
                'tomo_id': tomo_id,
                'Motor axis 0': float(avg_motor_loc[0]) if majority_has_motor else -1,
                'Motor axis 1': float(avg_motor_loc[1]) if majority_has_motor else -1,
                'Motor axis 2': float(avg_motor_loc[2]) if majority_has_motor else -1,
                'probability': float(avg_has_motor_prob)
            }
            
            combined_preds.append(combined_pred)
        
        return combined_preds
    
    def _stacking_predictions(self, data):
        """Make predictions using the stacking meta-model."""
        if self.meta_model is None:
            raise ValueError("Meta-model is not trained. Call fit_meta_model first.")
        
        # Get predictions from base models
        base_preds = []
        for model in self.models:
            if hasattr(model, 'final'):  # Model with heatmap output
                has_motor_pred, motor_loc_pred, _ = model(data)
            else:
                has_motor_pred, motor_loc_pred = model(data)
            
            # Combine predictions
            preds = torch.cat([has_motor_pred.unsqueeze(1), motor_loc_pred], dim=1)
            base_preds.append(preds)
        
        # Stack predictions from all models
        X_meta = torch.cat(base_preds, dim=1)
        
        # Make meta-model predictions
        self.meta_model.eval()
        meta_preds = self.meta_model(X_meta)
        
        # Extract has_motor and motor_loc
        has_motor_pred = torch.sigmoid(meta_preds[:, 0])
        motor_loc_pred = meta_preds[:, 1:]
        
        # Create combined predictions
        combined_preds = []
        for i in range(data.size(0)):
            has_motor = has_motor_pred[i].item() > 0.5
            motor_loc = motor_loc_pred[i].cpu().numpy()
            
            combined_pred = {
                'tomo_id': f"tomo_{i}",  # This needs to be replaced with actual IDs
                'Motor axis 0': float(motor_loc[0]) if has_motor else -1,
                'Motor axis 1': float(motor_loc[1]) if has_motor else -1,
                'Motor axis 2': float(motor_loc[2]) if has_motor else -1,
                'probability': float(has_motor_pred[i].item())
            }
            
            combined_preds.append(combined_pred)
        
        return combined_preds
    
    def compute_diversity(self):
        """Compute diversity metrics for the ensemble."""
        if not hasattr(self, 'individual_predictions') or self.individual_predictions is None:
            raise ValueError("Individual predictions not available. Call predict with return_individual=True first.")
        
        # Compute pairwise disagreement
        disagreement_matrix = np.zeros((self.num_models, self.num_models))
        
        for pred in self.individual_predictions:
            model_preds = pred['model_predictions']
            
            for i in range(self.num_models):
                for j in range(i+1, self.num_models):
                    if model_preds[i]['has_motor'] != model_preds[j]['has_motor']:
                        disagreement_matrix[i, j] += 1
                        disagreement_matrix[j, i] += 1
        
        # Normalize by number of samples
        disagreement_matrix = disagreement_matrix / len(self.individual_predictions)
        
        return {
            'pairwise_disagreement': disagreement_matrix,
            'average_disagreement': disagreement_matrix.mean()
        }