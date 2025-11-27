import os
import yaml
import json
import argparse
from pathlib import Path

class ConfigManager:
    """
    Configuration manager to handle YAML/JSON configuration files and command-line arguments.
    """
    
    def __init__(self, config_path=None, default_config=None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path (str, optional): Path to configuration file
            default_config (dict, optional): Default configuration
        """
        self.config = default_config or {}
        self.config_path = config_path
        
        if config_path is not None:
            self.load_config(config_path)
    
    def load_config(self, config_path):
        """
        Load configuration from a file.
        
        Args:
            config_path (str): Path to configuration file
        """
        self.config_path = config_path
        path = Path(config_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        if path.suffix.lower() in ['.yaml', '.yml']:
            with open(path, 'r') as f:
                loaded_config = yaml.safe_load(f)
        elif path.suffix.lower() == '.json':
            with open(path, 'r') as f:
                loaded_config = json.load(f)
        else:
            raise ValueError(f"Unsupported configuration file format: {path.suffix}")
        
        # Update config
        self.config.update(loaded_config)
    
    def save_config(self, config_path=None):
        """
        Save configuration to a file.
        
        Args:
            config_path (str, optional): Path to save configuration file
        """
        if config_path is None:
            config_path = self.config_path
        
        if config_path is None:
            raise ValueError("No configuration file path specified")
        
        path = Path(config_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if path.suffix.lower() in ['.yaml', '.yml']:
            with open(path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
        elif path.suffix.lower() == '.json':
            with open(path, 'w') as f:
                json.dump(self.config, f, indent=2)
        else:
            raise ValueError(f"Unsupported configuration file format: {path.suffix}")
    
    def update_from_args(self, args=None):
        """
        Update configuration from command-line arguments.
        
        Args:
            args (argparse.Namespace, optional): Parsed command-line arguments
        """
        if args is None:
            return
        
        # Convert namespace to dictionary
        if isinstance(args, argparse.Namespace):
            args = vars(args)
        
        # Update config
        for key, value in args.items():
            if value is not None:
                # Handle nested keys (e.g., 'model.type')
                if '.' in key:
                    parts = key.split('.')
                    current = self.config
                    for part in parts[:-1]:
                        if part not in current:
                            current[part] = {}
                        current = current[part]
                    current[parts[-1]] = value
                else:
                    self.config[key] = value
    
    def get(self, key, default=None):
        """
        Get a configuration value.
        
        Args:
            key (str): Configuration key (supports dot notation for nested keys)
            default: Default value if key is not found
        
        Returns:
            The configuration value or default
        """
        # Handle nested keys
        if '.' in key:
            parts = key.split('.')
            current = self.config
            for part in parts:
                if part not in current:
                    return default
                current = current[part]
            return current
        
        return self.config.get(key, default)
    
    def set(self, key, value):
        """
        Set a configuration value.
        
        Args:
            key (str): Configuration key (supports dot notation for nested keys)
            value: Value to set
        """
        # Handle nested keys
        if '.' in key:
            parts = key.split('.')
            current = self.config
            for part in parts[:-1]:
                if part not in current:
                    current[part] = {}
                current = current[part]
            current[parts[-1]] = value
        else:
            self.config[key] = value
    
    def __getitem__(self, key):
        return self.get(key)
    
    def __setitem__(self, key, value):
        self.set(key, value)
    
    def __contains__(self, key):
        return key in self.config

# Example configuration schema
DEFAULT_CONFIG = {
    'data': {
        'train_dir': 'data/train',
        'test_dir': 'data/test',
        'label_file': 'data/train_labels.csv',
        'val_split': 0.2,
        'input_size': 64,
        'batch_size': 4,
        'num_workers': 4,
        'use_augmentation': True
    },
    'model': {
        'type': 'deepmotor',
        'initial_filters': 24,
        'dropout_rate': 0.3
    },
    'training': {
        'num_epochs': 30,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'lr_scheduler': 'cosine',
        'warmup_epochs': 5,
        'early_stopping_patience': 7,
        'cls_weight': 1.0,
        'reg_weight': 1.0,
        'use_mixed_precision': True
    },
    'logging': {
        'log_dir': 'logs',
        'save_dir': 'models',
        'experiment_name': 'default',
        'log_interval': 10
    },
    'inference': {
        'use_tta': True,
        'num_tta_augmentations': 8,
        'confidence_threshold': 0.5,
        'ensemble_method': 'weighted_avg'
    }
}

def create_argparser():
    """
    Create an argument parser with commonly used arguments.
    
    Returns:
        argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description='Flagellar Motor Detection')
    
    # Data arguments
    parser.add_argument('--data.train_dir', type=str, help='Directory with training data')
    parser.add_argument('--data.test_dir', type=str, help='Directory with test data')
    parser.add_argument('--data.label_file', type=str, help='Path to label file')
    parser.add_argument('--data.val_split', type=float, help='Validation split ratio')
    parser.add_argument('--data.input_size', type=int, help='Input size for the model')
    parser.add_argument('--data.batch_size', type=int, help='Training batch size')
    parser.add_argument('--data.use_augmentation', type=bool, help='Whether to use data augmentation')
    
    # Model arguments
    parser.add_argument('--model.type', type=str, 
                        choices=['basic', 'unet', 'deepmotor', 'efficient', 'vit3d'],
                        help='Model architecture to use')
    parser.add_argument('--model.initial_filters', type=int, help='Initial filters for CNN models')
    parser.add_argument('--model.dropout_rate', type=float, help='Dropout rate')
    
    # Training arguments
    parser.add_argument('--training.num_epochs', type=int, help='Number of training epochs')
    parser.add_argument('--training.learning_rate', type=float, help='Learning rate')
    parser.add_argument('--training.weight_decay', type=float, help='Weight decay')
    parser.add_argument('--training.lr_scheduler', type=str, 
                        choices=['cosine', 'step', 'reduce_on_plateau', 'none'],
                        help='Learning rate scheduler type')
    parser.add_argument('--training.use_mixed_precision', action='store_true',
                        help='Use mixed precision training')
    
    # Logging arguments
    parser.add_argument('--logging.log_dir', type=str, help='Directory for logs')
    parser.add_argument('--logging.save_dir', type=str, help='Directory to save models')
    parser.add_argument('--logging.experiment_name', type=str, help='Experiment name')
    
    # Inference arguments
    parser.add_argument('--inference.use_tta', type=bool, help='Use test-time augmentation')
    parser.add_argument('--inference.confidence_threshold', type=float, 
                        help='Confidence threshold for detection')
    
    # General arguments
    parser.add_argument('--config', type=str, help='Path to configuration file')
    parser.add_argument('--mode', type=str, 
                        choices=['train', 'evaluate', 'predict', 'ensemble'],
                        help='Mode to run')
    parser.add_argument('--checkpoint', type=str, help='Path to model checkpoint')
    parser.add_argument('--output_file', type=str, help='Output file for predictions')
    parser.add_argument('--gpu', type=int, default=0, help='GPU index to use')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    return parser

def get_config_from_args():
    """
    Parse command-line arguments and load configuration.
    
    Returns:
        ConfigManager
    """
    parser = create_argparser()
    args = parser.parse_args()
    
    # Create config manager with default config
    config = ConfigManager(default_config=DEFAULT_CONFIG)
    
    # Load from file if specified
    if args.config:
        config.load_config(args.config)
    
    # Update from command-line arguments
    config.update_from_args(args)
    
    return config