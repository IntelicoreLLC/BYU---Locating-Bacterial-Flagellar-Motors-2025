from models.architectures.building_blocks import (
    Conv3DBlock, ResidualBlock3D, SpatialAttention3D, SEBlock3D
)
from models.architectures.deep_motor_net import DeepMotorNet
from models.architectures.efficient_net_3d import EfficientNet3D
from models.architectures.transformer_3d import VisionTransformer3D

# Original models from the project
from model_architecture import MotorDetectionNet, MotorUNet3D

def get_model(model_name, **kwargs):
    """
    Factory function to get a model by name with specified parameters.
    
    Args:
        model_name (str): Name of the model to create
        **kwargs: Model-specific parameters
    
    Returns:
        nn.Module: The requested model
    """
    models = {
        # Original models
        'basic': MotorDetectionNet,
        'unet': MotorUNet3D,
        
        # Enhanced models
        'deepmotor': DeepMotorNet,
        'efficient': EfficientNet3D,
        'vit3d': VisionTransformer3D,
    }
    
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' not found. Available models: {list(models.keys())}")
    
    return models[model_name](**kwargs)

def get_model_parameters(model_name):
    """
    Get default parameters for a specific model.
    
    Args:
        model_name (str): Name of the model
    
    Returns:
        dict: Default parameters for the model
    """
    params = {
        # Original models
        'basic': {
            'input_shape': (64, 64, 64),
            'initial_filters': 16,
            'dropout_rate': 0.3
        },
        'unet': {
            'input_shape': (64, 64, 64),
            'input_channels': 1,
            'initial_filters': 16,
            'dropout_rate': 0.3
        },
        
        # Enhanced models
        'deepmotor': {
            'input_shape': (64, 64, 64),
            'initial_filters': 24,
            'dropout_rate': 0.3
        },
        'efficient': {
            'input_shape': (64, 64, 64),
            'width_multiplier': 1.0,
            'depth_multiplier': 1.0,
            'dropout_rate': 0.3
        },
        'vit3d': {
            'input_shape': (64, 64, 64),
            'patch_size': 8,
            'in_channels': 1,
            'embed_dim': 512,
            'depth': 8,
            'num_heads': 8,
            'dropout_rate': 0.3
        }
    }
    
    if model_name not in params:
        raise ValueError(f"Parameters for model '{model_name}' not found")
    
    return params[model_name]