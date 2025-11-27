# Main script for detecting bacterial flagellar motors
import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

# Import our modules
# Note: Adjust these imports based on your file structure
from data_pipeline import TomogramDataset, visualize_tomogram_slices, compute_f2_score, preprocess_tomogram
from model_architecture import MotorDetectionNet, MotorUNet3D, motor_detection_loss, combined_detection_segmentation_loss
from training_pipeline import ResizeAndNormalize, ToTensor, train_model, plot_training_history, predict, create_submission, load_best_model

def parse_args():
    parser = argparse.ArgumentParser(description='Bacterial Flagellar Motor Detection')
    parser.add_argument('--data_dir', type=str, default='data/train',
                        help='Directory containing training tomogram files')
    parser.add_argument('--test_dir', type=str, default='data/test',
                        help='Directory containing test tomogram files')
    parser.add_argument('--label_file', type=str, default='data/train_labels.csv',
                        help='CSV file with motor locations')
    parser.add_argument('--model_dir', type=str, default='models',
                        help='Directory to save model checkpoints')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--val_split', type=float, default=0.2,
                        help='Validation split ratio')
    parser.add_argument('--model_type', type=str, default='unet',
                        choices=['basic', 'unet'],
                        help='Model architecture to use')
    parser.add_argument('--input_size', type=int, default=64,
                        help='Input size for the model (cube dimension)')
    parser.add_argument('--use_gpu', action='store_true',
                        help='Use GPU for training if available')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'predict', 'evaluate'],
                        help='Mode: train, predict, or evaluate')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to model checkpoint (for predict or evaluate mode)')
    parser.add_argument('--output_file', type=str, default='submission.csv',
                        help='Output file for predictions')
    return parser.parse_args()

def main():
    # Parse command-line arguments
    args = parse_args()
    
    # Set random seeds for reproducibility
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Check if GPU is available
    device = torch.device('cuda' if args.use_gpu and torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Define transformations
    input_size = (args.input_size, args.input_size, args.input_size)
    transforms_list = transforms.Compose([
        ResizeAndNormalize(output_size=input_size),
        ToTensor()
    ])
    
    if args.mode == 'train':
        # Load and prepare training data
        print('Loading training data...')
        train_dataset = TomogramDataset(
            root_dir=args.data_dir,
            label_file=args.label_file,
            transform=transforms_list
        )
        
        # Split into train and validation sets
        from sklearn.model_selection import train_test_split
        train_indices, val_indices = train_test_split(
            range(len(train_dataset)),
            test_size=args.val_split,
            random_state=args.random_seed
        )
        
        from torch.utils.data import Subset
        train_subset = Subset(train_dataset, train_indices)
        val_subset = Subset(train_dataset, val_indices)
        
        print(f'Train set: {len(train_subset)} samples')
        print(f'Validation set: {len(val_subset)} samples')
        
        # Create data loaders
        train_loader = DataLoader(
            train_subset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Create model
        print(f'Creating {args.model_type} model...')
        if args.model_type == 'basic':
            model = MotorDetectionNet(input_shape=input_size)
        else:  # unet
            model = MotorUNet3D(input_shape=input_size)
        
        model = model.to(device)
        
        # Define optimizer and scheduler
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
        
        # Train model
        print('Training model...')
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=None,  # We're using custom loss functions within train_model
            optimizer=optimizer,
            device=device,
            num_epochs=args.num_epochs,
            save_dir=args.model_dir,
            scheduler=scheduler,
            early_stopping_patience=7
        )
        
        # Plot training history
        print('Plotting training history...')
        fig = plot_training_history(history)
        fig.savefig(os.path.join(args.model_dir, 'training_history.png'))
        
    elif args.mode in ['predict', 'evaluate']:
        # Load the model
        if args.model_type == 'basic':
            model = MotorDetectionNet(input_shape=input_size)
        else:  # unet
            model = MotorUNet3D(input_shape=input_size)
        
        if args.checkpoint:
            print(f'Loading model from {args.checkpoint}...')
            checkpoint = torch.load(args.checkpoint, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print('Loading best model...')
            model, _ = load_best_model(model, save_dir=args.model_dir)
        
        model = model.to(device)
        model.eval()
        
        if args.mode == 'predict':
            # Load test data
            print('Loading test data...')
            test_dataset = TomogramDataset(
                root_dir=args.test_dir,
                is_test=True,
                transform=transforms_list
            )
            
            test_loader = DataLoader(
                test_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
            
            # Create submission
            print('Creating submission...')
            create_submission(
                model=model,
                test_loader=test_loader,
                device=device,
                output_path=args.output_file
            )
            
        else:  # evaluate
            # Load validation data
            print('Loading validation data...')
            val_dataset = TomogramDataset(
                root_dir=args.data_dir,
                label_file=args.label_file,
                transform=transforms_list
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
            
            # Make predictions
            print('Evaluating model...')
            predictions = []
            ground_truth = []
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc='Evaluating'):
                    # Move data to device
                    data = batch['data'].to(device)
                    has_motor = batch['has_motor'].numpy()
                    motor_loc = batch['motor_loc'].numpy()
                    
                    # Forward pass
                    if hasattr(model, 'final'):  # Model with heatmap output
                        has_motor_pred, motor_loc_pred, _ = model(data)
                    else:
                        has_motor_pred, motor_loc_pred = model(data)
                    
                    # Convert to numpy
                    has_motor_pred = (has_motor_pred.cpu().numpy() > 0.5).astype(float)
                    motor_loc_pred = motor_loc_pred.cpu().numpy()
                    
                    # Store predictions and ground truth
                    for i in range(len(has_motor)):
                        if has_motor[i] > 0.5:
                            ground_truth.append(motor_loc[i])
                        else:
                            ground_truth.append(np.array([-1, -1, -1]))
                        
                        if has_motor_pred[i] > 0.5:
                            predictions.append(motor_loc_pred[i])
                        else:
                            predictions.append(np.array([-1, -1, -1]))
            
            # Compute F2 score
            f2_score = compute_f2_score(np.array(ground_truth), np.array(predictions))
            print(f'F2 score: {f2_score:.4f}')
            
            # Visualize some predictions
            print('Visualizing predictions...')
            num_samples = min(5, len(val_dataset))
            fig, axes = plt.subplots(num_samples, 2, figsize=(12, 3 * num_samples))
            
            for i in range(num_samples):
                sample = val_dataset[i]
                tomo_id = sample['tomo_id']
                data = sample['data'].unsqueeze(0).to(device)  # Add batch dimension
                
                # Ground truth
                has_motor = sample['has_motor'].item() > 0.5
                motor_loc = sample['motor_loc'].numpy()
                
                # Prediction
                if hasattr(model, 'final'):
                    has_motor_pred, motor_loc_pred, _ = model(data)
                else:
                    has_motor_pred, motor_loc_pred = model(data)
                
                has_motor_pred = has_motor_pred.item() > 0.5
                motor_loc_pred = motor_loc_pred[0].cpu().numpy()
                
                # Visualize
                data_np = data[0].cpu().numpy()
                
                # Ground truth visualization
                ax1 = axes[i, 0]
                visualize_tomogram_slices(data_np, motor_loc if has_motor else None, num_slices=1, figsize=(6, 4))
                ax1.set_title(f'Ground Truth: {"Motor" if has_motor else "No Motor"}')
                
                # Prediction visualization
                ax2 = axes[i, 1]
                visualize_tomogram_slices(data_np, motor_loc_pred if has_motor_pred else None, num_slices=1, figsize=(6, 4))
                ax2.set_title(f'Prediction: {"Motor" if has_motor_pred else "No Motor"}')
            
            plt.tight_layout()
            plt.savefig(os.path.join(args.model_dir, 'evaluation_results.png'))
            plt.show()

if __name__ == '__main__':
    main()