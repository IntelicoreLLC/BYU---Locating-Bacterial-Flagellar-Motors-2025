# Flagellar Motor Detection Demo
# This notebook demonstrates the pipeline for detecting flagellar motors in 3D tomograms

# Import libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from pathlib import Path
from tqdm.notebook import tqdm
from sklearn.model_selection import train_test_split
import mrcfile

# Import our modules
# Note: All modules should be in the same directory
from data_pipeline import TomogramDataset, visualize_tomogram_slices, compute_f2_score, preprocess_tomogram
from model_architecture import MotorDetectionNet, MotorUNet3D, motor_detection_loss, combined_detection_segmentation_loss
from training_pipeline import ResizeAndNormalize, ToTensor, train_model, plot_training_history, predict, create_submission, load_best_model

# Set parameters
data_dir = 'data/train'  # Directory containing training tomogram files
test_dir = 'data/test'   # Directory containing test tomogram files
label_file = 'data/train_labels.csv'  # CSV file with motor locations
model_dir = 'models'     # Directory to save model checkpoints
batch_size = 4
num_epochs = 30
learning_rate = 1e-4
val_split = 0.2
model_type = 'unet'      # 'basic' or 'unet'
input_size = 64          # Input size for the model (cube dimension)
random_seed = 42

# Set device (GPU or CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Set random seeds for reproducibility
torch.manual_seed(random_seed)
np.random.seed(random_seed)

# Create directories
Path(model_dir).mkdir(parents=True, exist_ok=True)

# Define transformations
input_dims = (input_size, input_size, input_size)
transforms_list = transforms.Compose([
    ResizeAndNormalize(output_size=input_dims),
    ToTensor()
])

# Step 1: Explore the dataset
# --------------------------
# First, let's load a small sample of the dataset to explore it

# Uncommment this section if you want to explore the dataset
'''
sample_dataset = TomogramDataset(
    root_dir=data_dir,
    label_file=label_file
)

print(f'Dataset size: {len(sample_dataset)} tomograms')

# Explore a few samples
num_samples = 3
for i in range(min(num_samples, len(sample_dataset))):
    sample = sample_dataset[i]
    tomo_id = sample['tomo_id']
    data = sample['data']
    
    print(f"Tomogram ID: {tomo_id}")
    print(f"Shape: {data.shape}")
    print(f"Value range: [{data.min():.4f}, {data.max():.4f}]")
    
    motor_loc = None
    if 'has_motor' in sample:
        has_motor = sample['has_motor']
        motor_loc = sample['motor_loc'] if has_motor else None
        print(f"Has motor: {has_motor}")
        if has_motor:
            print(f"Motor location: {motor_loc}")
    
    fig = visualize_tomogram_slices(data, motor_loc, num_slices=5)
    plt.show()
    print("-" * 50)
'''

# Step 2: Prepare data for training
# --------------------------------
print('Loading training data...')
train_dataset = TomogramDataset(
    root_dir=data_dir,
    label_file=label_file,
    transform=transforms_list
)

# Split into train and validation sets
train_indices, val_indices = train_test_split(
    range(len(train_dataset)),
    test_size=val_split,
    random_state=random_seed
)

train_subset = Subset(train_dataset, train_indices)
val_subset = Subset(train_dataset, val_indices)

print(f'Train set: {len(train_subset)} samples')
print(f'Validation set: {len(val_subset)} samples')

# Create data loaders
train_loader = DataLoader(
    train_subset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2,
    pin_memory=True if device.type == 'cuda' else False
)

val_loader = DataLoader(
    val_subset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2,
    pin_memory=True if device.type == 'cuda' else False
)

# Step 3: Create and train the model
# ---------------------------------
print(f'Creating {model_type} model...')
if model_type == 'basic':
    model = MotorDetectionNet(input_shape=input_dims)
else:  # unet
    model = MotorUNet3D(input_shape=input_dims)

model = model.to(device)
print(model)

# Define optimizer and scheduler
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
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
    num_epochs=num_epochs,
    save_dir=model_dir,
    scheduler=scheduler,
    early_stopping_patience=7
)

# Plot training history
print('Plotting training history...')
fig = plot_training_history(history)
fig.savefig(os.path.join(model_dir, 'training_history.png'))

# Step 4: Evaluate the model
# ------------------------
print('Loading best model...')
model, _ = load_best_model(model, save_dir=model_dir)
model.eval()

# Make predictions on validation set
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
num_samples = min(5, len(val_subset))
fig, axes = plt.subplots(num_samples, 2, figsize=(12, 3 * num_samples))

for i in range(num_samples):
    sample_idx = val_indices[i]
    sample = train_dataset[sample_idx]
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
    if num_samples > 1:
        ax1 = axes[i, 0]
    else:
        ax1 = axes[0]
    visualize_tomogram_slices(data_np, motor_loc if has_motor else None, num_slices=1, figsize=(6, 4))
    ax1.set_title(f'Ground Truth: {"Motor" if has_motor else "No Motor"}')
    
    # Prediction visualization
    if num_samples > 1:
        ax2 = axes[i, 1]
    else:
        ax2 = axes[1]
    visualize_tomogram_slices(data_np, motor_loc_pred if has_motor_pred else None, num_slices=1, figsize=(6, 4))
    ax2.set_title(f'Prediction: {"Motor" if has_motor_pred else "No Motor"}')

plt.tight_layout()
plt.savefig(os.path.join(model_dir, 'evaluation_results.png'))
plt.show()

# Step 5: Generate predictions for test set
# ---------------------------------------
# Load test data
print('Loading test data...')
test_dataset = TomogramDataset(
    root_dir=test_dir,
    is_test=True,
    transform=transforms_list
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2,
    pin_memory=True if device.type == 'cuda' else False
)

# Create submission
print('Creating submission...')
submission_df = create_submission(
    model=model,
    test_loader=test_loader,
    device=device,
    output_path='submission.csv'
)

# Display sample predictions
print("Sample predictions:")
display(submission_df.head(10))

print("Done!")