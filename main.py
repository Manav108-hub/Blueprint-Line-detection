#!/usr/bin/env python3
"""
Training script for wall detection from hand-drawn blueprints
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import os
import glob
import numpy as np
from tqdm import tqdm
import yaml
import json
from datetime import datetime

# Fixed import paths
from config.model_config import WallDetectorConfig
from data.image_dataset import BlueprintImageDataset
from models.corner_detector import BlueprintWallDetector
from training.losses import CombinedLoss
from training.trainer import WallDetectorTrainer
from utils.image_utils import ImageProcessor

def custom_collate_fn(batch):
    """
    Custom collate function to handle variable-length annotations
    This solves the tensor size mismatch error
    """
    try:
        # Stack images (these should all be the same size after transforms)
        images = torch.stack([item['image'] for item in batch])
        
        # Handle corner masks - they should all be the same size from _prepare_target
        corner_masks = torch.stack([item['corner_mask'] for item in batch])
        
        # Handle corners - already padded to fixed size in dataset
        corners = torch.stack([item['corners'] for item in batch])
        
        # Handle lines - already padded to fixed size in dataset  
        lines = torch.stack([item['lines'] for item in batch])
        
        # Handle wall segments - already padded to fixed size in dataset
        wall_segments = torch.stack([item['wall_segments'] for item in batch])
        
        # Keep image paths as list
        image_paths = [item['image_path'] for item in batch]
        
        return {
            'image': images,
            'corner_mask': corner_masks,
            'corners': corners,
            'lines': lines,
            'wall_segments': wall_segments,
            'image_path': image_paths
        }
    except Exception as e:
        print(f"Error in custom_collate_fn: {e}")
        print(f"Batch info:")
        for i, item in enumerate(batch):
            print(f"  Item {i}:")
            for key, value in item.items():
                if isinstance(value, torch.Tensor):
                    print(f"    {key}: {value.shape}")
                elif isinstance(value, np.ndarray):
                    print(f"    {key}: {value.shape}")
                else:
                    print(f"    {key}: {type(value)}")
        raise e

def load_training_config():
    """Load training configuration from YAML file"""
    try:
        with open('config/training_config.yaml', 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print("Warning: training_config.yaml not found, using default config")
        return None

def create_output_directories(training_config):
    """Create necessary output directories"""
    if training_config:
        dirs = [
            training_config['output']['model_save_path'],
            training_config['output']['log_path'],
            training_config['output']['visualization_path'],
            training_config['output']['json_output_path']
        ]
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    else:
        # Default directories
        os.makedirs('checkpoints', exist_ok=True)
        os.makedirs('logs', exist_ok=True)

def main():
    """Main training function"""
    # Load configurations
    config = WallDetectorConfig()
    training_config = load_training_config()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directories
    create_output_directories(training_config)
    
    # Prepare dataset
    image_paths = glob.glob("data/blueprint_images/*.jpg") + \
                  glob.glob("data/blueprint_images/*.png") + \
                  glob.glob("data/blueprint_images/*.jpeg")
    
    if len(image_paths) == 0:
        print("No images found! Please add blueprint images to data/blueprint_images/")
        print("Supported formats: .jpg, .jpeg, .png")
        return
    
    print(f"Found {len(image_paths)} images for training")
    
    # Split dataset
    if training_config:
        test_size = training_config['validation']['split_ratio']
        random_state = training_config['validation']['random_seed']
    else:
        test_size = 0.2
        random_state = 42
    
    train_paths, val_paths = train_test_split(
        image_paths, test_size=test_size, random_state=random_state
    )
    
    print(f"Training set: {len(train_paths)} images")
    print(f"Validation set: {len(val_paths)} images")
    
    # Create datasets
    train_dataset = BlueprintImageDataset(train_paths, config, mode='train')
    val_dataset = BlueprintImageDataset(val_paths, config, mode='val')
    
    # Get batch size from training config or use default
    batch_size = (training_config['training']['batch_size'] 
                  if training_config else getattr(config, 'BATCH_SIZE', 8))
    
    # Test dataset loading with small batch first
    print("Testing dataset loading...")
    try:
        test_sample = train_dataset[0]
        print("Dataset sample loaded successfully:")
        for key, value in test_sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
            else:
                print(f"  {key}: {type(value)}")
    except Exception as e:
        print(f"Error loading dataset sample: {e}")
        return
    
    # Create data loaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues during debugging
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=custom_collate_fn  # Use custom collate function
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues during debugging
        pin_memory=True if device.type == 'cuda' else False,
        collate_fn=custom_collate_fn  # Use custom collate function
    )
    
    # Test data loader
    print("Testing data loader...")
    try:
        test_batch = next(iter(train_loader))
        print("Data loader test passed:")
        for key, value in test_batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
            else:
                print(f"  {key}: {type(value)} (length: {len(value)})")
    except Exception as e:
        print(f"Error in data loader: {e}")
        return
    
    # Initialize model
    model = BlueprintWallDetector(config).to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model initialized:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = CombinedLoss(config)
    
    # Get learning rate from training config or use default
    learning_rate = (training_config['training']['learning_rate'] 
                     if training_config else getattr(config, 'LEARNING_RATE', 1e-3))
    weight_decay = (training_config['training']['weight_decay'] 
                    if training_config else 1e-4)
    
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Learning rate scheduler
    epochs = (training_config['training']['epochs'] 
              if training_config else getattr(config, 'EPOCHS', 50))
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    
    # Training configuration
    best_val_loss = float('inf')
    patience_counter = 0
    early_stopping_patience = (training_config['training']['early_stopping_patience'] 
                               if training_config else getattr(config, 'EARLY_STOPPING_PATIENCE', 20))
    
    # Training log
    training_log = {
        'start_time': datetime.now().isoformat(),
        'train_losses': [],
        'val_losses': [],
        'learning_rates': [],
        'config': config.__dict__ if hasattr(config, '__dict__') else {},
        'training_config': training_config
    }
    
    print("Starting training...")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_losses = []
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for batch_idx, batch in enumerate(train_pbar):
            try:
                images = batch['image'].to(device)
                corner_masks = batch['corner_mask'].to(device)
                
                # Forward pass
                optimizer.zero_grad()
                predictions = model(images)
                
                # Calculate loss
                targets = {
                    'corner_mask': corner_masks
                }
                
                loss_dict = criterion(predictions, targets)
                loss = loss_dict['total_loss']
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                gradient_clip_norm = (training_config['training']['gradient_clip_norm'] 
                                      if training_config else 1.0)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
                
                optimizer.step()
                
                train_losses.append(loss.item())
                train_pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'avg_loss': f"{np.mean(train_losses[-10:]):.4f}"
                })
                
            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                print(f"Batch shapes:")
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        print(f"  {key}: {value.shape}")
                raise e
        
        # Validation phase
        model.eval()
        val_losses = []
        val_corner_losses = []
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]')
            for batch in val_pbar:
                try:
                    images = batch['image'].to(device)
                    corner_masks = batch['corner_mask'].to(device)
                    
                    predictions = model(images)
                    targets = {'corner_mask': corner_masks}
                    
                    loss_dict = criterion(predictions, targets)
                    loss = loss_dict['total_loss']
                    corner_loss = loss_dict['corner_loss']
                    
                    val_losses.append(loss.item())
                    val_corner_losses.append(corner_loss.item())
                    val_pbar.set_postfix({'loss': f"{loss.item():.4f}"})
                    
                except Exception as e:
                    print(f"Error in validation batch: {e}")
                    raise e
        
        # Calculate average losses
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_val_corner_loss = np.mean(val_corner_losses)
        current_lr = scheduler.get_last_lr()[0]
        
        # Log metrics
        training_log['train_losses'].append(avg_train_loss)
        training_log['val_losses'].append(avg_val_loss)
        training_log['learning_rates'].append(current_lr)
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')
        print(f'  Val Corner Loss: {avg_val_corner_loss:.4f}')
        print(f'  LR: {current_lr:.6f}')
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            
            # Determine save path
            if training_config:
                model_save_path = os.path.join(
                    training_config['output']['model_save_path'],
                    'best_wall_detector.pth'
                )
            else:
                model_save_path = 'checkpoints/best_wall_detector.pth'
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_loss': avg_val_loss,
                'config': config,
                'training_config': training_config,
                'training_log': training_log
            }, model_save_path)
            
            print(f"  → New best model saved to {model_save_path}")
        else:
            patience_counter += 1
            print(f"  → No improvement (patience: {patience_counter}/{early_stopping_patience})")
        
        # Early stopping
        if patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        scheduler.step()
        print("-" * 50)
    
    # Save final training log
    training_log['end_time'] = datetime.now().isoformat()
    training_log['total_epochs'] = epoch + 1
    training_log['best_val_loss'] = best_val_loss
    
    if training_config:
        log_path = os.path.join(
            training_config['output']['log_path'],
            f'training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        )
    else:
        log_path = f'logs/training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    
    # Ensure log directory exists
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2, default=str)
    
    print("Training completed!")
    print(f"Training log saved to: {log_path}")
    print(f"Best validation loss: {best_val_loss:.4f}")

def test_model_loading():
    """Test function to verify model can be loaded"""
    try:
        config = WallDetectorConfig()
        model = BlueprintWallDetector(config)
        print("✅ Model loading test passed")
        return True
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        return False

def verify_data_path():
    """Verify that data directory exists"""
    data_dir = "data/blueprint_images/"
    if os.path.exists(data_dir):
        image_files = glob.glob(f"{data_dir}*.jpg") + \
                     glob.glob(f"{data_dir}*.png") + \
                     glob.glob(f"{data_dir}*.jpeg")
        print(f"✅ Data directory found with {len(image_files)} images")
        
        if len(image_files) == 0:
            print("❌ No image files found in data directory")
            return False
        return True
    else:
        print(f"❌ Data directory not found: {data_dir}")
        print("Please create the directory and add blueprint images")
        return False

def test_dataset_loading():
    """Test dataset loading with a small sample"""
    try:
        config = WallDetectorConfig()
        
        # Get a few sample images
        image_paths = glob.glob("data/blueprint_images/*.jpg") + \
                     glob.glob("data/blueprint_images/*.png") + \
                     glob.glob("data/blueprint_images/*.jpeg")
        
        if len(image_paths) == 0:
            return False
        
        # Test with first few images
        test_paths = image_paths[:3] if len(image_paths) >= 3 else image_paths
        test_dataset = BlueprintImageDataset(test_paths, config, mode='train')
        
        # Test single sample
        sample = test_dataset[0]
        print("✅ Dataset sample loading test passed")
        print("Sample shapes:")
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
        
        # Test data loader with custom collate
        test_loader = DataLoader(
            test_dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=custom_collate_fn
        )
        
        test_batch = next(iter(test_loader))
        print("✅ DataLoader with custom collate test passed")
        print("Batch shapes:")
        for key, value in test_batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Dataset loading test failed: {e}")
        return False

if __name__ == "__main__":
    print("Wall Detector Training Script")
    print("=" * 40)
    
    # Run verification tests
    print("Running pre-training checks...")
    model_ok = test_model_loading()
    data_ok = verify_data_path()
    dataset_ok = test_dataset_loading()
    
    if model_ok and data_ok and dataset_ok:
        print("✅ All checks passed, starting training...")
        main()
    else:
        print("❌ Pre-training checks failed. Please fix the issues above.")
        exit(1)