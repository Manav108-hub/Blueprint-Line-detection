import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import json
import yaml
from datetime import datetime

class WallDetectorTrainer:
    """Trainer class for wall detection model"""
    
    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        
        # Load training config from YAML
        self.training_config = self._load_training_config()
        
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.training_config['training']['learning_rate'],
            weight_decay=self.training_config['training']['weight_decay']
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.training_config['training']['epochs'],
            eta_min=1e-6
        )
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        
        # Create output directories
        self._create_output_dirs()
    
    def _load_training_config(self):
        """Load training configuration from YAML file"""
        with open('config/training_config.yaml', 'r') as f:
            return yaml.safe_load(f)
    
    def _create_output_dirs(self):
        """Create necessary output directories"""
        dirs = [
            self.training_config['output']['model_save_path'],
            self.training_config['output']['log_path'],
            self.training_config['output']['visualization_path'],
            self.training_config['output']['json_output_path']
        ]
        for dir_path in dirs:
            os.makedirs(dir_path, exist_ok=True)
    
    def train(self, train_loader, val_loader, criterion):
        """Main training loop"""
        training_log = {
            'train_losses': [],
            'val_losses': [],
            'learning_rates': [],
            'config': self.training_config
        }
        
        print("Starting training...")
        
        for epoch in range(self.training_config['training']['epochs']):
            # Training phase
            train_loss = self._train_epoch(train_loader, criterion)
            
            # Validation phase
            val_loss = self._validate_epoch(val_loader, criterion)
            
            # Log metrics
            current_lr = self.scheduler.get_last_lr()[0]
            training_log['train_losses'].append(train_loss)
            training_log['val_losses'].append(val_loss)
            training_log['learning_rates'].append(current_lr)
            
            print(f'Epoch {epoch+1}/{self.training_config["training"]["epochs"]}:')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  LR: {current_lr:.6f}')
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save_checkpoint(epoch, val_loss, training_log)
                print("  → New best model saved!")
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.training_config['training']['early_stopping_patience']:
                print(f"Early stopping at epoch {epoch+1}")
                break
            
            self.scheduler.step()
            print("-" * 50)
        
        # Save final training log
        self._save_training_log(training_log)
        print("Training completed!")
    
    def _train_epoch(self, train_loader, criterion):
        """Train for one epoch"""
        self.model.train()
        losses = []
        
        pbar = tqdm(train_loader, desc='Training')
        for batch in pbar:
            images = batch['image'].to(self.device)
            corner_masks = batch['corner_mask'].to(self.device)
            
            self.optimizer.zero_grad()
            
            predictions = self.model(images)
            targets = {'corner_mask': corner_masks}
            
            loss_dict = criterion(predictions, targets)
            loss = loss_dict['total_loss']
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.training_config['training']['gradient_clip_norm']
            )
            self.optimizer.step()
            
            losses.append(loss.item())
            pbar.set_postfix({'loss': loss.item()})
        
        return np.mean(losses)
    
    def _validate_epoch(self, val_loader, criterion):
        """Validate for one epoch"""
        self.model.eval()
        losses = []
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc='Validation')
            for batch in pbar:
                images = batch['image'].to(self.device)
                corner_masks = batch['corner_mask'].to(self.device)
                
                predictions = self.model(images)
                targets = {'corner_mask': corner_masks}
                
                loss_dict = criterion(predictions, targets)
                loss = loss_dict['total_loss']
                
                losses.append(loss.item())
                pbar.set_postfix({'loss': loss.item()})
        
        return np.mean(losses)
    
    def _save_checkpoint(self, epoch, val_loss, training_log):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config,
            'training_log': training_log
        }
        
        checkpoint_path = os.path.join(
            self.training_config['output']['model_save_path'],
            'best_wall_detector.pth'
        )
        torch.save(checkpoint, checkpoint_path)
    
    def _save_training_log(self, training_log):
        """Save training log to JSON"""
        log_path = os.path.join(
            self.training_config['output']['log_path'],
            f'training_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
        )
        
        with open(log_path, 'w') as f:
            json.dump(training_log, f, indent=2)