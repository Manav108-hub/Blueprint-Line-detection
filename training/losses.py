import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """Focal Loss for addressing class imbalance"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred, target):
        # Ensure shapes match
        if pred.shape != target.shape:
            if len(pred.shape) == 4 and len(target.shape) == 3:
                # Squeeze channel dimension if pred has extra dimension
                pred = pred.squeeze(1)
            elif len(target.shape) == 4 and len(pred.shape) == 3:
                # Add channel dimension if target has extra dimension
                target = target.squeeze(1)
        
        # Clamp predictions to avoid numerical instability
        pred = torch.clamp(pred, min=1e-8, max=1-1e-8)
        
        # Calculate BCE
        bce_loss = F.binary_cross_entropy(pred, target, reduction='none')
        
        # Calculate focal weight
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = self.alpha * (1 - pt) ** self.gamma
        
        # Apply focal weight
        focal_loss = focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CornerLoss(nn.Module):
    """Loss function for corner detection"""
    
    def __init__(self, use_focal=True, focal_alpha=1, focal_gamma=2):
        super().__init__()
        self.use_focal = use_focal
        if use_focal:
            self.loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.loss_fn = nn.BCELoss()
    
    def forward(self, pred, target):
        # Handle shape mismatches
        if pred.shape != target.shape:
            print(f"Shape mismatch: pred {pred.shape}, target {target.shape}")
            
            if len(pred.shape) == 4 and len(target.shape) == 3:
                # Model output has channel dimension [B, 1, H, W], target is [B, H, W]
                pred = pred.squeeze(1)
            elif len(pred.shape) == 3 and len(target.shape) == 4:
                # Target has channel dimension [B, 1, H, W], pred is [B, H, W] 
                target = target.squeeze(1)
            elif len(pred.shape) == 4 and len(target.shape) == 4:
                # Both have channel dimensions, ensure they match
                if pred.shape[1] == 1 and target.shape[1] != 1:
                    pred = pred.squeeze(1)
                elif target.shape[1] == 1 and pred.shape[1] != 1:
                    target = target.squeeze(1)
        
        # Apply loss function
        if self.use_focal:
            return self.loss_fn(pred, target)
        else:
            return F.binary_cross_entropy(pred, target)

class LineLoss(nn.Module):
    """Loss function for line detection"""
    
    def __init__(self):
        super().__init__()
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred_lines, target_lines):
        # Handle shape mismatches
        if pred_lines.shape != target_lines.shape:
            # Reshape if necessary
            min_size = min(pred_lines.shape[1], target_lines.shape[1])
            pred_lines = pred_lines[:, :min_size, :]
            target_lines = target_lines[:, :min_size, :]
        
        # Calculate MSE loss for line coordinates
        return self.mse_loss(pred_lines, target_lines)

class CombinedLoss(nn.Module):
    """Combined loss function for wall detection"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Initialize individual loss functions
        self.corner_loss = CornerLoss(use_focal=True, focal_alpha=1, focal_gamma=2)
        self.line_loss = LineLoss()
        
        # Loss weights
        self.corner_weight = getattr(config, 'CORNER_LOSS_WEIGHT', 1.0)
        self.line_weight = getattr(config, 'LINE_LOSS_WEIGHT', 1.0)
    
    def forward(self, predictions, targets):
        losses = {}
        total_loss = 0
        
        # Corner detection loss
        if 'corner_heatmap' in predictions and 'corner_mask' in targets:
            corner_pred = predictions['corner_heatmap']
            corner_target = targets['corner_mask']
            
            # Debug shape information
            # print(f"Corner pred shape: {corner_pred.shape}")
            # print(f"Corner target shape: {corner_target.shape}")
            
            corner_loss_value = self.corner_loss(corner_pred, corner_target)
            losses['corner_loss'] = corner_loss_value
            total_loss += self.corner_weight * corner_loss_value
        
        # Line detection loss (if available)
        if 'line_endpoints' in predictions and 'lines' in targets:
            line_pred = predictions['line_endpoints']
            line_target = targets['lines']
            
            line_loss_value = self.line_loss(line_pred, line_target)
            losses['line_loss'] = line_loss_value
            total_loss += self.line_weight * line_loss_value
        
        # Add regularization if no other losses computed
        if total_loss == 0:
            # Fallback loss to prevent training issues
            if 'corner_heatmap' in predictions:
                total_loss = torch.mean(predictions['corner_heatmap']) * 0.001
        
        losses['total_loss'] = total_loss
        return losses