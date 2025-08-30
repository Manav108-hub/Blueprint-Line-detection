import torch
import torch.nn as nn
import torch.nn.functional as F

class BlueprintWallDetector(nn.Module):
    """Neural network for detecting walls and corners in hand-drawn blueprints"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Feature extraction backbone
        self.backbone = self._build_backbone()
        
        # Corner detection head
        self.corner_head = self._build_corner_head()
        
        # Line detection head (optional, if you want to predict line endpoints)
        self.line_head = self._build_line_head()
        
    def _build_backbone(self):
        """Build feature extraction backbone"""
        return nn.Sequential(
            # Block 1: 512x512 -> 256x256
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            # Block 2: 256x256 -> 128x128
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            # Block 3: 128x128 -> 64x64
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            # Block 4: 64x64 -> 64x64 (no pooling, maintain spatial resolution)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
    
    def _build_corner_head(self):
        """Build corner detection head that outputs heatmap"""
        return nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # Output single channel heatmap - this is causing the mismatch
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()  # Output probability map
        )
    
    def _build_line_head(self):
        """Build line detection head for predicting line endpoints"""
        max_lines = getattr(self.config, 'MAX_LINES', 100)
        
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(256 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, max_lines * 4)  # 4 coordinates per line (x1, y1, x2, y2)
        )
    
    def forward(self, x):
        # Feature extraction
        features = self.backbone(x)
        
        # Corner detection - outputs [B, 1, H, W]
        corner_heatmap = self.corner_head(features)
        
        # Line detection - outputs [B, max_lines * 4]
        line_features = self.line_head(features)
        
        # Reshape line outputs
        batch_size = x.shape[0]
        max_lines = getattr(self.config, 'MAX_LINES', 100)
        line_endpoints = line_features.view(batch_size, max_lines, 4)
        
        return {
            'corner_heatmap': corner_heatmap,  # Shape: [B, 1, 64, 64]
            'line_endpoints': line_endpoints   # Shape: [B, max_lines, 4]
        }