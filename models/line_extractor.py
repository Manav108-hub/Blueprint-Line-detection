import torch
import torch.nn as nn
import numpy as np
import cv2

class LineExtractor(nn.Module):
    """Neural network for extracting line segments from blueprints"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Encoder for feature extraction
        self.encoder = self._build_encoder()
        
        # Decoder for line segmentation
        self.decoder = self._build_decoder()
        
        # Line endpoint regressor
        self.endpoint_regressor = self._build_endpoint_regressor()
    
    def _build_encoder(self):
        """Build encoder network"""
        return nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
    
    def _build_decoder(self):
        """Build decoder for line segmentation"""
        return nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def _build_endpoint_regressor(self):
        """Build endpoint regression head"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, self.config.MAX_CORNERS * 4)
        )
    
    def forward(self, x):
        # Encode
        features = self.encoder(x)
        
        # Decode to line mask
        line_mask = self.decoder(features)
        
        # Predict endpoints
        endpoints = self.endpoint_regressor(features)
        endpoints = endpoints.view(-1, self.config.MAX_CORNERS, 4)
        
        return {
            'line_mask': line_mask,
            'endpoints': endpoints
        }