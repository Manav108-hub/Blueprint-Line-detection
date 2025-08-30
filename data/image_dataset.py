import torch
import torch.nn as nn
import numpy as np
import cv2
from torch.utils.data import Dataset
import os
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class BlueprintImageDataset(Dataset):
    """Dataset for processing hand-drawn blueprint images"""
    
    def __init__(self, image_paths, config, mode='train', annotations=None):
        self.image_paths = image_paths
        self.config = config
        self.mode = mode
        self.annotations = annotations  # Optional ground truth annotations
        
        # Image preprocessing pipeline
        if mode == 'train':
            self.transform = A.Compose([
                A.Resize(*config.INPUT_SIZE),
                A.RandomRotate90(p=0.2),
                A.RandomBrightnessContrast(
                    brightness_limit=config.BRIGHTNESS_RANGE,
                    contrast_limit=config.CONTRAST_RANGE,
                    p=0.3
                ),
                A.GaussianBlur(blur_limit=3, p=config.BLUR_PROBABILITY),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                A.Resize(*config.INPUT_SIZE),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess image to enhance lines and corners
        processed_image = self._preprocess_blueprint(image)
        
        # Extract corners and lines using traditional CV
        corners = self._extract_corners(processed_image)
        lines = self._extract_lines(processed_image)
        
        # Apply transformations
        transformed = self.transform(image=processed_image)
        processed_image = transformed['image']
        
        # Prepare target data with fixed sizes
        target = self._prepare_target(corners, lines, image.shape[:2])
        
        return {
            'image': processed_image,
            'corners': target['corners'],
            'corner_mask': target['corner_mask'],
            'lines': target['lines'],
            'wall_segments': target['wall_segments'],
            'image_path': image_path
        }
    
    def _preprocess_blueprint(self, image):
        """Preprocess hand-drawn blueprint to enhance lines and corners"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Apply bilateral filter to reduce noise while keeping edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(filtered)
        
        # Apply morphological operations to clean up lines
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)
        
        # Convert back to 3-channel for consistency
        return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB)
    
    def _extract_corners(self, image):
        """Extract corners using Harris corner detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Harris corner detection
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.MAX_CORNERS,
            qualityLevel=self.config.CORNER_QUALITY_LEVEL,
            minDistance=self.config.CORNER_MIN_DISTANCE,
            k=self.config.HARRIS_K
        )
        
        if corners is not None:
            corners = corners.reshape(-1, 2)
        else:
            corners = np.array([], dtype=np.float32).reshape(0, 2)
        
        return corners
    
    def _extract_lines(self, image):
        """Extract lines using Hough Line Transform"""
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Edge detection
        edges = cv2.Canny(
            gray,
            self.config.EDGE_THRESHOLD_LOW,
            self.config.EDGE_THRESHOLD_HIGH
        )
        
        # Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=self.config.LINE_THRESHOLD,
            minLineLength=self.config.MIN_LINE_LENGTH,
            maxLineGap=self.config.MAX_LINE_GAP
        )
        
        if lines is not None:
            lines = lines.reshape(-1, 4)  # [x1, y1, x2, y2]
        else:
            lines = np.array([], dtype=np.float32).reshape(0, 4)
        
        return lines
    
    def _prepare_target(self, corners, lines, image_shape):
        """Prepare target tensors for training with fixed dimensions"""
        h, w = image_shape
        
        # Create corner heatmap with fixed size - add channel dimension to match model output
        corner_mask_h, corner_mask_w = h // 4, w // 4
        corner_mask = np.zeros((1, corner_mask_h, corner_mask_w), dtype=np.float32)  # Shape: [1, H, W]
        
        if len(corners) > 0:
            for corner in corners:
                x, y = int(corner[0] // 4), int(corner[1] // 4)
                if 0 <= x < corner_mask_w and 0 <= y < corner_mask_h:
                    # Create Gaussian blob around corner
                    cv2.circle(corner_mask[0], (x, y), 3, 1.0, -1)
        
        # Prepare wall segments from lines with fixed size
        max_lines = getattr(self.config, 'MAX_LINES', 100)  # Default max lines
        wall_segments = np.zeros((max_lines, 4), dtype=np.float32)
        
        if len(lines) > 0:
            n_lines = min(len(lines), max_lines)
            # Normalize line coordinates
            normalized_lines = lines[:n_lines].copy().astype(np.float32)
            normalized_lines[:, [0, 2]] /= w  # Normalize x coordinates
            normalized_lines[:, [1, 3]] /= h  # Normalize y coordinates
            wall_segments[:n_lines] = normalized_lines
        
        # Pad corners to fixed size
        max_corners = self.config.MAX_CORNERS
        padded_corners = np.zeros((max_corners, 2), dtype=np.float32)
        if len(corners) > 0:
            n_corners = min(len(corners), max_corners)
            # Normalize corner coordinates
            normalized_corners = corners[:n_corners].copy().astype(np.float32)
            normalized_corners[:, 0] /= w  # Normalize x
            normalized_corners[:, 1] /= h  # Normalize y
            padded_corners[:n_corners] = normalized_corners
        
        # Prepare lines tensor with fixed size
        padded_lines = np.zeros((max_lines, 4), dtype=np.float32)
        if len(lines) > 0:
            n_lines = min(len(lines), max_lines)
            padded_lines[:n_lines] = lines[:n_lines].astype(np.float32)
        
        return {
            'corners': torch.FloatTensor(padded_corners),
            'corner_mask': torch.FloatTensor(corner_mask),  # Now has shape [1, H, W]
            'lines': torch.FloatTensor(padded_lines),
            'wall_segments': torch.FloatTensor(wall_segments)
        }