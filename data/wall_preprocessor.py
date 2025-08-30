import cv2
import numpy as np
from typing import Tuple, List, Dict

class WallPreprocessor:
    """Preprocessor specifically for hand-drawn blueprint images"""
    
    def __init__(self, config):
        self.config = config
    
    def preprocess_blueprint(self, image: np.ndarray) -> Dict:
        """Complete preprocessing pipeline for blueprint images"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Enhance the image
        enhanced = self._enhance_image(gray)
        
        # Extract features
        corners = self._detect_corners(enhanced)
        lines = self._detect_lines(enhanced)
        
        # Clean and filter detections
        corners = self._filter_corners(corners, image.shape)
        lines = self._filter_lines(lines, image.shape)
        
        return {
            'enhanced_image': enhanced,
            'corners': corners,
            'lines': lines,
            'original_shape': image.shape
        }
    
    def _enhance_image(self, gray: np.ndarray) -> np.ndarray:
        """Enhance image for better line and corner detection"""
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(filtered)
        
        # Apply adaptive threshold
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Clean up with morphological operations
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    def _detect_corners(self, image: np.ndarray) -> np.ndarray:
        """Detect corners using Harris corner detection"""
        corners = cv2.goodFeaturesToTrack(
            image,
            maxCorners=self.config.MAX_CORNERS,
            qualityLevel=self.config.CORNER_QUALITY_LEVEL,
            minDistance=self.config.CORNER_MIN_DISTANCE,
            k=self.config.HARRIS_K
        )
        
        if corners is not None:
            return corners.reshape(-1, 2)
        return np.array([])
    
    def _detect_lines(self, image: np.ndarray) -> np.ndarray:
        """Detect lines using Hough Line Transform"""
        edges = cv2.Canny(
            image,
            self.config.EDGE_THRESHOLD_LOW,
            self.config.EDGE_THRESHOLD_HIGH
        )
        
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=self.config.LINE_THRESHOLD,
            minLineLength=self.config.MIN_LINE_LENGTH,
            maxLineGap=self.config.MAX_LINE_GAP
        )
        
        if lines is not None:
            return lines.reshape(-1, 4)
        return np.array([])
    
    def _filter_corners(self, corners: np.ndarray, image_shape: Tuple) -> np.ndarray:
        """Filter and clean detected corners"""
        if len(corners) == 0:
            return corners
        
        h, w = image_shape[:2]
        
        # Remove corners too close to image borders
        border_margin = 10
        valid_corners = []
        
        for corner in corners:
            x, y = corner
            if (border_margin < x < w - border_margin and 
                border_margin < y < h - border_margin):
                valid_corners.append(corner)
        
        return np.array(valid_corners)
    
    def _filter_lines(self, lines: np.ndarray, image_shape: Tuple) -> np.ndarray:
        """Filter and clean detected lines"""
        if len(lines) == 0:
            return lines
        
        h, w = image_shape[:2]
        valid_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line
            
            # Calculate line length
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            
            # Filter by length and position
            if (length >= self.config.MIN_LINE_LENGTH and
                0 <= x1 < w and 0 <= y1 < h and
                0 <= x2 < w and 0 <= y2 < h):
                valid_lines.append(line)
        
        return np.array(valid_lines)