import torch
import cv2
import numpy as np
import json
import os
from typing import Dict, List, Tuple
from datetime import datetime
import albumentations as A
from albumentations.pytorch import ToTensorV2

from models.corner_detector import BlueprintWallDetector
from utils.geometry_utils import GeometryUtils
from utils.visualization import Visualizer
from data.wall_preprocessor import WallPreprocessor

class WallPredictor:
    """Main predictor class for wall detection from blueprints"""
    
    def __init__(self, model_path: str, config, device='cpu'):
        self.config = config
        self.device = torch.device(device)
        
        # Load trained model
        self.model = self._load_model(model_path)
        
        # Initialize components
        self.preprocessor = WallPreprocessor(config)
        self.visualizer = Visualizer(config)
        
        # Image transformation pipeline
        self.transform = A.Compose([
            A.Resize(*config.INPUT_SIZE),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    
    def _load_model(self, model_path: str) -> BlueprintWallDetector:
        """Load trained model from checkpoint"""
        # Fix for PyTorch 2.6 - add weights_only=False
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        model = BlueprintWallDetector(self.config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def predict(self, image_path: str, output_dir: str = None) -> Dict:
        """
        Main prediction function that returns detected lines in JSON format
        
        Args:
            image_path: Path to input blueprint image
            output_dir: Directory to save outputs (optional)
            
        Returns:
            Dictionary containing all detections including lines in JSON format
        """
        # Load and preprocess image
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Traditional CV preprocessing for comparison
        cv_results = self.preprocessor.preprocess_blueprint(image_rgb)
        
        # Neural network inference
        nn_results = self._predict_with_nn(image_rgb)
        
        # Combine results
        combined_results = self._combine_detections(cv_results, nn_results)
        
        # Post-process detections
        final_detections = self._post_process_detections(
            combined_results, image_rgb.shape
        )
        
        # Convert to JSON format
        json_output = self._format_as_json(final_detections, image_path)
        
        # Save outputs if directory provided
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
            # Save JSON
            json_path = self._save_json_output(json_output, image_path, output_dir)
            
            # Save visualization
            vis_image = self.visualizer.visualize_detections(
                image_rgb, final_detections
            )
            vis_path = os.path.join(
                output_dir,
                f"{os.path.splitext(os.path.basename(image_path))[0]}_visualization.jpg"
            )
            cv2.imwrite(vis_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
            
            json_output['output_files'] = {
                'json_path': json_path,
                'visualization_path': vis_path
            }
        
        return json_output
    
    def _predict_with_nn(self, image: np.ndarray) -> Dict:
        """Predict using neural network"""
        # Prepare input tensor
        transformed = self.transform(image=image)
        input_tensor = transformed['image'].unsqueeze(0).to(self.device)
        
        # Forward pass
        with torch.no_grad():
            predictions = self.model(input_tensor)
        
        # Process outputs
        corner_heatmap = predictions['corner_heatmap'].cpu().numpy()[0, 0]
        line_endpoints = predictions['line_endpoints'].cpu().numpy()[0]
        
        # Extract corners from heatmap
        corners = self._extract_corners_from_heatmap(corner_heatmap, image.shape)
        
        # Extract lines from endpoints
        lines = self._extract_lines_from_endpoints(line_endpoints, image.shape)
        
        return {
            'corners': corners,
            'lines': lines,
            'corner_heatmap': corner_heatmap
        }
    
    def _extract_corners_from_heatmap(self, heatmap: np.ndarray, 
                                    original_shape: Tuple) -> np.ndarray:
        """Extract corner coordinates from heatmap"""
        h, w = original_shape[:2]
        heatmap_h, heatmap_w = heatmap.shape
        
        # Find peaks in heatmap
        threshold = 0.5
        corners = []
        
        # Find local maxima
        for y in range(1, heatmap_h-1):
            for x in range(1, heatmap_w-1):
                if (heatmap[y, x] > threshold and
                    heatmap[y, x] > heatmap[y-1:y+2, x-1:x+2].mean()):
                    # Convert back to original image coordinates
                    orig_x = x * w / heatmap_w
                    orig_y = y * h / heatmap_h
                    corners.append([orig_x, orig_y])
        
        return np.array(corners)
    
    def _extract_lines_from_endpoints(self, endpoints: np.ndarray, 
                                    original_shape: Tuple) -> np.ndarray:
        """Extract lines from predicted endpoints"""
        h, w = original_shape[:2]
        lines = []
        
        # Reshape and denormalize endpoints
        valid_endpoints = endpoints[endpoints.sum(axis=1) > 0]
        
        for endpoint in valid_endpoints:
            x1, y1, x2, y2 = endpoint
            # Denormalize coordinates
            x1, x2 = x1 * w, x2 * w
            y1, y2 = y1 * h, y2 * h
            
            # Filter valid lines
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            if length > self.config.MIN_LINE_LENGTH:
                lines.append([x1, y1, x2, y2])
        
        return np.array(lines)
    
    def _combine_detections(self, cv_results: Dict, nn_results: Dict) -> Dict:
        """Combine traditional CV and neural network results"""
        # Merge corners
        all_corners = []
        if len(cv_results['corners']) > 0:
            all_corners.extend(cv_results['corners'])
        if len(nn_results['corners']) > 0:
            all_corners.extend(nn_results['corners'])
        
        # Remove duplicate corners
        if len(all_corners) > 0:
            corners = self._remove_duplicate_corners(np.array(all_corners))
        else:
            corners = np.array([])
        
        # Merge lines
        all_lines = []
        if len(cv_results['lines']) > 0:
            all_lines.extend(cv_results['lines'])
        if len(nn_results['lines']) > 0:
            all_lines.extend(nn_results['lines'])
        
        # Remove duplicate lines
        if len(all_lines) > 0:
            lines = self._remove_duplicate_lines(np.array(all_lines))
        else:
            lines = np.array([])
        
        return {
            'corners': corners,
            'lines': lines,
            'cv_corners': cv_results['corners'],
            'cv_lines': cv_results['lines'],
            'nn_corners': nn_results['corners'],
            'nn_lines': nn_results['lines']
        }
    
    def _remove_duplicate_corners(self, corners: np.ndarray, 
                                threshold: float = 10.0) -> np.ndarray:
        """Remove duplicate corners within threshold distance"""
        if len(corners) == 0:
            return corners
        
        unique_corners = []
        for corner in corners:
            is_duplicate = False
            for unique_corner in unique_corners:
                distance = np.linalg.norm(corner - unique_corner)
                if distance < threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_corners.append(corner)
        
        return np.array(unique_corners)
    
    def _remove_duplicate_lines(self, lines: np.ndarray, 
                              threshold: float = 15.0) -> np.ndarray:
        """Remove duplicate lines within threshold distance"""
        if len(lines) == 0:
            return lines
        
        unique_lines = []
        for line in lines:
            is_duplicate = False
            for unique_line in unique_lines:
                # Check if lines are similar
                if self._lines_similar(line, unique_line, threshold):
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_lines.append(line)
        
        return np.array(unique_lines)
    
    def _lines_similar(self, line1: np.ndarray, line2: np.ndarray, 
                      threshold: float) -> bool:
        """Check if two lines are similar within threshold"""
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        # Calculate distances between endpoints
        dist1 = np.sqrt((x1-x3)**2 + (y1-y3)**2) + np.sqrt((x2-x4)**2 + (y2-y4)**2)
        dist2 = np.sqrt((x1-x4)**2 + (y1-y4)**2) + np.sqrt((x2-x3)**2 + (y2-y3)**2)
        
        return min(dist1, dist2) < threshold
    
    def _post_process_detections(self, detections: Dict, 
                               image_shape: Tuple) -> Dict:
        """Post-process and enhance detections"""
        lines = detections['lines']
        corners = detections['corners']
        
        # Filter short lines
        if len(lines) > 0:
            lines = GeometryUtils.filter_short_lines(
                lines, min_length=self.config.MIN_LINE_LENGTH
            )
        
        # Find intersections
        intersections = []
        if len(lines) > 0:
            intersections = GeometryUtils.find_line_intersections(lines)
        
        # Group parallel lines
        line_groups = {}
        if len(lines) > 0:
            line_groups = GeometryUtils.group_parallel_lines(lines)
        
        # Classify wall segments
        wall_segments = self._classify_wall_segments(lines, corners)
        
        return {
            'corners': corners,
            'lines': lines,
            'intersections': intersections,
            'line_groups': line_groups,
            'wall_segments': wall_segments,
            'image_shape': image_shape
        }
    
    def _classify_wall_segments(self, lines: np.ndarray, 
                              corners: np.ndarray) -> List[Dict]:
        """Classify line segments as walls"""
        wall_segments = []
        
        if len(lines) == 0:
            return wall_segments
        
        for i, line in enumerate(lines):
            x1, y1, x2, y2 = line
            
            # Calculate properties
            length = GeometryUtils.calculate_line_length(line)
            angle = GeometryUtils.calculate_line_angle(line)
            
            # Simple wall classification based on length and angle
            is_horizontal = abs(angle) < 15 or abs(angle - 180) < 15
            is_vertical = abs(angle - 90) < 15 or abs(angle + 90) < 15
            
            wall_type = 'unknown'
            if is_horizontal or is_vertical:
                if length > 50:
                    wall_type = 'wall'
                else:
                    wall_type = 'wall_segment'
            
            wall_segment = {
                'id': i,
                'start': {'x': float(x1), 'y': float(y1)},
                'end': {'x': float(x2), 'y': float(y2)},
                'length': float(length),
                'angle': float(angle),
                'type': wall_type,
                'is_horizontal': is_horizontal,
                'is_vertical': is_vertical
            }
            
            wall_segments.append(wall_segment)
        
        return wall_segments
    
    def _convert_to_json_serializable(self, obj):
        """Recursively convert numpy arrays and other non-serializable objects to JSON serializable format"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {key: self._convert_to_json_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_json_serializable(item) for item in obj]
        else:
            return obj
    
    def _format_as_json(self, detections: Dict, image_path: str) -> Dict:
        """Format detections as structured JSON"""
        h, w = detections['image_shape'][:2]
        
        # Convert all detections to JSON serializable format
        detections_serializable = self._convert_to_json_serializable(detections)
        
        return {
            'metadata': {
                'image_path': image_path,
                'image_dimensions': {'width': int(w), 'height': int(h)},
                'timestamp': datetime.now().isoformat(),
                'model_config': {
                    'input_size': list(self.config.INPUT_SIZE) if hasattr(self.config.INPUT_SIZE, '__iter__') else self.config.INPUT_SIZE,
                    'corner_detection': {
                        'max_corners': int(self.config.MAX_CORNERS) if hasattr(self.config, 'MAX_CORNERS') else None,
                        'quality_level': float(self.config.CORNER_QUALITY_LEVEL) if hasattr(self.config, 'CORNER_QUALITY_LEVEL') else None,
                        'min_distance': float(self.config.CORNER_MIN_DISTANCE) if hasattr(self.config, 'CORNER_MIN_DISTANCE') else None
                    },
                    'line_detection': {
                        'edge_threshold_low': float(self.config.EDGE_THRESHOLD_LOW) if hasattr(self.config, 'EDGE_THRESHOLD_LOW') else None,
                        'edge_threshold_high': float(self.config.EDGE_THRESHOLD_HIGH) if hasattr(self.config, 'EDGE_THRESHOLD_HIGH') else None,
                        'min_line_length': float(self.config.MIN_LINE_LENGTH) if hasattr(self.config, 'MIN_LINE_LENGTH') else None
                    }
                }
            },
            'detections': {
                'corners': [
                    {
                        'id': i,
                        'position': {'x': float(corner[0]), 'y': float(corner[1])},
                        'normalized_position': {
                            'x': float(corner[0] / w),
                            'y': float(corner[1] / h)
                        }
                    }
                    for i, corner in enumerate(detections_serializable['corners'])
                ] if len(detections_serializable['corners']) > 0 else [],
                
                'lines': detections_serializable['wall_segments'],
                
                'intersections': [
                    {
                        'id': i,
                        'position': {'x': float(point[0]), 'y': float(point[1])},
                        'normalized_position': {
                            'x': float(point[0] / w),
                            'y': float(point[1] / h)
                        }
                    }
                    for i, point in enumerate(detections_serializable['intersections'])
                ] if len(detections_serializable['intersections']) > 0 else [],
                
                'line_groups': detections_serializable['line_groups']
            },
            'statistics': {
                'total_corners': int(len(detections['corners'])),
                'total_lines': int(len(detections['lines'])),
                'total_intersections': int(len(detections['intersections'])),
                'total_wall_segments': int(len(detections['wall_segments']))
            }
        }
    
    def _save_json_output(self, json_data: Dict, image_path: str, 
                         output_dir: str) -> str:
        """Save JSON output to file"""
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        json_path = os.path.join(output_dir, f"{base_name}_lines_output.json")
        
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        return json_path
    
    def predict_batch(self, image_paths: List[str], 
                     output_dir: str = None) -> List[Dict]:
        """Predict on multiple images"""
        results = []
        
        for image_path in image_paths:
            print(f"Processing: {os.path.basename(image_path)}")
            result = self.predict(image_path, output_dir)
            results.append(result)
        
        return results