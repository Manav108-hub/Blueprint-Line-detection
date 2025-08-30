from datetime import datetime
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from typing import Dict, List

class Visualizer:
    """Visualization utilities for wall detection results"""
    
    def __init__(self, config):
        self.config = config
        self.colors = {
            'corners': (255, 0, 0),     # Red
            'lines': (0, 255, 0),       # Green
            'walls': (0, 0, 255),       # Blue
            'intersections': (255, 255, 0)  # Yellow
        }
    
    def visualize_detections(self, image: np.ndarray, detections: Dict, 
                           save_path: str = None) -> np.ndarray:
        """Visualize all detections on the image"""
        vis_image = image.copy()
        
        # Draw lines
        if 'lines' in detections and len(detections['lines']) > 0:
            self._draw_lines(vis_image, detections['lines'])
        
        # Draw corners
        if 'corners' in detections and len(detections['corners']) > 0:
            self._draw_corners(vis_image, detections['corners'])
        
        # Draw intersections
        if 'intersections' in detections and len(detections['intersections']) > 0:
            self._draw_intersections(vis_image, detections['intersections'])
        
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
        
        return vis_image
    
    def _draw_lines(self, image: np.ndarray, lines: List):
        """Draw detected lines"""
        for line in lines:
            if isinstance(line, dict):
                # Line with metadata
                x1, y1 = line['start']
                x2, y2 = line['end']
                thickness = 3 if line.get('is_wall', False) else 2
            else:
                # Simple line array
                x1, y1, x2, y2 = line
                thickness = 2
            
            cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), 
                    self.colors['lines'], thickness)
    
    def _draw_corners(self, image: np.ndarray, corners: List):
        """Draw detected corners"""
        for corner in corners:
            if isinstance(corner, dict):
                x, y = corner['position']
                radius = 8 if corner.get('is_intersection', False) else 5
            else:
                x, y = corner
                radius = 5
            
            cv2.circle(image, (int(x), int(y)), radius, self.colors['corners'], -1)
    
    def _draw_intersections(self, image: np.ndarray, intersections: List):
        """Draw intersection points"""
        for intersection in intersections:
            x, y = intersection
            cv2.circle(image, (int(x), int(y)), 6, self.colors['intersections'], -1)
    
    def save_detections_as_json(self, detections: Dict, image_path: str, 
                               output_dir: str) -> str:
        """Save detections in JSON format"""
        # Prepare JSON data
        json_data = {
            'image_path': image_path,
            'timestamp': datetime.now().isoformat(),
            'detections': {
                'corners': [],
                'lines': [],
                'walls': [],
                'intersections': []
            },
            'metadata': {
                'image_shape': detections.get('image_shape', []),
                'processing_config': {
                    'edge_threshold_low': self.config.EDGE_THRESHOLD_LOW,
                    'edge_threshold_high': self.config.EDGE_THRESHOLD_HIGH,
                    'corner_quality_level': self.config.CORNER_QUALITY_LEVEL
                }
            }
        }
        
        # Process corners
        if 'corners' in detections:
            for i, corner in enumerate(detections['corners']):
                if isinstance(corner, dict):
                    corner_data = corner
                else:
                    corner_data = {
                        'id': i,
                        'position': {'x': float(corner[0]), 'y': float(corner[1])},
                        'confidence': 1.0
                    }
                json_data['detections']['corners'].append(corner_data)
        
        # Process lines
        if 'lines' in detections:
            for i, line in enumerate(detections['lines']):
                if isinstance(line, dict):
                    line_data = line
                else:
                    x1, y1, x2, y2 = line
                    line_data = {
                        'id': i,
                        'start': {'x': float(x1), 'y': float(y1)},
                        'end': {'x': float(x2), 'y': float(y2)},
                        'length': float(np.sqrt((x2-x1)**2 + (y2-y1)**2)),
                        'angle': float(np.degrees(np.arctan2(y2-y1, x2-x1))),
                        'type': 'detected_line'
                    }
                json_data['detections']['lines'].append(line_data)
        
        # Process intersections
        if 'intersections' in detections:
            for i, intersection in enumerate(detections['intersections']):
                intersection_data = {
                    'id': i,
                    'position': {'x': float(intersection[0]), 'y': float(intersection[1])},
                    'type': 'line_intersection'
                }
                json_data['detections']['intersections'].append(intersection_data)
        
        # Save JSON file
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        json_path = os.path.join(output_dir, f"{base_name}_detections.json")
        
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        return json_path