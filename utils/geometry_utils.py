import numpy as np
import math
from typing import List, Tuple, Dict

class GeometryUtils:
    """Utility functions for geometric operations"""
    
    @staticmethod
    def calculate_line_angle(line: np.ndarray) -> float:
        """Calculate angle of a line in degrees"""
        x1, y1, x2, y2 = line
        return math.degrees(math.atan2(y2 - y1, x2 - x1))
    
    @staticmethod
    def calculate_line_length(line: np.ndarray) -> float:
        """Calculate length of a line"""
        x1, y1, x2, y2 = line
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    
    @staticmethod
    def find_line_intersections(lines: np.ndarray) -> List[Tuple[float, float]]:
        """Find all intersection points between lines"""
        intersections = []
        
        for i in range(len(lines)):
            for j in range(i+1, len(lines)):
                intersection = GeometryUtils._line_intersection(lines[i], lines[j])
                if intersection is not None:
                    intersections.append(intersection)
        
        return intersections
    
    @staticmethod
    def _line_intersection(line1: np.ndarray, line2: np.ndarray) -> Tuple[float, float]:
        """Calculate intersection point of two lines"""
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return None
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = x1 + t*(x2-x1)
            y = y1 + t*(y2-y1)
            return (x, y)
        
        return None
    
    @staticmethod
    def group_parallel_lines(lines: np.ndarray, angle_threshold: float = 5.0) -> Dict:
        """Group lines that are parallel within threshold"""
        if len(lines) == 0:
            return {}
        
        groups = {}
        angles = [GeometryUtils.calculate_line_angle(line) for line in lines]
        
        # Normalize angles to [0, 180)
        normalized_angles = [(angle % 180) for angle in angles]
        
        group_id = 0
        used = [False] * len(lines)
        
        for i, angle in enumerate(normalized_angles):
            if used[i]:
                continue
            
            # Start new group
            group = [i]
            used[i] = True
            
            # Find parallel lines
            for j, other_angle in enumerate(normalized_angles):
                if i != j and not used[j]:
                    angle_diff = min(abs(angle - other_angle), 
                                   180 - abs(angle - other_angle))
                    if angle_diff <= angle_threshold:
                        group.append(j)
                        used[j] = True
            
            groups[f'group_{group_id}'] = {
                'line_indices': group,
                'average_angle': np.mean([normalized_angles[idx] for idx in group]),
                'lines': [lines[idx] for idx in group]
            }
            group_id += 1
        
        return groups
    
    @staticmethod
    def filter_short_lines(lines: np.ndarray, min_length: float = 20.0) -> np.ndarray:
        """Filter out lines shorter than minimum length"""
        if len(lines) == 0:
            return lines
        
        filtered_lines = []
        for line in lines:
            if GeometryUtils.calculate_line_length(line) >= min_length:
                filtered_lines.append(line)
        
        return np.array(filtered_lines)