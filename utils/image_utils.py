import cv2
import numpy as np
import matplotlib.pyplot as plt

class ImageProcessor:
    """Utility class for image processing operations"""
    
    @staticmethod
    def enhance_blueprint(image):
        """Enhance hand-drawn blueprint image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Apply adaptive threshold
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        # Remove noise with morphological operations
        kernel = np.ones((2,2), np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    @staticmethod
    def extract_wall_candidates(image):
        """Extract potential wall lines from blueprint"""
        enhanced = ImageProcessor.enhance_blueprint(image)
        
        # Detect edges
        edges = cv2.Canny(enhanced, 50, 150, apertureSize=3)
        
        # Find lines using Hough transform
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, threshold=100,
            minLineLength=50, maxLineGap=10
        )
        
        return lines, edges
    
    @staticmethod
    def find_intersections(lines):
        """Find intersection points between lines"""
        intersections = []
        
        if lines is None or len(lines) < 2:
            return intersections
        
        for i in range(len(lines)):
            for j in range(i+1, len(lines)):
                line1 = lines[i][0]
                line2 = lines[j][0]
                
                intersection = ImageProcessor._line_intersection(line1, line2)
                if intersection is not None:
                    intersections.append(intersection)
        
        return np.array(intersections)
    
    @staticmethod
    def _line_intersection(line1, line2):
        """Calculate intersection point of two lines"""
        x1, y1, x2, y2 = line1
        x3, y3, x4, y4 = line2
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return None  # Lines are parallel
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = x1 + t*(x2-x1)
            y = y1 + t*(y2-y1)
            return (int(x), int(y))
        
        return None
    
    @staticmethod
    def visualize_detection(image, corners, lines, save_path=None):
        """Visualize detected corners and lines"""
        vis_image = image.copy()
        
        # Draw lines
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line
                cv2.line(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw corners
        if corners is not None and len(corners) > 0:
            for corner in corners:
                x, y = int(corner[0]), int(corner[1])
                cv2.circle(vis_image, (x, y), 5, (255, 0, 0), -1)
        
        if save_path:
            cv2.imwrite(save_path, vis_image)
        
        return vis_image