import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

class BlueprintAugmentation:
    """Custom augmentation pipeline for blueprint images"""
    
    def __init__(self, config, mode='train'):
        self.config = config
        self.mode = mode
        self.transform = self._build_transform()
    
    def _build_transform(self):
        """Build augmentation pipeline"""
        if self.mode == 'train' and self.config.AUGMENT_DATA:
            return A.Compose([
                A.Resize(*self.config.INPUT_SIZE),
                
                # Geometric augmentations (minimal for blueprints)
                A.Rotate(
                    limit=self.config.ROTATION_RANGE,
                    border_mode=cv2.BORDER_CONSTANT,
                    value=255,  # White padding
                    p=0.3
                ),
                A.RandomRotate90(p=0.2),
                
                # Photometric augmentations
                A.RandomBrightnessContrast(
                    brightness_limit=self.config.BRIGHTNESS_RANGE,
                    contrast_limit=self.config.CONTRAST_RANGE,
                    p=0.4
                ),
                
                # Add slight blur to simulate scanning artifacts
                A.OneOf([
                    A.GaussianBlur(blur_limit=3),
                    A.MotionBlur(blur_limit=3),
                ], p=self.config.BLUR_PROBABILITY),
                
                # Normalize and convert to tensor
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(*self.config.INPUT_SIZE),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __call__(self, image):
        return self.transform(image=image)