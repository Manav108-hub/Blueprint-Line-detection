class WallDetectorConfig:
    """Configuration class for wall detection model"""
    
    def __init__(self):
        # Image processing
        self.INPUT_SIZE = (512, 512)  # (height, width)
        
        # Training parameters
        self.BATCH_SIZE = 8
        self.LEARNING_RATE = 1e-3
        self.EPOCHS = 50
        self.EARLY_STOPPING_PATIENCE = 20
        
        # Data augmentation
        self.AUGMENT_DATA = True
        self.ROTATION_RANGE = 5  # degrees
        self.BRIGHTNESS_RANGE = 0.1
        self.CONTRAST_RANGE = 0.1
        self.BLUR_PROBABILITY = 0.2
        
        # Corner detection parameters
        self.MAX_CORNERS = 200
        self.CORNER_QUALITY_LEVEL = 0.01
        self.CORNER_MIN_DISTANCE = 10
        self.HARRIS_K = 0.04
        
        # Line detection parameters
        self.MAX_LINES = 100  # Maximum number of lines to detect
        self.EDGE_THRESHOLD_LOW = 50
        self.EDGE_THRESHOLD_HIGH = 150
        self.LINE_THRESHOLD = 50
        self.MIN_LINE_LENGTH = 30
        self.MAX_LINE_GAP = 10
        
        # Wall classification
        self.WALL_CLASSES = ['wall', 'door', 'window', 'other']
        self.MIN_WALL_LENGTH = 50
        
        # Model architecture
        self.HIDDEN_DIM = 256
        self.NUM_LAYERS = 3
        self.DROPOUT = 0.1
        
        # Loss weights
        self.CORNER_LOSS_WEIGHT = 1.0
        self.LINE_LOSS_WEIGHT = 1.0
        self.CLASSIFICATION_LOSS_WEIGHT = 0.5
        
        # NMS parameters
        self.NMS_THRESHOLD = 0.5
        self.SCORE_THRESHOLD = 0.5