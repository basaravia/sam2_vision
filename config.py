"""
Configuration file for Real-Time Video Segmentation with SAM2
"""
import torch
import os

# Camera Configuration
CAMERA_CONFIG = {
    'device_id': 0,  # USB camera index (0 for first camera)
    'width': 640,    # Resolution width
    'height': 480,   # Resolution height
    'fps': 30,       # Target FPS
}

# SAM2 Configuration
SAM2_CONFIG = {
    'model_cfg': 'sam2_hiera_s.yaml',  # Model config: tiny (t), small (s), base_plus (b+), large (l)
    'checkpoint': None,  # Will be auto-downloaded if None
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'use_half_precision': True,  # Use FP16 for faster inference on GPU
}

# Face Detection Configuration
DETECTION_CONFIG = {
    'scale_factor': 1.1,      # Scale factor for Haar Cascade
    'min_neighbors': 5,       # Minimum neighbors for detection
    'min_size': (30, 30),     # Minimum face size
    'max_size': (300, 300),   # Maximum face size
}

# Visualization Configuration
VISUALIZATION_CONFIG = {
    'mask_alpha': 0.5,        # Transparency for segmentation masks (0-1)
    'bbox_color': (0, 255, 0),  # Bounding box color (BGR)
    'bbox_thickness': 2,      # Bounding box line thickness
    'show_fps': True,         # Show FPS counter
    'fps_color': (0, 255, 255),  # FPS text color (BGR)
    'window_name': 'SAM2 Real-Time Face Segmentation',
}

# Color palette for multiple faces (BGR format)
COLOR_PALETTE = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
    (0, 255, 255),    # Yellow
    (128, 0, 128),    # Purple
    (255, 165, 0),    # Orange
]

# Performance Configuration
PERFORMANCE_CONFIG = {
    'skip_frames': 0,  # Process every Nth frame (0 = process all frames)
    'max_faces': 5,    # Maximum number of faces to track simultaneously
}
