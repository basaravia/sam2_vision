"""
Face Detection Module using OpenCV Haar Cascades
"""
import cv2
import numpy as np
from typing import List, Tuple


class FaceDetector:
    """Face detector using Haar Cascade classifier"""
    
    def __init__(self, scale_factor=1.1, min_neighbors=5, min_size=(30, 30), max_size=(300, 300)):
        """
        Initialize face detector
        
        Args:
            scale_factor: How much the image size is reduced at each image scale
            min_neighbors: How many neighbors each candidate rectangle should have
            min_size: Minimum possible face size
            max_size: Maximum possible face size
        """
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size
        self.max_size = max_size
        
        # Load Haar Cascade classifier for frontal face detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load Haar Cascade classifier")
    
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in a frame
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of bounding boxes as (x, y, w, h) tuples
        """
        # Convert to grayscale for detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size,
            maxSize=self.max_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Convert to list of tuples
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in faces]
    
    def bbox_to_sam2_format(self, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Convert bounding box from (x, y, w, h) to SAM2 format [x1, y1, x2, y2]
        
        Args:
            bbox: Bounding box as (x, y, w, h)
            
        Returns:
            Bounding box in SAM2 format as numpy array
        """
        x, y, w, h = bbox
        return np.array([x, y, x + w, y + h])
    
    def get_sam2_prompts(self, bboxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
        """
        Convert list of bounding boxes to SAM2 prompt format
        
        Args:
            bboxes: List of bounding boxes as (x, y, w, h) tuples
            
        Returns:
            Array of bounding boxes in SAM2 format, shape (N, 4)
        """
        if not bboxes:
            return np.array([]).reshape(0, 4)
        
        return np.array([self.bbox_to_sam2_format(bbox) for bbox in bboxes])
