"""
Visualization utilities for real-time video segmentation
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
import time


class Visualizer:
    """Handles visualization of segmentation results"""
    
    def __init__(self, color_palette: List[Tuple[int, int, int]], mask_alpha: float = 0.5):
        """
        Initialize visualizer
        
        Args:
            color_palette: List of BGR colors for different objects
            mask_alpha: Transparency for mask overlay (0-1)
        """
        self.color_palette = color_palette
        self.mask_alpha = mask_alpha
        self.fps_history = []
        self.last_time = time.time()
    
    def draw_masks(self, frame: np.ndarray, masks: List[np.ndarray]) -> np.ndarray:
        """
        Draw segmentation masks on frame with transparency
        
        Args:
            frame: Input frame (BGR)
            masks: List of binary masks (H, W)
            
        Returns:
            Frame with masks overlaid
        """
        if not masks:
            return frame
        
        overlay = frame.copy()
        
        for i, mask in enumerate(masks):
            if mask is None or mask.size == 0:
                continue
            
            # Get color for this mask
            color = self.color_palette[i % len(self.color_palette)]
            
            # Ensure mask is binary and correct shape
            if len(mask.shape) > 2:
                mask = mask.squeeze()
            
            # Resize mask if needed
            if mask.shape[:2] != frame.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), 
                                (frame.shape[1], frame.shape[0]), 
                                interpolation=cv2.INTER_NEAREST)
            
            # Create colored mask
            mask_bool = mask > 0.5
            overlay[mask_bool] = color
        
        # Blend with original frame
        result = cv2.addWeighted(overlay, self.mask_alpha, frame, 1 - self.mask_alpha, 0)
        return result
    
    def draw_bboxes(self, frame: np.ndarray, bboxes: List[Tuple[int, int, int, int]], 
                    color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
        """
        Draw bounding boxes on frame
        
        Args:
            frame: Input frame (BGR)
            bboxes: List of bounding boxes as (x, y, w, h)
            color: Box color (BGR)
            thickness: Line thickness
            
        Returns:
            Frame with bounding boxes
        """
        result = frame.copy()
        
        for i, (x, y, w, h) in enumerate(bboxes):
            # Use different colors for different faces
            box_color = self.color_palette[i % len(self.color_palette)]
            cv2.rectangle(result, (x, y), (x + w, y + h), box_color, thickness)
            
            # Add face number label
            label = f"Face {i+1}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(result, (x, y - label_size[1] - 5), 
                         (x + label_size[0], y), box_color, -1)
            cv2.putText(result, label, (x, y - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return result
    
    def add_fps_counter(self, frame: np.ndarray, color: Tuple[int, int, int] = (0, 255, 255)) -> np.ndarray:
        """
        Add FPS counter to frame
        
        Args:
            frame: Input frame (BGR)
            color: Text color (BGR)
            
        Returns:
            Frame with FPS counter
        """
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time) if self.last_time > 0 else 0
        self.last_time = current_time
        
        # Keep history for smoothing
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
        
        avg_fps = np.mean(self.fps_history)
        
        # Draw FPS
        fps_text = f"FPS: {avg_fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 3)  # Shadow
        cv2.putText(frame, fps_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        return frame
    
    def add_info_text(self, frame: np.ndarray, text: str, position: Tuple[int, int] = (10, 60),
                     color: Tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
        """
        Add informational text to frame
        
        Args:
            frame: Input frame (BGR)
            text: Text to display
            position: Text position (x, y)
            color: Text color (BGR)
            
        Returns:
            Frame with text
        """
        cv2.putText(frame, text, position, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)  # Shadow
        cv2.putText(frame, text, position, 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        return frame
