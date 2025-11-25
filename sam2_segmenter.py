"""
SAM2 Video Segmentation Wrapper for Real-Time Inference
"""
import torch
import numpy as np
from typing import List, Optional, Tuple
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
import os


class SAM2VideoSegmenter:
    """Wrapper for SAM2 video predictor optimized for real-time inference"""
    
    def __init__(self, model_cfg: str = 'sam2_hiera_s.yaml', 
                 checkpoint: Optional[str] = None,
                 device: str = 'cuda',
                 use_half_precision: bool = True):
        """
        Initialize SAM2 video segmenter
        
        Args:
            model_cfg: Model configuration file name
            checkpoint: Path to checkpoint file (auto-download if None)
            device: Device to run on ('cuda' or 'cpu')
            use_half_precision: Use FP16 for faster inference
        """
        self.device = device
        self.use_half_precision = use_half_precision and device == 'cuda'
        
        print(f"Initializing SAM2 on {device}...")
        
        # For real-time processing, we'll use the image predictor instead of video predictor
        # This is faster for frame-by-frame processing without temporal tracking
        try:
            # Try to use the image predictor for faster inference
            from sam2.build_sam import build_sam2
            self.predictor = build_sam2(model_cfg, checkpoint, device=device)
            self.image_predictor = SAM2ImagePredictor(self.predictor)
            print(f"SAM2 model loaded successfully: {model_cfg}")
            
        except Exception as e:
            print(f"Error loading SAM2: {e}")
            raise
        
        # Move to half precision if requested
        if self.use_half_precision:
            self.predictor.half()
            print("Using FP16 half precision for faster inference")
        
        self.current_frame = None
    
    def segment_frame(self, frame: np.ndarray, 
                     bboxes: List[Tuple[int, int, int, int]]) -> List[np.ndarray]:
        """
        Segment objects in a frame using bounding box prompts
        
        Args:
            frame: Input frame (BGR format, H x W x 3)
            bboxes: List of bounding boxes as (x, y, w, h) tuples
            
        Returns:
            List of segmentation masks (binary, H x W)
        """
        if not bboxes:
            return []
        
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Set the image for prediction
        self.image_predictor.set_image(frame_rgb)
        
        masks = []
        
        for bbox in bboxes:
            x, y, w, h = bbox
            # Convert to SAM2 format [x1, y1, x2, y2]
            box = np.array([x, y, x + w, y + h])
            
            try:
                # Predict with box prompt
                with torch.inference_mode():
                    mask_output, _, _ = self.image_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=box[None, :],  # Add batch dimension
                        multimask_output=False,  # Single mask for speed
                    )
                
                # Get the mask (remove batch dimension)
                mask = mask_output[0]
                masks.append(mask)
                
            except Exception as e:
                print(f"Error segmenting bbox {bbox}: {e}")
                # Return empty mask on error
                masks.append(np.zeros((frame.shape[0], frame.shape[1]), dtype=bool))
        
        return masks
    
    def reset(self):
        """Reset the predictor state"""
        self.current_frame = None
        # Clear CUDA cache to free memory
        if self.device == 'cuda':
            torch.cuda.empty_cache()


# Import cv2 here for the color conversion
import cv2
