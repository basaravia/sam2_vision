"""
Real-Time Video Segmentation with SAM2
Main application for face detection and segmentation using webcam
"""
import cv2
import numpy as np
import torch
import sys
from pathlib import Path

# Import local modules
from config import (
    CAMERA_CONFIG, SAM2_CONFIG, DETECTION_CONFIG, 
    VISUALIZATION_CONFIG, COLOR_PALETTE, PERFORMANCE_CONFIG
)
from face_detector import FaceDetector
from sam2_segmenter import SAM2VideoSegmenter
from visualizer import Visualizer


def check_system():
    """Check system requirements"""
    print("=" * 60)
    print("System Check")
    print("=" * 60)
    
    # Check CUDA
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Check OpenCV
    print(f"OpenCV Version: {cv2.__version__}")
    
    # Check camera
    cap = cv2.VideoCapture(CAMERA_CONFIG['device_id'])
    camera_ok = cap.isOpened()
    print(f"Camera Available: {camera_ok}")
    if camera_ok:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera Resolution: {width}x{height}")
    cap.release()
    
    print("=" * 60)
    
    if not camera_ok:
        print("ERROR: No camera detected!")
        return False
    
    return True


def main():
    """Main application loop"""
    
    # Check system
    if not check_system():
        print("\nSystem check failed. Please fix the issues above.")
        return 1
    
    print("\nInitializing components...")
    
    # Initialize face detector
    detector = FaceDetector(
        scale_factor=DETECTION_CONFIG['scale_factor'],
        min_neighbors=DETECTION_CONFIG['min_neighbors'],
        min_size=DETECTION_CONFIG['min_size'],
        max_size=DETECTION_CONFIG['max_size']
    )
    print("✓ Face detector initialized")
    
    # Initialize SAM2 segmenter
    try:
        segmenter = SAM2VideoSegmenter(
            model_cfg=SAM2_CONFIG['model_cfg'],
            checkpoint=SAM2_CONFIG['checkpoint'],
            device=SAM2_CONFIG['device'],
            use_half_precision=SAM2_CONFIG['use_half_precision']
        )
        print("✓ SAM2 segmenter initialized")
    except Exception as e:
        print(f"ERROR: Failed to initialize SAM2: {e}")
        print("\nTrying to download SAM2 checkpoint...")
        print("This may take a few minutes on first run...")
        return 1
    
    # Initialize visualizer
    visualizer = Visualizer(
        color_palette=COLOR_PALETTE,
        mask_alpha=VISUALIZATION_CONFIG['mask_alpha']
    )
    print("✓ Visualizer initialized")
    
    # Open camera
    cap = cv2.VideoCapture(CAMERA_CONFIG['device_id'])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_CONFIG['width'])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_CONFIG['height'])
    cap.set(cv2.CAP_PROP_FPS, CAMERA_CONFIG['fps'])
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        return 1
    
    print("\n" + "=" * 60)
    print("Starting Real-Time Face Segmentation")
    print("=" * 60)
    print("Controls:")
    print("  SPACE - Pause/Resume")
    print("  Q     - Quit")
    print("=" * 60)
    
    paused = False
    frame_count = 0
    
    try:
        while True:
            if not paused:
                # Capture frame
                ret, frame = cap.read()
                if not ret:
                    print("ERROR: Failed to capture frame")
                    break
                
                frame_count += 1
                
                # Skip frames if configured
                if PERFORMANCE_CONFIG['skip_frames'] > 0:
                    if frame_count % (PERFORMANCE_CONFIG['skip_frames'] + 1) != 0:
                        continue
                
                # Detect faces
                bboxes = detector.detect(frame)
                
                # Limit number of faces
                if len(bboxes) > PERFORMANCE_CONFIG['max_faces']:
                    bboxes = bboxes[:PERFORMANCE_CONFIG['max_faces']]
                
                # Segment faces with SAM2
                masks = []
                if bboxes:
                    try:
                        masks = segmenter.segment_frame(frame, bboxes)
                    except Exception as e:
                        print(f"Segmentation error: {e}")
                        masks = []
                
                # Visualize results
                display_frame = frame.copy()
                
                # Draw masks
                if masks:
                    display_frame = visualizer.draw_masks(display_frame, masks)
                
                # Draw bounding boxes
                if bboxes:
                    display_frame = visualizer.draw_bboxes(
                        display_frame, 
                        bboxes,
                        color=VISUALIZATION_CONFIG['bbox_color'],
                        thickness=VISUALIZATION_CONFIG['bbox_thickness']
                    )
                
                # Add FPS counter
                if VISUALIZATION_CONFIG['show_fps']:
                    display_frame = visualizer.add_fps_counter(
                        display_frame,
                        color=VISUALIZATION_CONFIG['fps_color']
                    )
                
                # Add face count
                info_text = f"Faces detected: {len(bboxes)}"
                display_frame = visualizer.add_info_text(display_frame, info_text)
                
                # Show frame
                cv2.imshow(VISUALIZATION_CONFIG['window_name'], display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                print("\nQuitting...")
                break
            elif key == ord(' '):  # SPACE
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"\n{status}")
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    
    finally:
        # Cleanup
        print("\nCleaning up...")
        cap.release()
        cv2.destroyAllWindows()
        segmenter.reset()
        print("Done!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
