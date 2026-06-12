"""
Fish Tracking Script
Detects and tracks fish across video frames using YOLOv8
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path


class FishTracker:
    def __init__(self, model_path=None):
        """
        Initialize Fish Tracker
        
        Args:
            model_path: Path to trained YOLOv8 model
        """
        if model_path is None:
            # Default path to best model
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                     'runs', 'train', 'fish_detection', 'weights', 'best.pt')
        
        if not os.path.exists(model_path):
            print(f"❌ Model not found: {model_path}")
            print("📌 Please train the model first using train_model.py")
            self.model = None
            self.colors = None
            return
        
        print(f"📦 Loading model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Colors for visualization
        np.random.seed(42)
        self.colors = np.random.randint(0, 255, size=(100, 3), dtype='uint8')
        
        print("✅ Model loaded successfully!")
    
    def detect_and_track_frames(self, frames_dir, output_dir=None, conf_threshold=0.25):
        """
        Detect and track fish in sequence of frames
        
        Args:
            frames_dir: Directory containing frames
            output_dir: Output directory for results
            conf_threshold: Confidence threshold for detection
        """
        
        # Check if model is loaded
        if self.model is None:
            print("❌ Model not loaded. Please train the model first.")
            return None
        
        if not os.path.exists(frames_dir):
            print(f"❌ Frames directory not found: {frames_dir}")
            return None
        
        # Create output directory
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output', 'tracked_frames')
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all image files
        frame_files = sorted([f for f in os.listdir(frames_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if not frame_files:
            print(f"❌ No frames found in: {frames_dir}")
            return
        
        print(f"\n🎬 Processing {len(frame_files)} frames...")
        print(f"📁 Input: {frames_dir}")
        print(f"📁 Output: {output_dir}\n")
        
        track_history = {}  # Track ID -> list of positions
        
        for idx, frame_file in enumerate(frame_files):
            frame_path = os.path.join(frames_dir, frame_file)
            frame = cv2.imread(frame_path)
            
            if frame is None:
                print(f"⚠️  Could not read frame: {frame_file}")
                continue
            
            # Run detection
            results = self.model(frame, conf=conf_threshold, verbose=False)
            
            # Draw detections
            annotated_frame = self.draw_detections(frame, results[0], track_history)
            
            # Save result
            output_path = os.path.join(output_dir, frame_file)
            cv2.imwrite(output_path, annotated_frame)
            
            if (idx + 1) % 10 == 0:
                print(f"✓ Processed {idx + 1}/{len(frame_files)} frames")
        
        print(f"\n✅ Processing complete!")
        print(f"📊 Total frames processed: {idx + 1}")
        print(f"📁 Results saved to: {output_dir}")
        
        return output_dir
    
    def draw_detections(self, frame, result, track_history):
        """
        Draw detections on frame
        
        Args:
            frame: Input frame
            result: YOLO detection result
            track_history: Dictionary to track object history
        
        Returns:
            Annotated frame
        """
        
        boxes = result.boxes
        if boxes is None:
            return frame
        
        for box in boxes:
            # Get box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            
            # Get color for this class
            color = self.colors[cls % len(self.colors)].tolist()
            
            # Draw bounding box
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Draw label
            label = f'Fish {conf:.2f}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            # Label background
            cv2.rectangle(frame, 
                        (int(x1), int(y1) - 25), 
                        (int(x1) + label_size[0], int(y1)), 
                        color, -1)
            
            # Label text
            cv2.putText(frame, label, 
                      (int(x1), int(y1) - 5),
                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, 
                      (255, 255, 255), 2)
        
        return frame
    
    def create_video_from_frames(self, frames_dir, output_video_path=None, fps=10):
        """
        Create video from processed frames
        
        Args:
            frames_dir: Directory containing processed frames
            output_video_path: Output video file path
            fps: Frames per second
        """
        
        frame_files = sorted([f for f in os.listdir(frames_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if not frame_files:
            print("❌ No frames found")
            return
        
        # Read first frame to get dimensions
        first_frame = cv2.imread(os.path.join(frames_dir, frame_files[0]))
        height, width, _ = first_frame.shape
        
        # Create video writer
        if output_video_path is None:
            output_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                            'output', 'fish_tracking.mp4')
        
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        print(f"\n🎥 Creating video: {output_video_path}")
        print(f"📊 Frames: {len(frame_files)}, FPS: {fps}")
        
        for frame_file in frame_files:
            frame_path = os.path.join(frames_dir, frame_file)
            frame = cv2.imread(frame_path)
            video_writer.write(frame)
        
        video_writer.release()
        print(f"✅ Video saved: {output_video_path}")
        
        return output_video_path


if __name__ == "__main__":
    # Initialize tracker
    tracker = FishTracker()
    
    # Process frames
    frames_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Dataset', 'Video', 'images')
    
    # Detect and track
    output_dir = tracker.detect_and_track_frames(frames_dir, conf_threshold=0.25)
    
    # Create video
    if output_dir:
        tracker.create_video_from_frames(output_dir, fps=10)
