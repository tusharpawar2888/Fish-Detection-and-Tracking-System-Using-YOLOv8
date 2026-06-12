"""
Main Pipeline Script for Fish Detection and Tracking
Runs the complete workflow: Data Preparation -> Training -> Tracking
"""

import os
import sys
import argparse


def run_pipeline(mode='all'):
    """
    Run the complete fish detection and tracking pipeline
    
    Args:
        mode: 'all', 'prepare', 'train', or 'track'
    """
    
    print("\n" + "="*70)
    print("🐟 FISH DETECTION & TRACKING PIPELINE")
    print("="*70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    if mode in ['all', 'prepare']:
        print("\n" + "="*70)
        print("📊 STEP 1: DATA PREPARATION")
        print("="*70)
        
        from prepare_data import parse_cvat_annotations
        
        xml_path = os.path.join(base_dir, 'Dataset', 'Video', 'annotations.xml')
        images_dir = os.path.join(base_dir, 'Dataset', 'Video', 'images')
        output_dir = os.path.join(base_dir, 'Dataset', 'yolo_dataset')
        
        num_images, num_annotations = parse_cvat_annotations(xml_path, images_dir, output_dir)
        
        print(f"\n✅ Data preparation complete!")
        print(f"   Images: {num_images}")
        print(f"   Annotations: {num_annotations}")
    
    if mode in ['all', 'train']:
        print("\n" + "="*70)
        print("🎯 STEP 2: MODEL TRAINING")
        print("="*70)
        
        from train_model import train_fish_detection_model
        
        results = train_fish_detection_model(epochs=100, img_size=640, batch_size=16)
        
        print(f"\n✅ Training complete!")
    
    if mode in ['all', 'track']:
        print("\n" + "="*70)
        print("🎬 STEP 3: FISH TRACKING")
        print("="*70)
        
        from track_fish import FishTracker
        
        tracker = FishTracker()
        
        frames_dir = os.path.join(base_dir, 'Dataset', 'Video', 'images')
        output_dir = tracker.detect_and_track_frames(frames_dir, conf_threshold=0.25)
        
        if output_dir:
            tracker.create_video_from_frames(output_dir, fps=10)
        
        print(f"\n✅ Tracking complete!")
    
    print("\n" + "="*70)
    print("🎉 PIPELINE COMPLETE!")
    print("="*70)
    print("\n📁 Output locations:")
    print("   • Dataset: Dataset/yolo_dataset/")
    print("   • Model: runs/train/fish_detection/weights/best.pt")
    print("   • Tracked frames: output/tracked_frames/")
    print("   • Video: output/fish_tracking.mp4")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Fish Detection & Tracking Pipeline')
    parser.add_argument('--mode', type=str, default='all', 
                       choices=['all', 'prepare', 'train', 'track'],
                       help='Pipeline mode to run')
    
    args = parser.parse_args()
    
    run_pipeline(mode=args.mode)


if __name__ == "__main__":
    main()
