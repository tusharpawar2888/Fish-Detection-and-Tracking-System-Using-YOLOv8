"""
Fish Detection Model Training Script
Uses YOLOv8 for training on fish detection dataset
"""

import os
from ultralytics import YOLO


def train_fish_detection_model(epochs=100, img_size=640, batch_size=16):
    """
    Train YOLOv8 model for fish detection
    
    Args:
        epochs: Number of training epochs
        img_size: Image size for training
        batch_size: Batch size
    """
    
    print("="*60)
    print("🐟 Fish Detection Model Training")
    print("="*60)
    
    # Check if dataset exists
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Dataset', 'yolo_dataset')
    if not os.path.exists(dataset_path):
        print("❌ Dataset not found! Please run prepare_data.py first.")
        return
    
    print(f"\n✅ Dataset found at: {dataset_path}")
    
    # Load YOLOv8n model (nano version - fastest)
    print("\n📦 Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    
    # Training configuration
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fish_detection.yaml')
    
    print(f"\n🚀 Starting training...")
    print(f"   Epochs: {epochs}")
    print(f"   Image size: {img_size}")
    print(f"   Batch size: {batch_size}")
    print(f"   Config: {config_path}\n")
    
    # Train the model
    results = model.train(
        data=config_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        name='fish_detection',
        project='runs/train',
        save=True,
        save_period=10,
        patience=20,
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0
    )
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"\n📊 Results saved to: runs/train/fish_detection/")
    print(f"🎯 Best model: runs/train/fish_detection/weights/best.pt")
    print(f"📈 Last model: runs/train/fish_detection/weights/last.pt")
    
    return results


if __name__ == "__main__":
    # Training parameters
    EPOCHS = 100
    IMG_SIZE = 640
    BATCH_SIZE = 16
    
    # You can modify these parameters
    # For faster training: EPOCHS=50, IMG_SIZE=416
    # For better accuracy: EPOCHS=150, IMG_SIZE=800
    
    print("\n🔧 Training Configuration:")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Image Size: {IMG_SIZE}")
    print(f"   Batch Size: {BATCH_SIZE}\n")
    
    # Start training
    train_fish_detection_model(epochs=EPOCHS, img_size=IMG_SIZE, batch_size=BATCH_SIZE)
