# 🐟 Fish Detection and Tracking System

A complete deep learning pipeline for detecting and tracking fish in video frames using YOLOv8.

## 📋 Features

- ✅ Automatic data preparation from CVAT annotations
- ✅ YOLOv8 model training for fish detection
- ✅ Fish tracking across video frames
- ✅ Visualization with bounding boxes
- ✅ Video output generation

## 🚀 Quick Start

### 1. Activate Environment

```bash
.\venv\Scripts\Activate
```

### 2. Run Complete Pipeline

```bash
python main.py
```

Or run individual steps:

```bash
# Step 1: Prepare data
python main.py --mode prepare

# Step 2: Train model
python main.py --mode train

# Step 3: Track fish
python main.py --mode track
```

## 📁 Project Structure

```
Fish tracking Deep Learing/
├── Dataset/
│   └── Video/
│       ├── images/           # Original frames
│       ├── boxes/            # Annotated frames
│       ├── annotations.xml   # CVAT annotations
│       └── fish.csv          # Image metadata
│   └── yolo_dataset/         # Converted YOLO format
├── prepare_data.py           # Data preparation script
├── train_model.py            # Training script
├── track_fish.py             # Tracking script
├── main.py                   # Main pipeline
├── fish_detection.yaml       # YOLO config
├── requirements.txt          # Dependencies
└── output/                   # Results
    ├── tracked_frames/       # Annotated frames
    └── fish_tracking.mp4     # Output video
```

## 🔧 Customization

### Training Parameters

Edit `train_model.py`:

```python
EPOCHS = 100        # Number of training epochs
IMG_SIZE = 640      # Image size (416, 640, 800)
BATCH_SIZE = 16     # Batch size
```

### Detection Confidence

Edit `track_fish.py`:

```python
conf_threshold=0.25  # Lower = more detections, Higher = fewer false positives
```

## 📊 Model Performance

The trained model will be saved at:
- **Best model**: `runs/train/fish_detection/weights/best.pt`
- **Last model**: `runs/train/fish_detection/weights/last.pt`

Training metrics and charts are saved in `runs/train/fish_detection/`

## 🎯 Usage Examples

### Train for More Accuracy

```python
# In train_model.py
EPOCHS = 150
IMG_SIZE = 800
```

### Faster Training

```python
# In train_model.py
EPOCHS = 50
IMG_SIZE = 416
```

## 📝 Notes

- The dataset contains 99 frames with fish annotations
- 80% used for training, 20% for validation
- Model uses YOLOv8n (nano) for fast inference
- Supports tracking across sequential frames

## 🐛 Troubleshooting

**Issue**: Dataset not found
```bash
python main.py --mode prepare
```

**Issue**: Model not found
```bash
python main.py --mode train
```

**Issue**: Out of memory
- Reduce `BATCH_SIZE` in `train_model.py`
- Reduce `IMG_SIZE` in `train_model.py`

## 📄 License

This project is for educational purposes.

## 🤝 Support

For issues or questions, check the script comments or review the output logs.
