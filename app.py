"""
Fish Detection and Tracking - Web Application
Flask-based web interface for the complete pipeline
"""

import os
import sys
import json
import threading
import time
import cv2
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prepare_data import parse_cvat_annotations
from train_model import train_fish_detection_model
from track_fish import FishTracker

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fish-detection-secret-key-2024'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}

# Global status tracking
pipeline_status = {
    'data_prepared': False,
    'model_trained': False,
    'tracking_done': False,
    'training_progress': 0,
    'tracking_progress': 0,
    'last_update': None,
    'error': None
}

# Check initial status
def check_initial_status():
    """Check what has already been completed"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Check if dataset exists
    dataset_path = os.path.join(base_dir, 'Dataset', 'yolo_dataset')
    pipeline_status['data_prepared'] = os.path.exists(dataset_path)
    
    # Check if model exists
    model_path = os.path.join(base_dir, 'runs', 'train', 'fish_detection', 'weights', 'best.pt')
    pipeline_status['model_trained'] = os.path.exists(model_path)
    
    # Check if tracking results exist
    output_path = os.path.join(base_dir, 'output', 'fish_tracking.mp4')
    pipeline_status['tracking_done'] = os.path.exists(output_path)
    
    pipeline_status['last_update'] = datetime.now().isoformat()

check_initial_status()


@app.route('/')
def index():
    """Dashboard - Main page"""
    return render_template('index.html', status=pipeline_status)


@app.route('/prepare')
def prepare_page():
    """Data preparation page"""
    return render_template('prepare.html', status=pipeline_status)


@app.route('/train')
def train_page():
    """Model training page"""
    return render_template('train.html', status=pipeline_status)


@app.route('/track')
def track_page():
    """Fish tracking page"""
    return render_template('track.html', status=pipeline_status)


@app.route('/results')
def results_page():
    """Results visualization page"""
    return render_template('results.html', status=pipeline_status)


@app.route('/test')
def test_page():
    """Test image detection page"""
    return render_template('test_image.html', status=pipeline_status)


@app.route('/video-player')
def video_player_page():
    """Video player with detection page"""
    return render_template('video_player.html', status=pipeline_status)


@app.route('/api/status')
def api_status():
    """API endpoint to get pipeline status"""
    return jsonify(pipeline_status)


@app.route('/api/prepare', methods=['POST'])
def api_prepare():
    """API endpoint to run data preparation"""
    try:
        pipeline_status['error'] = None
        
        base_dir = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(base_dir, 'Dataset', 'Video', 'annotations.xml')
        images_dir = os.path.join(base_dir, 'Dataset', 'Video', 'images')
        output_dir = os.path.join(base_dir, 'Dataset', 'yolo_dataset')
        
        # Check if files exist
        if not os.path.exists(xml_path):
            return jsonify({'success': False, 'error': 'annotations.xml not found'}), 400
        
        if not os.path.exists(images_dir):
            return jsonify({'success': False, 'error': 'Images directory not found'}), 400
        
        # Run preparation
        num_images, num_annotations = parse_cvat_annotations(xml_path, images_dir, output_dir)
        
        pipeline_status['data_prepared'] = True
        pipeline_status['last_update'] = datetime.now().isoformat()
        
        return jsonify({
            'success': True,
            'images': num_images,
            'annotations': num_annotations,
            'message': f'Successfully prepared {num_images} images with {num_annotations} annotations'
        })
        
    except Exception as e:
        pipeline_status['error'] = str(e)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def api_train():
    """API endpoint to start model training"""
    try:
        # Get parameters from request
        data = request.json
        epochs = int(data.get('epochs', 100))
        img_size = int(data.get('img_size', 640))
        batch_size = int(data.get('batch_size', 16))
        
        # Validate parameters
        if epochs < 10 or epochs > 500:
            return jsonify({'success': False, 'error': 'Epochs must be between 10 and 500'}), 400
        
        if img_size not in [320, 416, 512, 640, 800]:
            return jsonify({'success': False, 'error': 'Invalid image size'}), 400
        
        if batch_size < 1 or batch_size > 64:
            return jsonify({'success': False, 'error': 'Batch size must be between 1 and 64'}), 400
        
        # Start training in background thread
        def training_thread():
            try:
                pipeline_status['training_progress'] = 0
                
                # Train model
                results = train_fish_detection_model(
                    epochs=epochs,
                    img_size=img_size,
                    batch_size=batch_size
                )
                
                pipeline_status['model_trained'] = True
                pipeline_status['training_progress'] = 100
                pipeline_status['last_update'] = datetime.now().isoformat()
                
            except Exception as e:
                pipeline_status['error'] = f'Training error: {str(e)}'
        
        thread = threading.Thread(target=training_thread)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'message': 'Training started in background',
            'epochs': epochs,
            'img_size': img_size,
            'batch_size': batch_size
        })
        
    except Exception as e:
        pipeline_status['error'] = str(e)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/tracking_progress')
def api_tracking_progress():
    """API endpoint to get tracking progress"""
    return jsonify({
        'progress': pipeline_status.get('tracking_progress', 0)
    })


@app.route('/api/train_progress')
def api_train_progress():
    """API endpoint to get training progress"""
    return jsonify({
        'progress': pipeline_status.get('training_progress', 0)
    })


@app.route('/api/track', methods=['POST'])
def api_track():
    """API endpoint to run fish tracking"""
    try:
        # Get parameters
        data = request.json
        conf_threshold = float(data.get('conf_threshold', 0.25))
        
        # Validate
        if conf_threshold < 0.1 or conf_threshold > 0.9:
            return jsonify({'success': False, 'error': 'Confidence threshold must be between 0.1 and 0.9'}), 400
        
        # Start tracking in background thread
        def tracking_thread():
            try:
                pipeline_status['tracking_progress'] = 0
                
                base_dir = os.path.dirname(os.path.abspath(__file__))
                
                # Check if model exists first
                model_path = os.path.join(base_dir, 'runs', 'train', 'fish_detection', 'weights', 'best.pt')
                if not os.path.exists(model_path):
                    pipeline_status['error'] = 'Model not found. Please train the model first using the Train Model page.'
                    return
                
                tracker = FishTracker()
                
                # Check if model loaded successfully
                if tracker.model is None:
                    pipeline_status['error'] = 'Failed to load model. Please train the model first.'
                    return
                
                frames_dir = os.path.join(base_dir, 'Dataset', 'Video', 'images')
                output_dir = tracker.detect_and_track_frames(frames_dir, conf_threshold=conf_threshold)
                
                if output_dir:
                    tracker.create_video_from_frames(output_dir, fps=10)
                
                pipeline_status['tracking_done'] = True
                pipeline_status['tracking_progress'] = 100
                pipeline_status['last_update'] = datetime.now().isoformat()
                
            except Exception as e:
                pipeline_status['error'] = f'Tracking error: {str(e)}'
        
        thread = threading.Thread(target=tracking_thread)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True,
            'message': 'Tracking started in background',
            'conf_threshold': conf_threshold
        })
        
    except Exception as e:
        pipeline_status['error'] = str(e)
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/download/<path:filename>')
def api_download(filename):
    """API endpoint to download files"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404
        
        return send_file(file_path, as_attachment=True)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/video')
def api_video():
    """API endpoint to serve video file"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        video_path = os.path.join(base_dir, 'output', 'fish_tracking.mp4')
        
        if not os.path.exists(video_path):
            return jsonify({'error': 'Video not found'}), 404
        
        return send_file(video_path)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/frame/<filename>')
def api_frame(filename):
    """API endpoint to serve frame images"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        frame_path = os.path.join(base_dir, 'output', 'tracked_frames', filename)
        
        if not os.path.exists(frame_path):
            return jsonify({'error': 'Frame not found'}), 404
        
        return send_file(frame_path)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/list_frames')
def api_list_frames():
    """API endpoint to list available tracked frames"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        frames_dir = os.path.join(base_dir, 'output', 'tracked_frames')
        
        if not os.path.exists(frames_dir):
            return jsonify({'frames': []})
        
        frames = sorted([f for f in os.listdir(frames_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        return jsonify({'frames': frames})
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/api/detect', methods=['POST'])
def api_detect():
    """API endpoint to detect fish in uploaded image"""
    try:
        # Check if model exists
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'runs', 'train', 'fish_detection', 'weights', 'best.pt')
        
        if not os.path.exists(model_path):
            return jsonify({'success': False, 'error': 'Model not found. Please train the model first.'}), 400
        
        # Check if file is in request
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file provided'}), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'File type not allowed. Use PNG, JPG, JPEG, BMP, or TIFF'}), 400
        
        # Get confidence threshold
        conf_threshold = float(request.form.get('conf_threshold', 0.25))
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        # Load model
        model = YOLO(model_path)
        
        # Run detection
        results = model(upload_path, conf=conf_threshold, verbose=False)
        
        # Get detection results
        result = results[0]
        boxes = result.boxes
        
        detections = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                cls = int(box.cls[0].cpu().numpy())
                
                detections.append({
                    'class': 'fish',
                    'confidence': conf,
                    'bbox': {
                        'x1': float(x1),
                        'y1': float(y1),
                        'x2': float(x2),
                        'y2': float(y2)
                    }
                })
        
        # Draw detections on image
        img = cv2.imread(upload_path)
        if img is not None:
            # Draw boxes
            for det in detections:
                x1, y1, x2, y2 = int(det['bbox']['x1']), int(det['bbox']['y1']), int(det['bbox']['x2']), int(det['bbox']['y2'])
                conf = det['confidence']
                
                # Green color for fish
                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                
                # Label
                label = f'Fish {conf:.2f}'
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                cv2.rectangle(img, (x1, y1 - 30), (x1 + label_size[0], y1), color, -1)
                cv2.putText(img, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Save annotated image
            output_filename = f'annotated_{filename}'
            output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
            cv2.imwrite(output_path, img)
            
            # Convert to base64 for display
            _, buffer = cv2.imencode('.jpg', img)
            import base64
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return jsonify({
                'success': True,
                'detections': detections,
                'num_fish': len(detections),
                'image': f'data:image/jpeg;base64,{image_base64}',
                'message': f'Detected {len(detections)} fish in the image'
            })
        else:
            return jsonify({'success': False, 'error': 'Could not read image'}), 500
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/process-video', methods=['POST'])
def api_process_video():
    """API endpoint to process video frames with detection"""
    try:
        # Check if model exists
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(base_dir, 'runs', 'train', 'fish_detection', 'weights', 'best.pt')
        
        if not os.path.exists(model_path):
            return jsonify({'success': False, 'error': 'Model not found. Please train the model first.'}), 400
        
        # Get parameters
        data = request.json
        conf_threshold = float(data.get('conf_threshold', 0.25))
        fps = int(data.get('fps', 10))
        
        # Load model
        model = YOLO(model_path)
        
        # Get frames directory
        frames_dir = os.path.join(base_dir, 'Dataset', 'Video', 'images')
        
        if not os.path.exists(frames_dir):
            return jsonify({'success': False, 'error': 'Frames directory not found'}), 400
        
        # Get all frame files
        frame_files = sorted([f for f in os.listdir(frames_dir) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if not frame_files:
            return jsonify({'success': False, 'error': 'No frames found'}), 400
        
        # Process frames and create video
        output_dir = os.path.join(base_dir, 'output', 'tracked_frames')
        os.makedirs(output_dir, exist_ok=True)
        
        processed_frames = []
        total_detections = 0
        
        for idx, frame_file in enumerate(frame_files):
            frame_path = os.path.join(frames_dir, frame_file)
            frame = cv2.imread(frame_path)
            
            if frame is None:
                continue
            
            # Run detection
            results = model(frame, conf=conf_threshold, verbose=False)
            
            # Draw detections
            boxes = results[0].boxes
            frame_detections = 0
            
            if boxes is not None and len(boxes) > 0:
                frame_detections = len(boxes)
                total_detections += frame_detections
                
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    
                    # Draw box
                    color = (0, 255, 0)  # Green
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                    
                    # Draw label
                    label = f'Fish {conf:.2f}'
                    label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    cv2.rectangle(frame, (int(x1), int(y1) - 30), (int(x1) + label_size[0], int(y1)), color, -1)
                    cv2.putText(frame, label, (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            
            # Save processed frame
            output_path = os.path.join(output_dir, frame_file)
            cv2.imwrite(output_path, frame)
            
            # Convert to base64
            _, buffer = cv2.imencode('.jpg', frame)
            import base64
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            processed_frames.append({
                'filename': frame_file,
                'frame_number': idx + 1,
                'detections': frame_detections,
                'image': f'data:image/jpeg;base64,{frame_base64}'
            })
        
        # Create video from processed frames
        video_path = os.path.join(base_dir, 'output', 'fish_tracking.mp4')
        if len(processed_frames) > 0:
            first_frame = cv2.imread(os.path.join(output_dir, frame_files[0]))
            height, width, _ = first_frame.shape
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            
            for frame_file in frame_files:
                frame_path = os.path.join(output_dir, frame_file)
                frame = cv2.imread(frame_path)
                video_writer.write(frame)
            
            video_writer.release()
        
        avg_detections = total_detections / len(processed_frames) if len(processed_frames) > 0 else 0
        
        return jsonify({
            'success': True,
            'frames': processed_frames,
            'total_frames': len(processed_frames),
            'total_detections': total_detections,
            'avg_detections_per_frame': round(avg_detections, 2),
            'video_url': '/api/video',
            'message': f'Processed {len(processed_frames)} frames with fish detection'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🐟 Fish Detection & Tracking - Web Interface")
    print("="*70)
    print("\n🌐 Starting web server...")
    print("📍 Access the application at: http://localhost:5000")
    print("⚡ Press CTRL+C to stop the server\n")
    print("="*70 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
