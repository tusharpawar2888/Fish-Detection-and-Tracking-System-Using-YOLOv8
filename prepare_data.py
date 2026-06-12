"""
Data Preparation Script for Fish Detection
Converts CVAT XML annotations to YOLO format
"""

import os
import xml.etree.ElementTree as ET
import shutil
from pathlib import Path


def parse_cvat_annotations(xml_path, images_dir, output_dir):
    """
    Parse CVAT XML annotations and convert to YOLO format
    
    Args:
        xml_path: Path to annotations.xml
        images_dir: Path to images directory
        output_dir: Output directory for YOLO dataset
    """
    
    # Create output directories
    train_img_dir = os.path.join(output_dir, 'images', 'train')
    train_lbl_dir = os.path.join(output_dir, 'labels', 'train')
    val_img_dir = os.path.join(output_dir, 'images', 'val')
    val_lbl_dir = os.path.join(output_dir, 'labels', 'val')
    
    for dir_path in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    
    # Class mapping (only 'fish' in this dataset)
    class_dict = {'fish': 0}
    
    # Statistics
    total_images = 0
    total_annotations = 0
    
    # Process each image
    for image in root.findall('image'):
        image_name = image.get('name')
        width = int(image.get('width'))
        height = int(image.get('height'))
        
        # Extract base filename
        base_name = os.path.basename(image_name)
        name_without_ext = os.path.splitext(base_name)[0]
        
        # Source image path
        src_img_path = os.path.join(images_dir, base_name)
        
        if not os.path.exists(src_img_path):
            print(f"Warning: Image not found: {src_img_path}")
            continue
        
        # Split: 80% train, 20% validation
        image_id = int(name_without_ext) if name_without_ext.isdigit() else 0
        is_train = (image_id % 10) > 2  # 80% train, 20% val
        
        if is_train:
            dst_img_dir = train_img_dir
            dst_lbl_dir = train_lbl_dir
        else:
            dst_img_dir = val_img_dir
            dst_lbl_dir = val_lbl_dir
        
        # Copy image
        dst_img_path = os.path.join(dst_img_dir, base_name)
        shutil.copy(src_img_path, dst_img_path)
        
        # Create annotation file
        label_file = os.path.join(dst_lbl_dir, f"{name_without_ext}.txt")
        
        annotations_count = 0
        with open(label_file, 'w') as f:
            for box in image.findall('box'):
                label = box.get('label')
                if label not in class_dict:
                    continue
                
                class_id = class_dict[label]
                
                # Get bounding box coordinates
                xtl = float(box.get('xtl'))
                ytl = float(box.get('ytl'))
                xbr = float(box.get('xbr'))
                ybr = float(box.get('ybr'))
                
                # Convert to YOLO format (normalized center x, center y, width, height)
                x_center = ((xtl + xbr) / 2.0) / width
                y_center = ((ytl + ybr) / 2.0) / height
                bbox_width = (xbr - xtl) / width
                bbox_height = (ybr - ytl) / height
                
                # Ensure values are within [0, 1]
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                bbox_width = max(0.0, min(1.0, bbox_width))
                bbox_height = max(0.0, min(1.0, bbox_height))
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {bbox_width:.6f} {bbox_height:.6f}\n")
                annotations_count += 1
        
        total_images += 1
        total_annotations += annotations_count
        
        if total_images % 10 == 0:
            print(f"Processed {total_images} images, {total_annotations} annotations")
    
    print(f"\nDataset preparation complete!")
    print(f"Total images: {total_images}")
    print(f"Total annotations: {total_annotations}")
    print(f"Output directory: {output_dir}")
    
    return total_images, total_annotations


if __name__ == "__main__":
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'Dataset', 'Video')
    xml_path = os.path.join(dataset_dir, 'annotations.xml')
    images_dir = os.path.join(dataset_dir, 'images')
    output_dir = os.path.join(base_dir, 'Dataset', 'yolo_dataset')
    
    print("Starting data preparation...")
    print(f"XML annotations: {xml_path}")
    print(f"Images directory: {images_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Run preparation
    num_images, num_annotations = parse_cvat_annotations(xml_path, images_dir, output_dir)
    
    print(f"\n✅ Successfully prepared {num_images} images with {num_annotations} annotations")
