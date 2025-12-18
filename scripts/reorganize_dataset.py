#!/usr/bin/env python3
"""
Reorganize sugarbeet weed segmentation dataset to standard structure.
This script reorganizes the original weedNet dataset structure to follow
the standardized dataset structure specification.
"""

import os
import shutil
import json
from pathlib import Path
from PIL import Image
import numpy as np
from collections import defaultdict
import random

def get_image_size(image_path):
    """Get image dimensions."""
    try:
        with Image.open(image_path) as img:
            return img.size  # Returns (width, height)
    except Exception as e:
        print(f"Error reading {image_path}: {e}")
        return None, None

def create_combined_segmentation(crop_mask_path, weed_mask_path, output_path):
    """
    Combine crop and weed masks into a single segmentation mask.
    Values: 0=background, 1=sugarbeet, 2=weed
    """
    try:
        crop_mask = np.array(Image.open(crop_mask_path))
        weed_mask = np.array(Image.open(weed_mask_path))
        
        # Handle different sizes - use the larger dimensions
        h = max(crop_mask.shape[0], weed_mask.shape[0])
        w = max(crop_mask.shape[1], weed_mask.shape[1])
        
        combined = np.zeros((h, w), dtype=np.uint8)
        
        # Copy crop mask (values 0 or 1 -> keep as 0 or 1)
        if crop_mask.shape == combined.shape:
            combined[crop_mask == 1] = 1
        else:
            # Resize if needed
            crop_resized = Image.fromarray(crop_mask).resize((w, h), Image.NEAREST)
            crop_arr = np.array(crop_resized)
            combined[crop_arr == 1] = 1
        
        # Copy weed mask (values 0 or 2 -> set to 2)
        if weed_mask.shape == combined.shape:
            combined[weed_mask == 2] = 2
        else:
            # Resize if needed
            weed_resized = Image.fromarray(weed_mask).resize((w, h), Image.NEAREST)
            weed_arr = np.array(weed_resized)
            combined[weed_arr == 2] = 2
        
        # Save combined mask
        Image.fromarray(combined).save(output_path)
        return True
    except Exception as e:
        print(f"Error combining masks {crop_mask_path} and {weed_mask_path}: {e}")
        return False

def create_csv_annotation(image_path, segmentation_path, csv_path):
    """
    Create CSV annotation file from segmentation mask.
    Generates bounding boxes for each instance.
    """
    try:
        seg_mask = np.array(Image.open(segmentation_path))
        width, height = seg_mask.shape[1], seg_mask.shape[0]
        
        annotations = []
        
        # Find bounding boxes for each class (1=sugarbeet, 2=weed)
        for class_id in [1, 2]:
            mask = (seg_mask == class_id)
            if not np.any(mask):
                continue
            
            # Find connected components
            from scipy import ndimage
            labeled, num_features = ndimage.label(mask)
            
            for i in range(1, num_features + 1):
                component = (labeled == i)
                rows = np.any(component, axis=1)
                cols = np.any(component, axis=0)
                
                if not np.any(rows) or not np.any(cols):
                    continue
                
                y_min, y_max = np.where(rows)[0][[0, -1]]
                x_min, x_max = np.where(cols)[0][[0, -1]]
                
                x = float(x_min)
                y = float(y_min)
                w = float(x_max - x_min + 1)
                h = float(y_max - y_min + 1)
                
                annotations.append({
                    'x': x,
                    'y': y,
                    'width': w,
                    'height': h,
                    'label': class_id
                })
        
        # Write CSV file
        with open(csv_path, 'w') as f:
            f.write("#item,x,y,width,height,label\n")
            for idx, ann in enumerate(annotations):
                f.write(f"{idx},{ann['x']},{ann['y']},{ann['width']},{ann['height']},{ann['label']}\n")
        
        return True
    except Exception as e:
        print(f"Error creating CSV annotation {csv_path}: {e}")
        # Create empty CSV if segmentation doesn't exist or has no annotations
        with open(csv_path, 'w') as f:
            f.write("#item,x,y,width,height,label\n")
        return False

def create_json_annotation(image_path, segmentation_path, json_path, image_id, labelmap):
    """
    Create JSON annotation file for a single image.
    """
    try:
        img = Image.open(image_path)
        width, height = img.size
        
        seg_mask = np.array(Image.open(segmentation_path))
        
        # Extract annotations
        annotations = []
        ann_id = 0
        
        # Find bounding boxes for each class
        for class_id in [1, 2]:
            mask = (seg_mask == class_id)
            if not np.any(mask):
                continue
            
            # Find connected components
            try:
                from scipy import ndimage
                labeled, num_features = ndimage.label(mask)
                
                for i in range(1, num_features + 1):
                    component = (labeled == i)
                    rows = np.any(component, axis=1)
                    cols = np.any(component, axis=0)
                    
                    if not np.any(rows) or not np.any(cols):
                        continue
                    
                    y_min, y_max = np.where(rows)[0][[0, -1]]
                    x_min, x_max = np.where(cols)[0][[0, -1]]
                    
                    x = float(x_min)
                    y = float(y_min)
                    w = float(x_max - x_min + 1)
                    h = float(y_max - y_min + 1)
                    area = w * h
                    
                    annotations.append({
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": class_id,
                        "bbox": [x, y, w, h],
                        "area": area,
                        "iscrowd": 0
                    })
                    ann_id += 1
            except ImportError:
                # Fallback: use simple bounding box for entire mask
                rows = np.any(mask, axis=1)
                cols = np.any(mask, axis=0)
                if np.any(rows) and np.any(cols):
                    y_min, y_max = np.where(rows)[0][[0, -1]]
                    x_min, x_max = np.where(cols)[0][[0, -1]]
                    x = float(x_min)
                    y = float(y_min)
                    w = float(x_max - x_min + 1)
                    h = float(y_max - y_min + 1)
                    area = w * h
                    annotations.append({
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": class_id,
                        "bbox": [x, y, w, h],
                        "area": area,
                        "iscrowd": 0
                    })
                    ann_id += 1
        
        # Get file format
        format_name = img.format or "PNG"
        if format_name == "JPEG":
            format_name = "JPEG"
        
        # Create JSON structure
        json_data = {
            "info": {
                "description": "Sugarbeet Weed Segmentation Dataset",
                "version": "1.0",
                "year": 2018,
                "contributor": "weedNet",
                "source": "original",
                "license": {
                    "name": "Unknown",
                    "url": ""
                }
            },
            "images": [
                {
                    "id": image_id,
                    "width": width,
                    "height": height,
                    "file_name": os.path.basename(image_path),
                    "size": os.path.getsize(image_path),
                    "format": format_name,
                    "url": "",
                    "hash": "",
                    "status": "success"
                }
            ],
            "annotations": annotations,
            "categories": [
                {"id": 0, "name": "background", "supercategory": "background"},
                {"id": 1, "name": "sugarbeet", "supercategory": "sugarbeet"},
                {"id": 2, "name": "weed", "supercategory": "weed"}
            ]
        }
        
        # Write JSON file
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        return True
    except Exception as e:
        print(f"Error creating JSON annotation {json_path}: {e}")
        return False

def reorganize_modality(source_dir, target_images_dir, target_seg_dir, target_csv_dir, 
                       target_json_dir, split_name, image_id_start=0):
    """
    Reorganize images and annotations from one modality.
    
    Args:
        source_dir: Source directory (e.g., SequoiaRed_30)
        target_images_dir: Target images directory
        target_seg_dir: Target segmentations directory
        target_csv_dir: Target CSV directory
        target_json_dir: Target JSON directory
        split_name: Split name ('train' or 'test')
        image_id_start: Starting image ID
    """
    train_dir = os.path.join(source_dir, split_name)
    trainannot_dir = os.path.join(source_dir, f"{split_name}annot")
    
    if not os.path.exists(train_dir) or not os.path.exists(trainannot_dir):
        print(f"Skipping {split_name} - directories not found")
        return image_id_start, []
    
    # Group images by base name
    image_groups = defaultdict(list)
    
    for img_file in os.listdir(train_dir):
        if not img_file.endswith(('.png', '.jpg', '.jpeg', '.TIF', '.tif')):
            continue
        
        # Extract base name (e.g., "0000" from "0000_red_crop.png")
        base_name = img_file.split('_')[0]
        image_groups[base_name].append(img_file)
    
    image_list = []
    current_id = image_id_start
    
    for base_name, img_files in sorted(image_groups.items()):
        # Find corresponding annotation files
        # For train: "0000_crop.png" and "0000_weed.png"
        # For test: "0000.png" (combined annotation)
        crop_ann = os.path.join(trainannot_dir, f"{base_name}_crop.png")
        weed_ann = os.path.join(trainannot_dir, f"{base_name}_weed.png")
        combined_ann = os.path.join(trainannot_dir, f"{base_name}.png")
        
        # Process each image file
        for img_file in sorted(img_files):
            src_img_path = os.path.join(train_dir, img_file)
            
            # Determine annotation file based on image type and split
            # Train: Image "0000_red_crop.png" -> Annotation "0000_crop.png"
            # Train: Image "0000_red_weed.png" -> Annotation "0000_weed.png"
            # Test: Image "0000_red_crop.png" -> Annotation "0000.png" (combined)
            if '_crop' in img_file:
                if split_name == 'test' and os.path.exists(combined_ann):
                    ann_file = combined_ann
                else:
                    ann_file = crop_ann
            elif '_weed' in img_file:
                if split_name == 'test' and os.path.exists(combined_ann):
                    ann_file = combined_ann
                else:
                    ann_file = weed_ann
            else:
                # Try to find matching annotation
                if split_name == 'test' and os.path.exists(combined_ann):
                    ann_file = combined_ann
                else:
                    ann_file = crop_ann if os.path.exists(crop_ann) else weed_ann
            
            if not os.path.exists(ann_file):
                # Skip images without annotations
                continue
            
            # Create new filename (remove modality suffix, keep base name and type)
            # e.g., "0000_red_crop.png" -> "0000_crop.png"
            new_name_parts = img_file.split('_')
            if len(new_name_parts) >= 3:
                # Remove modality indicator (e.g., "red", "nir")
                new_name = f"{new_name_parts[0]}_{'_'.join(new_name_parts[2:])}"
            else:
                new_name = img_file
            
            # Copy image
            dst_img_path = os.path.join(target_images_dir, new_name)
            shutil.copy2(src_img_path, dst_img_path)
            
            # Create combined segmentation mask
            # For crop images, use crop annotation; for weed images, use weed annotation
            # But we need to create a combined mask that has both classes
            seg_name = new_name.replace('.png', '.png').replace('.jpg', '.png').replace('.jpeg', '.png')
            seg_path = os.path.join(target_seg_dir, seg_name)
            
            # Handle different annotation formats
            if split_name == 'test' and ann_file == combined_ann:
                # Test annotations are already combined (0=bg, 1=crop, 2=weed)
                # But we need to check if it's a combined mask or separate
                test_mask = np.array(Image.open(ann_file))
                unique_vals = np.unique(test_mask)
                if 2 in unique_vals:
                    # Already combined format
                    Image.fromarray(test_mask).save(seg_path)
                else:
                    # Only has crop (1) or weed (2), need to determine from image type
                    if '_crop' in img_file:
                        # Keep as-is (should be 0 or 1)
                        Image.fromarray(test_mask).save(seg_path)
                    elif '_weed' in img_file:
                        # Convert 1->2 if needed, or keep as-is if already 2
                        if 1 in unique_vals:
                            test_mask[test_mask == 1] = 2
                        Image.fromarray(test_mask).save(seg_path)
                    else:
                        Image.fromarray(test_mask).save(seg_path)
            elif '_crop' in img_file and os.path.exists(crop_ann):
                # For crop images, create mask with sugarbeet=1
                crop_mask = np.array(Image.open(crop_ann))
                # Convert 1->1 (sugarbeet), keep 0->0 (background)
                Image.fromarray(crop_mask).save(seg_path)
            elif '_weed' in img_file and os.path.exists(weed_ann):
                # For weed images, create mask with weed=2
                weed_mask = np.array(Image.open(weed_ann))
                # Convert 2->2 (weed), keep 0->0 (background)
                Image.fromarray(weed_mask).save(seg_path)
            else:
                # Fallback: copy annotation as-is
                shutil.copy2(ann_file, seg_path)
            
            # Create CSV annotation
            csv_name = new_name.rsplit('.', 1)[0] + '.csv'
            csv_path = os.path.join(target_csv_dir, csv_name)
            create_csv_annotation(dst_img_path, seg_path, csv_path)
            
            # Create JSON annotation
            json_name = new_name.rsplit('.', 1)[0] + '.json'
            json_path = os.path.join(target_json_dir, json_name)
            create_json_annotation(dst_img_path, seg_path, json_path, current_id, None)
            
            image_list.append(new_name.rsplit('.', 1)[0])
            current_id += 1
    
    return current_id, image_list

def main():
    root_dir = Path(__file__).parent.parent
    source_data_dir = root_dir / "weedNet" / "data"
    target_category_dir = root_dir / "sugarbeets"
    
    # Create target directories
    target_images_dir = target_category_dir / "images"
    target_seg_dir = target_category_dir / "segmentations"
    target_csv_dir = target_category_dir / "csv"
    target_json_dir = target_category_dir / "json"
    target_sets_dir = target_category_dir / "sets"
    
    for dir_path in [target_images_dir, target_seg_dir, target_csv_dir, target_json_dir, target_sets_dir]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    print("Reorganizing dataset...")
    
    # Process SequoiaRed_30 modality (main modality)
    sequoia_red_dir = source_data_dir / "Sequoia" / "SequoiaRed_30"
    
    if sequoia_red_dir.exists():
        print(f"Processing {sequoia_red_dir}...")
        
        # Process train split
        train_id, train_list = reorganize_modality(
            sequoia_red_dir,
            target_images_dir,
            target_seg_dir,
            target_csv_dir,
            target_json_dir,
            "train",
            image_id_start=0
        )
        
        # Process test split
        test_id, test_list = reorganize_modality(
            sequoia_red_dir,
            target_images_dir,
            target_seg_dir,
            target_csv_dir,
            target_json_dir,
            "test",
            image_id_start=train_id
        )
        
        # Create train/val/test splits (80/10/10)
        random.seed(42)
        random.shuffle(train_list)
        
        val_size = max(1, len(train_list) // 10)
        val_list = train_list[:val_size]
        train_final_list = train_list[val_size:]
        
        # Write split files
        with open(target_sets_dir / "train.txt", 'w') as f:
            for img_name in sorted(train_final_list):
                f.write(f"{img_name}\n")
        
        with open(target_sets_dir / "val.txt", 'w') as f:
            for img_name in sorted(val_list):
                f.write(f"{img_name}\n")
        
        with open(target_sets_dir / "test.txt", 'w') as f:
            for img_name in sorted(test_list):
                f.write(f"{img_name}\n")
        
        all_list = train_final_list + val_list + test_list
        with open(target_sets_dir / "all.txt", 'w') as f:
            for img_name in sorted(all_list):
                f.write(f"{img_name}\n")
        
        with open(target_sets_dir / "train_val.txt", 'w') as f:
            for img_name in sorted(train_final_list + val_list):
                f.write(f"{img_name}\n")
        
        print(f"Reorganization complete!")
        print(f"  Train: {len(train_final_list)} images")
        print(f"  Val: {len(val_list)} images")
        print(f"  Test: {len(test_list)} images")
        print(f"  Total: {len(all_list)} images")
    else:
        print(f"Source directory {sequoia_red_dir} not found!")

if __name__ == "__main__":
    main()

