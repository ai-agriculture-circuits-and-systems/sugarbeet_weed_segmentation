#!/usr/bin/env python3
"""Convert Sugarbeet Weed Segmentation annotations to COCO JSON.

This script converts per-image CSV annotations into COCO-style JSON files.

Usage examples:
    python scripts/convert_to_coco.py --root . --out annotations --categories sugarbeets \
        --splits train val test
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image


def _read_split_list(split_file: Path) -> List[str]:
    """Read image base names (without extension) from a split file."""
    if not split_file.exists():
        return []
    lines = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line]


def _image_size(image_path: Path) -> Tuple[int, int]:
    """Return (width, height) for an image path using PIL."""
    with Image.open(image_path) as img:
        return img.width, img.height


def _parse_csv_boxes(csv_path: Path) -> List[Dict[str, float]]:
    """Parse a single per-image CSV file and return COCO-style bboxes.
    
    Supports both rectangle format (x, y, width, height) and circle format (x, y, r).
    """
    boxes: List[Dict[str, float]] = []
    
    if not csv_path.exists():
        return boxes
    
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return boxes
        
        # Case-insensitive header lookup
        header = {k.lower(): k for k in reader.fieldnames}
        
        def get(row: Dict[str, str], *keys: str) -> Optional[float]:
            for key in keys:
                if key in row and row[key] not in (None, ""):
                    try:
                        return float(row[key])
                    except ValueError:
                        continue
            return None
        
        for raw_row in reader:
            row = {k.lower(): v for k, v in raw_row.items()}
            x = get(row, "x", "xc", "x_center")
            y = get(row, "y", "yc", "y_center")
            r = get(row, "r", "radius")
            w = get(row, "w", "width", "dx")
            h = get(row, "h", "height", "dy")
            label = get(row, "label", "class", "category_id")
            
            if x is None or y is None:
                continue
            
            if r is not None:
                # Circle format: convert to bbox
                boxes.append({
                    "x": x - r,
                    "y": y - r,
                    "width": 2 * r,
                    "height": 2 * r,
                    "label": int(label) if label is not None else 1
                })
            elif w is not None and h is not None:
                # Rectangle format
                boxes.append({
                    "x": x,
                    "y": y,
                    "width": w,
                    "height": h,
                    "label": int(label) if label is not None else 1
                })
    
    return boxes


def _collect_annotations_for_split(
    category_root: Path,
    split: str,
    category_name: str,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Collect COCO dictionaries for images, annotations, and categories."""
    images_dir = category_root / "images"
    annotations_dir = category_root / "csv"
    sets_dir = category_root / "sets"
    
    split_file = sets_dir / f"{split}.txt"
    image_stems = set(_read_split_list(split_file))
    
    if not image_stems:
        # Fall back to all images if split file doesn't exist
        image_stems = {p.stem for p in images_dir.glob("*.png")}
        image_stems.update({p.stem for p in images_dir.glob("*.jpg")})
        image_stems.update({p.stem for p in images_dir.glob("*.jpeg")})
        image_stems.update({p.stem for p in images_dir.glob("*.bmp")})
    
    images: List[Dict] = []
    anns: List[Dict] = []
    
    # Categories: background (0), sugarbeet (1), weed (2)
    categories: List[Dict] = [
        {"id": 1, "name": "sugarbeet", "supercategory": "crop"},
        {"id": 2, "name": "weed", "supercategory": "weed"}
    ]
    
    image_id_counter = 1
    ann_id_counter = 1
    
    for stem in sorted(image_stems):
        # Try different image extensions
        img_path = None
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            candidate = images_dir / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        
        if img_path is None:
            continue
        
        width, height = _image_size(img_path)
        images.append({
            "id": image_id_counter,
            "file_name": str(img_path.relative_to(category_root.parent)),
            "width": width,
            "height": height,
        })
        
        csv_path = annotations_dir / f"{stem}.csv"
        for box in _parse_csv_boxes(csv_path):
            category_id = int(box.get("label", 1))
            # Ensure category_id is valid (1 or 2)
            if category_id not in [1, 2]:
                category_id = 1
            
            anns.append({
                "id": ann_id_counter,
                "image_id": image_id_counter,
                "category_id": category_id,
                "bbox": [box["x"], box["y"], box["width"], box["height"]],
                "area": box["width"] * box["height"],
                "iscrowd": 0,
            })
            ann_id_counter += 1
        
        image_id_counter += 1
    
    return images, anns, categories


def _build_coco_dict(
    images: List[Dict],
    anns: List[Dict],
    categories: List[Dict],
    description: str,
) -> Dict:
    """Build a complete COCO dict from components."""
    return {
        "info": {
            "year": 2018,
            "version": "1.0.0",
            "description": description,
            "url": "https://github.com/inkyusa/weedNet",
        },
        "images": images,
        "annotations": anns,
        "categories": categories,
        "licenses": [],
    }


def convert(
    root: Path,
    out_dir: Path,
    categories: Sequence[str],
    splits: Sequence[str],
    combined: bool,
) -> None:
    """Convert selected categories and splits to COCO JSON files."""
    root = root.resolve()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for split in splits:
        if combined and len(categories) > 1:
            # Create combined file for all categories
            per_category_data = []
            for cat_name in categories:
                cat_root = root / cat_name
                if not cat_root.exists():
                    print(f"Warning: Category directory {cat_root} not found, skipping", file=sys.stderr)
                    continue
                data = _collect_annotations_for_split(cat_root, split, cat_name)
                per_category_data.append((data, cat_name))
            
            if not per_category_data:
                continue
            
            # Merge categories
            all_images: List[Dict] = []
            all_anns: List[Dict] = []
            all_categories: List[Dict] = []
            
            category_id_map = {}
            next_cat_id = 1
            next_img_id = 1
            next_ann_id = 1
            img_id_map = {}
            
            for (images, anns, cats), cat_name in per_category_data:
                # Map category IDs
                for cat in cats:
                    old_cat_id = cat["id"]
                    if old_cat_id not in category_id_map:
                        new_cat = dict(cat)
                        new_cat["id"] = next_cat_id
                        all_categories.append(new_cat)
                        category_id_map[old_cat_id] = next_cat_id
                        next_cat_id += 1
                
                # Map image IDs
                for img in images:
                    old_img_id = img["id"]
                    new_img = dict(img)
                    new_img["id"] = next_img_id
                    all_images.append(new_img)
                    img_id_map[(cat_name, old_img_id)] = next_img_id
                    next_img_id += 1
                
                # Map annotation IDs
                for ann in anns:
                    old_img_id = ann["image_id"]
                    old_cat_id = ann["category_id"]
                    new_ann = dict(ann)
                    new_ann["id"] = next_ann_id
                    new_ann["image_id"] = img_id_map[(cat_name, old_img_id)]
                    new_ann["category_id"] = category_id_map[old_cat_id]
                    all_anns.append(new_ann)
                    next_ann_id += 1
            
            coco_dict = _build_coco_dict(
                all_images,
                all_anns,
                all_categories,
                f"Sugarbeet Weed Segmentation {split} split (combined)",
            )
            
            out_file = out_dir / f"combined_instances_{split}.json"
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(coco_dict, f, indent=2)
            print(f"Created {out_file} with {len(all_images)} images, {len(all_anns)} annotations")
        
        else:
            # Create per-category files
            for cat_name in categories:
                cat_root = root / cat_name
                if not cat_root.exists():
                    print(f"Warning: Category directory {cat_root} not found, skipping", file=sys.stderr)
                    continue
                
                images, anns, categories_list = _collect_annotations_for_split(cat_root, split, cat_name)
                
                if not images:
                    print(f"Warning: No images found for {cat_name}/{split}, skipping", file=sys.stderr)
                    continue
                
                coco_dict = _build_coco_dict(
                    images,
                    anns,
                    categories_list,
                    f"Sugarbeet Weed Segmentation {cat_name} {split} split",
                )
                
                out_file = out_dir / f"{cat_name}_instances_{split}.json"
                with out_file.open("w", encoding="utf-8") as f:
                    json.dump(coco_dict, f, indent=2)
                print(f"Created {out_file} with {len(images)} images, {len(anns)} annotations")


def main():
    parser = argparse.ArgumentParser(
        description="Convert Sugarbeet Weed Segmentation CSV annotations to COCO JSON format"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Root directory of the dataset (default: current directory)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for COCO JSON files",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["sugarbeets"],
        help="Category names to process (default: sugarbeets)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Splits to process (default: train val test)",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Create combined COCO file for all categories",
    )
    
    args = parser.parse_args()
    
    convert(
        root=args.root,
        out_dir=args.out,
        categories=args.categories,
        splits=args.splits,
        combined=args.combined,
    )


if __name__ == "__main__":
    main()

