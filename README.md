# Sugarbeet Weed Segmentation Dataset

[![License](https://img.shields.io/badge/license-Unknown-lightgrey.svg)](LICENSE)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)]()

A multispectral semantic segmentation dataset for sugar beet and weed classification using aerial imagery from micro aerial vehicles (MAVs).

**Project page**: `https://github.com/inkyusa/weedNet`

## TL;DR

- **Task**: Semantic segmentation
- **Modality**: Multispectral (Red, NIR, NDVI)
- **Platform**: Aerial (MAV/UAV)
- **Real/Synthetic**: Real
- **Images**: 155 images (sugarbeet and weed crops)
- **Resolution**: Variable (~1469×1008 pixels)
- **Annotations**: Segmentation masks (indexed PNG with class IDs: 0=background, 1=sugarbeet, 2=weed)
- **License**: CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0)
- **Citation**: See below

## Table of Contents

- [Download](#download)
- [Dataset Structure](#dataset-structure)
- [Sample Images](#sample-images)
- [Annotation Schema](#annotation-schema)
- [Stats and Splits](#stats-and-splits)
- [Quick Start](#quick-start)
- [Evaluation and Baselines](#evaluation-and-baselines)
- [Datasheet (Data Card)](#datasheet-data-card)
- [Known Issues and Caveats](#known-issues-and-caveats)
- [License](#license)
- [Citation](#citation)
- [Changelog](#changelog)
- [Contact](#contact)

## Download

**Original dataset**: `https://github.com/inkyusa/weedNet`

This repo hosts structure and conversion scripts only; place the downloaded folders under this directory.

**Local license file**: See `LICENSE` file (if available) or check original dataset terms.

## Dataset Structure

```
sugarbeet_weed_segmentation/
├── sugarbeets/                    # Sugarbeet category directory
│   ├── csv/                      # CSV annotation files (per-image bounding boxes)
│   ├── json/                     # JSON annotation files (per-image COCO format)
│   ├── images/                   # Image files
│   ├── segmentations/           # Segmentation mask files (indexed PNG)
│   ├── labelmap.json            # Label mapping file
│   └── sets/                     # Dataset split files
│       ├── train.txt            # Training set image list
│       ├── val.txt              # Validation set image list
│       ├── test.txt             # Test set image list
│       ├── all.txt              # All images list
│       └── train_val.txt        # Train+val combined list
│
├── annotations/                  # COCO format JSON files (generated)
│   ├── sugarbeets_instances_train.json
│   ├── sugarbeets_instances_val.json
│   └── sugarbeets_instances_test.json
│
├── scripts/                      # Utility scripts
│   ├── reorganize_dataset.py   # Dataset reorganization script
│   └── convert_to_coco.py      # CSV to COCO conversion script
│
├── weedNet/                      # Original dataset (preserved)
│   └── data/                     # Original data structure
│
├── LICENSE                       # License file
├── README.md                     # This file
└── requirements.txt             # Python dependencies
```

**Splits format**: The `sets/*.txt` files list image basenames (no extension). If missing, all images are used.

## Sample Images

<table>
  <tr>
    <th>Category</th>
    <th>Sample</th>
  </tr>
  <tr>
    <td><strong>Sugarbeet Crop</strong></td>
    <td>
      <img src="sugarbeets/images/0000_crop.png" alt="Sugarbeet crop image" width="260"/>
      <div align="center"><code>sugarbeets/images/0000_crop.png</code></div>
    </td>
  </tr>
  <tr>
    <td><strong>Weed</strong></td>
    <td>
      <img src="sugarbeets/images/0000_weed.png" alt="Weed image" width="260"/>
      <div align="center"><code>sugarbeets/images/0000_weed.png</code></div>
    </td>
  </tr>
  <tr>
    <td><strong>Segmentation Mask</strong></td>
    <td>
      <img src="sugarbeets/segmentations/0000_crop.png" alt="Segmentation mask" width="260"/>
      <div align="center"><code>sugarbeets/segmentations/0000_crop.png</code></div>
      <div align="center"><small>Class IDs: 0=background (black), 1=sugarbeet (white)</small></div>
    </td>
  </tr>
</table>

## Annotation Schema

### CSV Format

Each image has a corresponding CSV file in `sugarbeets/csv/` with bounding box annotations:

```csv
#item,x,y,width,height,label
0,107.37,48.42,22.0,22.0,1
1,233.16,217.37,24.0,24.0,2
```

- **Coordinates**: `x, y` = top-left corner (pixels)
- **Dimensions**: `width, height` = bounding box size (pixels)
- **Labels**: `1` = sugarbeet, `2` = weed

### Segmentation Masks

Segmentation masks are stored in `sugarbeets/segmentations/` as indexed PNG files:
- **Pixel value 0**: Background
- **Pixel value 1**: Sugarbeet
- **Pixel value 2**: Weed

### Label Map

The `sugarbeets/labelmap.json` file defines the class mapping:

```json
[
  {"object_id": 0, "label_id": 0, "keyboard_shortcut": "0", "object_name": "background"},
  {"object_id": 1, "label_id": 1, "keyboard_shortcut": "1", "object_name": "sugarbeet"},
  {"object_id": 2, "label_id": 2, "keyboard_shortcut": "2", "object_name": "weed"}
]
```

### COCO Format

COCO format JSON files are generated in `annotations/` directory:

```json
{
  "info": {
    "year": 2018,
    "version": "1.0.0",
    "description": "Sugarbeet Weed Segmentation sugarbeets train split"
  },
  "images": [
    {
      "id": 1,
      "file_name": "sugarbeets/images/0000_crop.png",
      "width": 1469,
      "height": 1008
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, width, height],
      "area": width * height,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "sugarbeet", "supercategory": "crop"},
    {"id": 2, "name": "weed", "supercategory": "weed"}
  ]
}
```

## Stats and Splits

### Image Counts

| Split | Images | Annotations |
|-------|--------|-------------|
| Train | 113    | 29,424      |
| Val   | 12     | 3,577       |
| Test  | 30     | 17,648      |
| **Total** | **155** | **50,649** |

Splits provided via `sugarbeets/sets/*.txt`. You may define your own splits by editing those files.

## Quick Start

### Load COCO Format Annotations

```python
from pycocotools.coco import COCO
import matplotlib.pyplot as plt
from PIL import Image

# Load annotations
coco = COCO('annotations/sugarbeets_instances_train.json')

# Get image IDs
img_ids = coco.getImgIds()
print(f"Number of images: {len(img_ids)}")

# Load first image
img_id = img_ids[0]
img_info = coco.loadImgs([img_id])[0]
img_path = img_info['file_name']

# Load annotations for this image
ann_ids = coco.getAnnIds(imgIds=[img_id])
anns = coco.loadAnns(ann_ids)

# Display image with annotations
img = Image.open(img_path)
plt.imshow(img)
coco.showAnns(anns)
plt.show()
```

### Convert to COCO Format

If you need to regenerate COCO annotations from CSV files:

```bash
python scripts/convert_to_coco.py --root . --out annotations \
    --categories sugarbeets --splits train val test
```

### Dependencies

**Required**:
- Python 3.6+
- Pillow (PIL) >= 9.5

**Optional** (for COCO API):
- pycocotools >= 2.0.7

Install with:
```bash
pip install -r requirements.txt
```

## Evaluation and Baselines

### Metrics

- **Semantic Segmentation**: Pixel accuracy, mean IoU (mIoU), per-class IoU
- **Object Detection**: mAP@[.50:.95] (if using bounding boxes)

### Reference Results

Original paper results (from [Sa et al., 2018](http://ieeexplore.ieee.org/document/8115245)):
- SegNet-based architecture for dense semantic weed classification
- Multispectral input (Red, NIR, NDVI channels)
- Evaluation on test set with pixel-level accuracy

## Datasheet (Data Card)

### Motivation

This dataset was created to support research on automated weed detection and selective weed treatment in agricultural fields using aerial imagery from micro aerial vehicles (MAVs).

### Composition

- **Image Types**: Multispectral aerial images (Red, NIR, NDVI channels)
- **Classes**: Background (0), Sugarbeet (1), Weed (2)
- **Image Sources**: Aerial imagery captured using MAV/UAV platforms
- **Annotation Format**: Segmentation masks (indexed PNG) and bounding boxes (CSV)

### Collection Process

- Images captured using multispectral cameras mounted on micro aerial vehicles
- Annotations created manually with pixel-level segmentation masks
- Training and test sets provided by original authors

### Preprocessing

- Images organized by modality (Red, NIR, NDVI)
- Segmentation masks converted to indexed PNG format (class IDs: 0, 1, 2)
- Bounding boxes extracted from segmentation masks for detection tasks

### Distribution

- Original dataset: `https://github.com/inkyusa/weedNet`
- This repository: Standardized structure and conversion utilities

### Maintenance

- Original dataset maintained by weedNet authors
- This standardized structure maintained separately

## Known Issues and Caveats

1. **Coordinate System**: All coordinates use top-left origin (0,0) with pixel units
2. **File Naming**: Original dataset uses modality-specific naming (e.g., `0000_red_crop.png`). Standardized structure removes modality prefix.
3. **Segmentation Format**: Segmentation masks use indexed PNG format with class IDs (0, 1, 2) rather than RGB values
4. **Test Annotations**: Test set annotations are combined (single file per image) while training annotations are split by crop/weed type
5. **Image Sizes**: Images have variable dimensions (~1469×1008 pixels)
6. **License**: Original dataset license is unclear; check original repository for terms

## License

**License**: CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial 4.0 International)

This dataset is licensed under the Creative Commons Attribution-NonCommercial 4.0 International Public License. See the `LICENSE` file for the full license text.

**Key points**:
- You may use, share, and adapt this dataset for **non-commercial purposes only**
- You must provide **attribution** to the original authors
- You must indicate if you modified the material
- You must include a link to the license

For commercial use, please contact the original dataset authors or check the original repository (`https://github.com/inkyusa/weedNet`) for terms.

## Citation

If you use this dataset, please cite the original paper:

```bibtex
@ARTICLE{8115245,
  author={I. Sa and Z. Chen and M. Popović and R. Khanna and F. Liebisch and J. Nieto and R. Siegwart},
  journal={IEEE Robotics and Automation Letters},
  title={weedNet: Dense Semantic Weed Classification Using Multispectral Images and MAV for Smart Farming},
  year={2018},
  volume={3},
  number={1},
  pages={588-595},
  doi={10.1109/LRA.2017.2774979}
}
```

## Changelog

- **V1.0.0**: Initial standardized structure and COCO conversion utility
  - Reorganized dataset to follow standard structure specification
  - Created CSV and JSON annotations from segmentation masks
  - Generated COCO format annotations
  - Added conversion scripts and documentation

## Contact

- **Maintainers**: Dataset structure maintainers
- **Original Authors**: 
  - Inkyu Sa, Zetao Chen, Marija Popović, Raghav Khanna, Frank Liebisch, Juan Nieto, Roland Siegwart
- **Source**: `https://github.com/inkyusa/weedNet`
