# Sugarbeet Weed Segmentation Dataset

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-green?logo=creativecommons&logoColor=white)](https://creativecommons.org/licenses/by-nc/4.0/)
[![Version](https://img.shields.io/badge/version-1.0.0-blue?logo=semver&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation)
[![GitHub stars](https://img.shields.io/github/stars/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Stars&color=orange&labelColor=orange&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation)
[![GitHub forks](https://img.shields.io/github/forks/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Forks&color=yellow&labelColor=yellow&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation)
[![GitHub watchers](https://img.shields.io/github/watchers/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Watchers&color=cyan&labelColor=cyan&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation)
[![GitHub issues](https://img.shields.io/github/issues/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Issues&color=red&labelColor=red&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation/issues)
[![GitHub pull requests](https://img.shields.io/github/issues-pr/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=PRs&color=lime&labelColor=lime&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation/pulls)
[![GitHub contributors](https://img.shields.io/github/contributors/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Contributors&color=purple&labelColor=purple&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation/graphs/contributors)
[![GitHub last commit](https://img.shields.io/github/last-commit/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation?style=flat&logo=github&label=Last%20Commit&color=gray&labelColor=gray&logoColor=white)](https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation/commits)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.xxxxx-indigo?logo=doi&logoColor=white)](https://doi.org/10.5281/zenodo.xxxxx)

A multispectral semantic segmentation dataset for sugar beet and weed classification using aerial imagery from micro aerial vehicles (MAVs).

- **Project page**: `https://github.com/inkyusa/weedNet`
- **Original paper**: `http://ieeexplore.ieee.org/document/8115245`
- **Dataset repository**: `https://github.com/ai-agriculture-circuits-and-systems/sugarbeet_weed_segmentation`

## TL;DR

- **Task**: Segmentation
- **Modality**: Multispectral
- **Platform**: UAV
- **Real/Synthetic**: Real
- **Images**: 155 labeled images
- **Classes**: 3 classes (background, sugarbeet, weed)
- **Resolution**: Variable (~1469×1008 pixels)
- **Annotations**: COCO JSON (bounding boxes), PNG segmentation masks
- **Total annotations**: 50,649 (train: 29,424, val: 3,577, test: 17,648)
- **License**: CC BY-NC 4.0 (see LICENSE)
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

- **Original dataset**: `https://github.com/inkyusa/weedNet`
- **This repository**: Hosts structure and conversion scripts only; place the downloaded folders under this directory.
- **Local license file**: See `LICENSE` (CC BY-NC 4.0).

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

- **CSV format** (stored under `sugarbeets/csv/{image_name}.csv`):
  - Format: `#item,x,y,width,height,label`
  - Coordinates use the top-left corner as origin (0, 0)
  - Units are in pixels
  - Bounding box format: `[x, y, width, height]`
  - Label: `1` = sugarbeet, `2` = weed

- **COCO format** (generated):
  - Generated using the provided conversion script
  - Follows standard COCO annotation format with images, annotations, and categories
  - Bounding boxes in `[x, y, width, height]` format

- **Segmentation masks**: Pixel-level segmentation masks stored in `sugarbeets/segmentations/` as indexed PNG files
  - Format: Indexed PNG
  - Pixel value 0: Background
  - Pixel value 1: Sugarbeet
  - Pixel value 2: Weed

- **Label maps**: Label mapping defined in `sugarbeets/labelmap.json` (background, sugarbeet, weed)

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

### Using COCO API

```python
from pycocotools.coco import COCO
import json
from PIL import Image

# Load COCO annotations
coco = COCO('annotations/sugarbeets_instances_train.json')

# Get all image IDs
img_ids = coco.getImgIds()
print(f"Total images: {len(img_ids)}")

# Get all category IDs
cat_ids = coco.getCatIds()
categories = [coco.loadCats([id])[0]['name'] for id in cat_ids]
print(f"Categories: {categories}")

# Load a specific image and its annotations
img_id = img_ids[0]
img_info = coco.loadImgs([img_id])[0]
ann_ids = coco.getAnnIds(imgIds=[img_id])
anns = coco.loadAnns(ann_ids)

print(f"Image: {img_info['file_name']}")
print(f"Size: {img_info['width']}x{img_info['height']}")
print(f"Annotations: {len(anns)}")

# Load segmentation mask
mask_path = f"sugarbeets/segmentations/{img_info['file_name'].split('/')[-1]}"
mask = Image.open(mask_path)
print(f"Mask size: {mask.size}")
```

### Converting to COCO format

If you need to regenerate COCO annotations from CSV files:

```bash
python scripts/convert_to_coco.py --root . --out annotations \
    --categories sugarbeets --splits train val test
```

### Dependencies

**Required**:
- `Pillow>=9.5` (for image processing)

**Optional**:
- `pycocotools>=2.0.7` (for COCO API)

Install with:
```bash
pip install -r requirements.txt
```

## Evaluation and Baselines

- **Primary metric**: 
  - Segmentation: mIoU (mean Intersection over Union), Pixel Accuracy, Dice Coefficient
  - Detection: mAP@[.50:.95] (mean Average Precision)
- **Baseline results**: See original paper (Sa et al., 2018) for SegNet-based architecture results with multispectral input (Red, NIR, NDVI channels)

## Datasheet (Data Card)

### Motivation

This dataset was created to support research on automated weed detection and selective weed treatment in agricultural fields using aerial imagery from micro aerial vehicles (MAVs).

### Composition

The dataset consists of:
- **Image types**: Multispectral aerial images (Red, NIR, NDVI channels)
- **Categories**: 3 classes (background, sugarbeet, weed)
- **Annotation format**: Segmentation masks (indexed PNG) and bounding boxes (CSV/COCO JSON)

### Collection Process

- **Source**: Images captured using multispectral cameras mounted on micro aerial vehicles
- **Annotation tool**: Manual annotation with pixel-level segmentation masks
- **Validation**: Training and test sets provided by original authors

### Preprocessing

- Images organized by modality (Red, NIR, NDVI)
- Segmentation masks converted to indexed PNG format (class IDs: 0, 1, 2)
- Bounding boxes extracted from segmentation masks for detection tasks

### Distribution

- Dataset is distributed under CC BY-NC 4.0 license
- Original source: `https://github.com/inkyusa/weedNet`
- This repository provides standardized structure and conversion utilities

### Maintenance

- Dataset structure has been standardized according to the dataset structure specification
- COCO format annotations are generated from CSV files using the provided conversion script

## Known Issues and Caveats

1. **Coordinate System**: All coordinates use top-left origin (0,0) with pixel units
2. **File Naming Convention**: Original dataset uses modality-specific naming (e.g., `0000_red_crop.png`). Standardized structure removes modality prefix.
3. **Segmentation Format**: Segmentation masks use indexed PNG format with class IDs (0, 1, 2) rather than RGB values
4. **Test Annotations**: Test set annotations are combined (single file per image) while training annotations are split by crop/weed type
5. **Variable Image Sizes**: Images have variable dimensions (~1469×1008 pixels)
6. **License**: Dataset licensed under CC BY-NC 4.0 (non-commercial use only)

## License

This dataset is licensed under the Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0).

Check the original dataset terms and cite appropriately.

See `LICENSE` file for full license text.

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

- **V1.0.0** (2025): Initial standardized structure and COCO conversion utility

## Contact

- **Maintainers**: Open to contributions via issue tracker
- **Original authors**: Inkyu Sa, Zetao Chen, Marija Popović, Raghav Khanna, Frank Liebisch, Juan Nieto, Roland Siegwart
- **Source**: `https://github.com/inkyusa/weedNet`
