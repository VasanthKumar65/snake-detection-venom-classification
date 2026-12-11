#!/usr/bin/env python3
"""
annotations_to_coco_auto_fixed.py

Converts your manual annotation JSONs into a single COCO-format JSON.

Assumes JSON format like:
{
  "image": "Images\\3faf256094af4e80a9a2ea32fc7695d0.jpg",
  "width": 800,
  "height": 600,
  "boxes": [[59, 107, 620, 352]]
}

- Supports:
    boxes = [[x1, y1, x2, y2], ...]      (your current format)
    or boxes = [{"x1":..., "y1":..., "x2":..., "y2":...}, ...]

- Uses `image` field if present to find the image file.
- If `image` is missing, falls back to matching by JSON filename stem.
"""

import os
import json
import argparse
from glob import glob
from PIL import Image
from datetime import datetime
from config import IMAGES_DIR, ANNOTATIONS_DIR, COCO_JSON


def find_image_for_json(json_path, images_root, data):
    """
    Resolve the actual image path.
    1) Prefer data["image"] if present.
    2) Else, try to infer from the json filename (stem + common extensions).
    """
    # 1) Use "image" field if present
    if isinstance(data, dict) and "image" in data and data["image"]:
        # e.g. "Images\\3faf2560...jpg" -> "3faf2560...jpg"
        img_rel = data["image"]
        img_name = os.path.basename(img_rel)
        candidate = os.path.join(images_root, img_name)
        if os.path.exists(candidate):
            return candidate

    # 2) Fallback: use json filename stem
    stem = os.path.splitext(os.path.basename(json_path))[0]  # "3faf...jpg" or "3faf..."
    # If stem still has ".jpg" etc inside (like "3faf...jpg"), split once more:
    stem_no_ext, ext_inner = os.path.splitext(stem)
    candidates = []

    # Try stem as-is and stem_no_ext with typical extensions
    exts = [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]
    for e in exts:
        candidates.append(os.path.join(images_root, stem + e))
        candidates.append(os.path.join(images_root, stem_no_ext + e))

    for c in candidates:
        if os.path.exists(c):
            return c

    return None


def load_boxes(data):
    """
    Load boxes from JSON data, supporting:
      boxes = [[x1, y1, x2, y2], ...]
      or
      boxes = [{"x1":..., "y1":..., "x2":..., "y2":...}, ...]
    Returns a list of [x1, y1, x2, y2] (float).
    """
    boxes_raw = data.get("boxes", [])
    norm_boxes = []

    for b in boxes_raw:
        # Case 1: dict-style
        if isinstance(b, dict):
            try:
                x1 = float(b["x1"])
                y1 = float(b["y1"])
                x2 = float(b["x2"])
                y2 = float(b["y2"])
                norm_boxes.append([x1, y1, x2, y2])
                continue
            except Exception:
                # fall through to next check
                pass

        # Case 2: list/tuple-style [x1, y1, x2, y2]
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            x1, y1, x2, y2 = b[:4]
            norm_boxes.append([float(x1), float(y1), float(x2), float(y2)])
        else:
            # unsupported box format
            continue

    return norm_boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=IMAGES_DIR, help="Path to root Images folder")
    ap.add_argument("--ann", default=ANNOTATIONS_DIR, help="Path to annotations folder (JSON files)")
    ap.add_argument("--out", default=COCO_JSON, help="Output COCO JSON path")
    args = ap.parse_args()

    images_root = args.images
    ann_root = args.ann
    out_path = args.out

    # Find all JSONs in annotation folder (non-recursive; add **/*.json if you want recursive)
    json_files = sorted(glob(os.path.join(ann_root, "*.json")))
    print(f"Found {len(json_files)} annotation JSONs.")

    coco = {
        "info": {
            "description": "Snake detection dataset (auto-converted from custom JSON)",
            "version": "1.0",
            "year": datetime.now().year,
            "date_created": datetime.now().isoformat()
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "snake",
                "supercategory": "animal"
            }
        ]
    }

    img_id_map = {}  # img_path -> image_id
    ann_id = 1
    img_id = 1

    for jf in json_files:
        try:
            with open(jf, "r") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[WARN] Failed to load JSON {jf}: {e}")
            continue

        img_path = find_image_for_json(jf, images_root, data)
        if img_path is None:
            print(f"[WARN] Could not find image for JSON: {os.path.basename(jf)}")
            continue

        # Ensure image exists and get size if needed
        try:
            with Image.open(img_path) as im:
                w_img, h_img = im.size
        except Exception as e:
            print(f"[WARN] Could not open image {img_path} for JSON {jf}: {e}")
            continue

        width = int(data.get("width", w_img))
        height = int(data.get("height", h_img))

        # Register image if not seen
        if img_path not in img_id_map:
            coco["images"].append({
                "id": img_id,
                "file_name": os.path.basename(img_path),
                "width": width,
                "height": height
            })
            img_id_map[img_path] = img_id
            this_image_id = img_id
            img_id += 1
        else:
            this_image_id = img_id_map[img_path]

        # Load boxes
        boxes = load_boxes(data)
        if not boxes:
            print(f"[WARN] No valid boxes in JSON: {os.path.basename(jf)}")
            continue

        for (x1, y1, x2, y2) in boxes:
            # Convert to COCO bbox: [x, y, width, height]
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            if bw <= 0 or bh <= 0:
                continue
            area = bw * bh

            coco["annotations"].append({
                "id": ann_id,
                "image_id": this_image_id,
                "category_id": 1,  # snake
                "bbox": [x1, y1, bw, bh],
                "area": area,
                "iscrowd": 0
            })
            ann_id += 1

    # Save COCO JSON
    with open(out_path, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"[DONE] Wrote COCO JSON with {len(coco['images'])} images and {len(coco['annotations'])} annotations to:")
    print("       ", out_path)


if __name__ == "__main__":
    main()
