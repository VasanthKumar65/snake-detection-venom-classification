#!/usr/bin/env python3
"""
annotate_images.py
Simple OpenCV-based annotation tool for drawing bounding boxes around snakes.
- Left mouse drag to draw a box.
- Press 'a' to auto-propose a box (contour-based) on current image.
- Press 'n' to go to next image.
- Press 'p' to go to previous image.
- Press 's' to save annotations to annotations/<image_name>.json
- Press 'q' to quit (annotations saved automatically).
Outputs per-image JSON:
  {"image": "<rel_path>", "width": W, "height": H, "boxes": [[x1,y1,x2,y2], ...]}
"""
import os, sys, json, argparse, cv2, glob
from pathlib import Path
from config import IMAGES_DIR, ANNOTATIONS_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--images", default=IMAGES_DIR, help="Folder with images (jpg/png)")
parser.add_argument("--out", default=ANNOTATIONS_DIR, help="Folder to save JSON annotations")
args = parser.parse_args()

IMG_EXTS = ["*.jpg","*.jpeg","*.png","*.bmp"]
img_paths = []
for e in IMG_EXTS:
    img_paths += sorted(glob.glob(os.path.join(args.images, e)))
if len(img_paths)==0:
    print("No images found in", args.images); sys.exit(1)
os.makedirs(args.out, exist_ok=True)

idx = 0
loaded_idx = None  # which image the in-memory boxes belong to
boxes = []  # for current image
drawing = False
ix = iy = 0
cur_img = None
cur_display = None

def load_annotations(path):
    p = os.path.join(args.out, os.path.basename(path) + ".json")
    if os.path.exists(p):
        try:
            with open(p,"r") as f:
                d = json.load(f)
                return d.get("boxes", [])
        except:
            return []
    return []

def save_annotations(img_path, boxes_list, w, h):
    p = os.path.join(args.out, os.path.basename(img_path) + ".json")
    data = {"image": os.path.relpath(img_path), "width": w, "height": h, "boxes": boxes_list}
    with open(p,"w") as f:
        json.dump(data, f)
    print("Saved", p)

def propose_box_by_contour(img):
    # simple grayscale + sobel/threshold + largest contour bounding box
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        gradx = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
        grady = cv2.Sobel(blur, cv2.CV_8U, 0, 1, ksize=3)
        grad = cv2.addWeighted(gradx, 0.5, grady, 0.5, 0)
        _, th = cv2.threshold(grad, 30, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7,7))
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        # choose largest contour by area
        c = max(contours, key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(c)
        # expand a little
        pad = int(0.05 * max(w,h))
        x1 = max(0, x-pad); y1 = max(0, y-pad)
        x2 = min(img.shape[1]-1, x+w+pad); y2 = min(img.shape[0]-1, y+h+pad)
        if (x2-x1) < 10 or (y2-y1) < 10:
            return None
        return [int(x1), int(y1), int(x2), int(y2)]
    except Exception as e:
        print("Propose error:", e)
        return None

def draw_boxes(img, boxes_list):
    im = img.copy()
    for b in boxes_list:
        x1,y1,x2,y2 = b
        cv2.rectangle(im, (x1,y1), (x2,y2), (0,255,0), 2)
    return im

def mouse_cb(event, x, y, flags, param):
    global drawing, ix, iy, boxes, cur_display, cur_img
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        cur_display = draw_boxes(cur_img.copy(), boxes)
        cv2.rectangle(cur_display, (ix,iy), (x,y), (255,0,0), 2)
        cv2.imshow("Annotator", cur_display)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1,y1 = min(ix,x), min(iy,y)
        x2,y2 = max(ix,x), max(iy,y)
        if x2-x1>5 and y2-y1>5:
            boxes.append([int(x1),int(y1),int(x2),int(y2)])
        cur_display = draw_boxes(cur_img.copy(), boxes)
        cv2.imshow("Annotator", cur_display)

while True:
    img_path = img_paths[idx]
    img = cv2.imread(img_path)
    if img is None:
        print("Could not read", img_path); idx = (idx+1) % len(img_paths); continue
    cur_img = img.copy()
    if loaded_idx != idx:  # only reload from disk when we move to another image
        boxes = load_annotations(img_path)
        loaded_idx = idx
    cur_display = draw_boxes(img.copy(), boxes)
    cv2.namedWindow("Annotator", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Annotator", mouse_cb)
    cv2.imshow("Annotator", cur_display)
    print(f"[{idx+1}/{len(img_paths)}] {img_path}  boxes={len(boxes)}")
    key = cv2.waitKey(0) & 0xFF
    if key == ord("q"):
        # save and quit
        save_annotations(img_path, boxes, img.shape[1], img.shape[0])
        break
    elif key == ord("n"):
        save_annotations(img_path, boxes, img.shape[1], img.shape[0])
        idx = min(idx+1, len(img_paths)-1)
    elif key == ord("p"):
        save_annotations(img_path, boxes, img.shape[1], img.shape[0])
        idx = max(0, idx-1)
    elif key == ord("s"):
        save_annotations(img_path, boxes, img.shape[1], img.shape[0])
    elif key == ord("d"):
        # delete last box
        if boxes:
            boxes.pop(-1)
            cur_display = draw_boxes(cur_img.copy(), boxes)
            cv2.imshow("Annotator", cur_display)
    elif key == ord("a"):
        # auto-propose
        prop = propose_box_by_contour(cur_img)
        if prop:
            boxes.append(prop); cur_display = draw_boxes(cur_img.copy(), boxes)
            cv2.imshow("Annotator", cur_display)
            print("Auto-proposed box:", prop)
        else:
            print("Auto-propose failed.")
    else:
        # default: save & next
        save_annotations(img_path, boxes, img.shape[1], img.shape[0])
        idx = min(idx+1, len(img_paths)-1)

cv2.destroyAllWindows()
print("Done.")
