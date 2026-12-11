import os
import cv2
import pandas as pd
from tqdm import tqdm

# === CONFIG ===
from config import RAW_CSV as CSV_PATH, IMAGES_DIR, CLEAN_CSV as OUTPUT_CSV, CORRUPTED_CSV

# Load dataset
df = pd.read_csv(CSV_PATH)

print(f"🔍 Total images listed in CSV: {len(df)}")

valid_rows = []
corrupted = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Validating images"):
    # Construct actual path from uuid_image
    img_filename = row["uuid_image"]
    img_path = os.path.join(IMAGES_DIR, img_filename)

    # Ensure path exists
    if not os.path.exists(img_path):
        corrupted.append((idx, img_filename, "missing"))
        continue

    # Try opening image
    try:
        img = cv2.imread(img_path)
        if img is None:
            corrupted.append((idx, img_filename, "corrupt"))
            continue
    except Exception as e:
        corrupted.append((idx, img_filename, str(e)))
        continue

    # Add valid image path into row
    row["real_image_path"] = img_path
    valid_rows.append(row)

# Save clean dataset
clean_df = pd.DataFrame(valid_rows)
clean_df.to_csv(OUTPUT_CSV, index=False)

# Save corrupted list
if corrupted:
    pd.DataFrame(corrupted, columns=["row_idx", "file_name", "reason"]).to_csv(CORRUPTED_CSV, index=False)

print(f"✅ Clean dataset saved: {len(clean_df)} valid images → {OUTPUT_CSV}")
print(f"⚠️ Corrupted/Missing: {len(corrupted)} → {CORRUPTED_CSV}")
