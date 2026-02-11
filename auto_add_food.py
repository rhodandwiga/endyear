import os
import shutil
import random
import argparse
from ultralytics import YOLO
from PIL import Image

# Configuration
# --------------------
DEFAULT_TARGET_DIR = r"C:\Users\dell7470\OneDrive\Desktop\machine training\Food13"
DETECTOR_MODEL_PATH = r"C:\Users\dell7470\OneDrive\Desktop\machine training\food_detector\weights\best.pt"

def split_data(images, train_ratio=0.7, val_ratio=0.15):
    random.shuffle(images)
    num_images = len(images)
    
    train_end = int(num_images * train_ratio)
    val_end = int(num_images * (train_ratio + val_ratio))
    
    return {
        'train': images[:train_end],
        'val': images[train_end:val_end],
        'test': images[val_end:]
    }

def process_new_data(source_dir, target_dir=DEFAULT_TARGET_DIR, detector_path=DETECTOR_MODEL_PATH):
    print(f"Processing data from {source_dir}...")
    
    # Load Detector
    if os.path.exists(detector_path):
        print(f"Loading detector from {detector_path}")
        model = YOLO(detector_path)
    else:
        print(f"Warning: Detector model not found at {detector_path}.")
        print("Using center crop fallback.")
        model = None

    # Iterate over class folders in source_dir
    classes = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    if not classes:
        print(f"No class folders found in {source_dir}. Please organize images into subfolders named after the food.")
        return

    for class_name in classes:
        print(f"\nProcessing class: {class_name}")
        class_source_path = os.path.join(source_dir, class_name)
        
        # Get valid images
        images = [f for f in os.listdir(class_source_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if not images:
            continue

        # Split images
        splits = split_data(images)
        
        for split_name, split_images in splits.items():
            # Create target directory
            target_split_dir = os.path.join(target_dir, split_name, class_name)
            os.makedirs(target_split_dir, exist_ok=True)
            
            for img_name in split_images:
                src_path = os.path.join(class_source_path, img_name)
                dst_path = os.path.join(target_split_dir, img_name)
                
                # Use Detector to Crop
                if model:
                    try:
                        results = model(src_path, verbose=False)
                        # Get detection with highest confidence
                        best_box = None
                        max_conf = -1
                        
                        for result in results:
                            for box in result.boxes:
                                if box.conf[0] > max_conf:
                                    max_conf = box.conf[0]
                                    best_box = box
                        
                        if best_box is not None:
                            # Crop and save
                            im = Image.open(src_path)
                            # box.xyxy is [x1, y1, x2, y2]
                            coords = best_box.xyxy[0].tolist()
                            crop = im.crop((coords[0], coords[1], coords[2], coords[3]))
                            crop.save(dst_path)
                            print(f"  Cropped and saved {img_name} to {split_name}")
                        else:
                             # Fallback: Copy original if no detection
                             shutil.copy2(src_path, dst_path)
                             print(f"  No detection for {img_name}, copied original to {split_name}")
                             
                    except Exception as e:
                        print(f"  Error processing {img_name}: {e}")
                        shutil.copy2(src_path, dst_path)
                else:
                    # No model, just copy
                    shutil.copy2(src_path, dst_path)
                    print(f"  Copied {img_name} to {split_name} (no detector)")

    print("\nData ingestion complete.")
    print("You should now run 'python trainrun.py' to retrain the classifier with the new data.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest new food data using detections.")
    parser.add_argument("source", help="Path to the folder containing new food subfolders")
    args = parser.parse_args()
    
    process_new_data(args.source)
