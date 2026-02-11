import os
import shutil
import yaml
from ultralytics import YOLO


SOURCE_DATA_DIR = r"C:\Users\dell7470\OneDrive\Desktop\machine training\Food13"
YOLO_DATA_DIR = r"C:\Users\dell7470\OneDrive\Desktop\machine training\yolo_dataset"


DEFAULT_LABEL = "0 0.5 0.5 0.9 0.9" 

def create_yolo_structure():
    if os.path.exists(YOLO_DATA_DIR):
        shutil.rmtree(YOLO_DATA_DIR)
    
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(YOLO_DATA_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(YOLO_DATA_DIR, 'labels', split), exist_ok=True)

def convert_data():
    print("Converting Food13 dataset to YOLO format...")
    create_yolo_structure()

    for split in ['train', 'val', 'test']:
        split_source_dir = os.path.join(SOURCE_DATA_DIR, split)
        if not os.path.exists(split_source_dir):
            continue
            
        # Iterate over all class folders (e.g., chapati, mandazi)
        for class_name in os.listdir(split_source_dir):
            class_dir = os.path.join(split_source_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            for img_name in os.listdir(class_dir):
                if not img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    continue
                
                # paths
                src_img_path = os.path.join(class_dir, img_name)
                
                # Unique name to prevent conflicts if different classes have same filenames
                new_filename = f"{class_name}_{img_name}"
                dst_img_path = os.path.join(YOLO_DATA_DIR, 'images', split, new_filename)
                dst_label_path = os.path.join(YOLO_DATA_DIR, 'labels', split, os.path.splitext(new_filename)[0] + ".txt")
                
                # Copy Image
                shutil.copy2(src_img_path, dst_img_path)
                
                # Create Label
                with open(dst_label_path, 'w') as f:
                    f.write(DEFAULT_LABEL)
                    
    print("Data conversion complete.")

def create_yaml():
    data = {
        'path': YOLO_DATA_DIR,
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {
            0: 'food'
        }
    }
    
    yaml_path = os.path.join(YOLO_DATA_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f)
    return yaml_path

def train_yolo(yaml_path):
    print("Starting YOLOv8 training...")
    # Load a model
    model = YOLO("yolov8n.pt")  # load a pretrained model (recommended for training)

    # Train the model
    results = model.train(
        data=yaml_path, 
        epochs=10, 
        imgsz=640,
        project=r"C:\Users\dell7470\OneDrive\Desktop\machine training",
        name="food_detector"
    )
    print("Training complete. Model saved in 'food_detector/weights/best.pt'")

if __name__ == "__main__":
    convert_data()
    yaml_file = create_yaml()
    train_yolo(yaml_file)
