from pathlib import Path
import pandas as pd

# Optional: if you have a DataFrame with captions
# df = pd.read_csv(r'C:\Users\dell7470\OneDrive\Desktop\machine training\text.csv')

# Path to Food13 folder
dataset_dir = Path(r'C:\Users\dell7470\OneDrive\Desktop\machine training\Food13')

rows = []

# Loop through dataset splits (train/val/test)
for split_folder in dataset_dir.iterdir():
    if split_folder.is_dir():  # train, val, test
        split = split_folder.name
        # Loop through food type subfolders
        for food_folder in split_folder.iterdir():
            if food_folder.is_dir():
                label = food_folder.name  # food type
                # Loop through images in the food folder
                for img_file in food_folder.glob('*.jpg'):
                    image_id = img_file.stem
                    # Optional: get caption from df if exists
                    if 'df' in globals():
                        row = df[df['image_id'] == image_id]
                        caption = row['clean_caption'].iloc[0] if not row.empty else ''
                    else:
                        caption = ''
                    
                    rows.append({
                        'image_path': str(img_file),
                        'image_id': image_id,
                        'caption': caption,
                        'label': label,
                        'split': split
                    })

# Create DataFrame and save CSV
meta = pd.DataFrame(rows)
meta.to_csv(r'C:\Users\dell7470\OneDrive\Desktop\machine training\Food13_metadata.csv', index=False)

print("Metadata CSV created successfully!")
