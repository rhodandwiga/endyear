import re
import pandas as pd
from pathlib import Path

def clean_caption(text):
    if pd.isna(text):
        return ""
    text = str(text)
    # remove urls and mentions
    text = re.sub(r'http\S+|www\.\S+|@\w+', '', text)
    # remove hashtags but keep the word (e.g. "#bhaji" -> "bhaji")
    text = re.sub(r'#', '', text)
    # remove emojis and other non-text characters (basic)
    text = re.sub(r'[^\x00-\x7F]+',' ', text)
    # remove punctuation except spaces
    text = re.sub(r'[^\w\s]', ' ', text)
    # collapse spaces and lowercase
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text

# load csv (adjust path)
df = pd.read_csv(r'C:\Users\dell7470\OneDrive\Desktop\machine training\text.csv', dtype=str, encoding='utf-8', low_memory=False)

# assuming first col is id and second col is caption
df.columns = ['image_id', 'caption']  # rename as needed
df['clean_caption'] = df['caption'].fillna('').apply(clean_caption)

# save preview
df[['image_id','clean_caption']].to_csv('captions_cleaned.csv', index=False)
print(df[['image_id','clean_caption']].head())
