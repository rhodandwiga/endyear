from flask import Flask, request, jsonify, render_template
from PIL import Image
import io
import numpy as np
import tensorflow as tf
import pandas as pd
import google.generativeai as genai
import json
import time
import random
import os

# Configure Gemini
GENAI_API_KEY = "AIzaSyDRWkhevvUHlYs9yBmXei6T9DqxCmp0B7U" # user provided key
genai.configure(api_key=GENAI_API_KEY)

from ultralytics import YOLO

model = genai.GenerativeModel('gemini-2.0-flash')

# Initialize Detector (might not exist yet)
DETECTOR_PATH = r"C:\Users\dell7470\OneDrive\Desktop\machine training\food_detector\weights\best.pt"
detector = None
if os.path.exists(DETECTOR_PATH):
    try:
        detector = YOLO(DETECTOR_PATH)
        print("YOLO Detector loaded successfully.")
    except Exception as e:
        print(f"Failed to load detector: {e}")
else:
    print("YOLO Detector not found. Run 'train_detector.py' to train it.")

app = Flask(__name__)

# Load models and data
food_model = tf.keras.models.load_model('food13_mobilenetv2_finetuned.h5')
nutrition = pd.read_csv('nutrition_lookup.csv').set_index('food_type')

class_names = [
    'bhaji', 'chapati', 'githeri', 'kachumbari', 'kukuchoma',
    'mandazi', 'masalachips', 'matoke', 'mukimo', 'nyamachoma',
    'pilau', 'sukumawiki', 'ugali'
]

base_model = tf.keras.applications.MobileNetV2(weights='imagenet')
decode_preds = tf.keras.applications.mobilenet_v2.decode_predictions

CLASS_THRESHOLD = 0.6

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB').resize((224,224))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, 0)

class FuzzyWeightEstimator:
    def __init__(self):
        # Fuzzy Sets for Size
        self.sizes = {'Small': 1, 'Medium': 2, 'Large': 3}
        # Fuzzy Sets for Density
        self.densities = {'Light': 0.8, 'Average': 1.0, 'Heavy': 1.2}
        
        # Base weights in grams for user reference (Medium, Average)
        self.base_weight = 250 

    def estimate_weight(self, size_str, density_str):
        # Defuzzification Logic (Centroid-like or Rule-based)
        
        # 1. Map inputs to numerical scores
        s_score = self.sizes.get(size_str, 2) # Default Medium
        d_score = self.densities.get(density_str, 1.0) # Default Average

        # 2. Apply Fuzzy Rules
        # Rule 1: IF Size is Small THEN Base is 150g
        # Rule 2: IF Size is Medium THEN Base is 300g
        # Rule 3: IF Size is Large THEN Base is 500g
        
        if s_score == 1: base = 150
        elif s_score == 2: base = 300
        else: base = 500

        # Rule 4: Apply Density Modifier
        estimated_grams = base * d_score
        
        return int(estimated_grams)

fuzzy_estimator = FuzzyWeightEstimator()

def get_gemini_analysis(image_bytes):
    max_retries = 3
    base_delay = 1
    
    for attempt in range(max_retries):
        try:
            img = Image.open(io.BytesIO(image_bytes))
            prompt = f"""
            Analyze this food image. It might contain one or multiple food items (a mixed platter).
            1. Identify ALL food items present.
            2. For EACH item, estimate the visual size (Small, Medium, Large) and density.
            3. Provide nutritional information PER 100 GRAMS for each item.
    
            Return ONLY a raw JSON object (no markdown) with this structure:
            {{
                "items": [
                    {{
                        "food": "Name",
                        "confidence": 0.95,
                        "visual_size": "Medium",
                        "density": "Average",
                        "nutrition_per_100g": {{
                            "calories": 0,
                            "protein": 0,
                            "carbohydrates": 0,
                            "fat": 0,
                            "fiber": 0,
                            "sugar": 0
                        }}
                    }}
                ]
            }}
            """
            response = model.generate_content([prompt, img])
            text = response.text.strip()
            # Clean up if model returns markdown
            if text.startswith('```json'):
                text = text[7:]
            if text.endswith('```'):
                text = text[:-3]
            return json.loads(text)
            
        except Exception as e:
            print(f"Gemini API Error (Attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                sleep_time = (base_delay * (2 ** attempt)) + random.uniform(0, 1)
                print(f"Retrying in {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
            else:
                print("Max retries reached. Returning None.")
                return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('image')
    # portion_g is now treated as a "default" scaling factor if needed, 
    # but we will rely on fuzzy estimation for the mixed platter.
    # We can still use it to scale the *total* if the user overrides, 
    # but for now let's assume the fuzzy estimator does the work per item.
    
    if not file:
        return jsonify({'error': 'No image uploaded'}), 400

    img_bytes = file.read()
    
    # default to full image
    processed_image = img_bytes 
    is_cropped = False

    # ---------------------------------------------------------
    # STAGE 1: DETECTION (find where the food is)
    # ---------------------------------------------------------
    # Note: For mixed platters, YOLO might pick up just one item or the whole plate.
    # If it picks up one item, we might miss the others. 
    # For now, we will TRUST GEMINI for mixed platters and skip YOLO cropping 
    # if we suspect a mixed meal, OR we just pass the full image to Gemini 
    # if specific confidence thresholds aren't met.
    
    # Let's try to recognize a SINGLE item first with high confidence.
    # If low confidence, we assume it's complex/mixed and send to Gemini.
    
    x = preprocess_image(img_bytes) # Use full image for classification first
    preds_food = food_model.predict(x)[0]
    class_idx = np.argmax(preds_food)
    confidence = float(preds_food[class_idx])

    # If local model is very sure, use it (Single Item Optimization)
    if confidence >= CLASS_THRESHOLD:
        class_name = class_names[class_idx]
        nut = nutrition.loc[class_name].to_dict()
        scale = 1.0 # Default to 100g reference if we don't have size info locally yet
        # (We could add fuzzy logic here too using the full image, but let's keep it simple)
        
        return jsonify({
            'food': class_name,
            'confidence': confidence,
            'nutrition': nut, 
            'items': [{ # Standardize structure
                'food': class_name,
                'weight_g': 100,
                'nutrition': nut
            }],
            'meta': {'cropped': False, 'method': 'local_model'}
        })

    # ---------------------------------------------------------
    # STAGE 2: GEMINI (Multi-Item / Complex)
    # ---------------------------------------------------------
    # If local model is unsure, we ask Gemini to analyze the FULL image
    # to catch all items on the plate.
    
    print("Local model unsure. Asking Gemini...")
    gemini_result = get_gemini_analysis(img_bytes) 
    
    if gemini_result and 'items' in gemini_result:
        total_nutrition = {
            "calories": 0, "protein": 0, "carbohydrates": 0, "fat": 0, "fiber": 0, "sugar": 0
        }
        processed_items = []
        
        for item in gemini_result['items']:
             # Calculate Portion using Fuzzy Logic per item
             size = item.get('visual_size', 'Medium')
             density = item.get('density', 'Average')
             estimated_g = fuzzy_estimator.estimate_weight(size, density)
             
             # Scale Nutrition
             nut_100 = item.get('nutrition_per_100g', {})
             scale = estimated_g / 100.0
             
             item_nutrition = {k: float(v) * scale for k, v in nut_100.items()}
             
             # Add to total
             for k in total_nutrition:
                 total_nutrition[k] += item_nutrition.get(k, 0)
                 
             processed_items.append({
                 'food': item['food'],
                 'confidence': item.get('confidence', 0.8),
                 'visual_size': size,
                 'weight_g': estimated_g,
                 'nutrition': item_nutrition
             })
             
             # ---------------------------------------------------------
             # AUTO-SAVE FOR TRAINING (Continuous Learning)
             # ---------------------------------------------------------
             try:
                 food_name = item['food']
                 # Clean filename
                 safe_name = "".join([c for c in food_name if c.isalnum() or c in (' ', '_', '-')]).strip()
                 
                 save_dir = os.path.join("CollectedData", "train", safe_name)
                 os.makedirs(save_dir, exist_ok=True)
                 
                 timestamp = int(time.time())
                 # We are saving the FULL image for each labeled item. 
                 # This is "weakly labeled" data but better than nothing.
                 filename = f"{safe_name}_{timestamp}.jpg"
                 filepath = os.path.join(save_dir, filename)
                 
                 if not os.path.exists(filepath): # Avoid writing same file multiple times if multiple items
                     with open(filepath, "wb") as f:
                         f.write(img_bytes)
                     
                 print(f"Available for training: {filepath}")
             except Exception as e:
                 print(f"Auto-save failed: {e}") 

        return jsonify({
             'food': 'Mixed Platter' if len(processed_items) > 1 else processed_items[0]['food'],
             'confidence': 0.9, # Gemini is usually high confidence
             'nutrition': total_nutrition,
             'items': processed_items,
             'meta': {
                 'source': 'gemini_fuzzy',
                 'method': 'generative_ai'
             }
        })
    else:
        return jsonify({'error': 'Food type could not be recognized by local model or Gemini', 'confidence': confidence}), 400

if __name__ == '__main__':
    app.run(debug=True)
