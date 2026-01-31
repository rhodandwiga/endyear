from flask import Flask, request, jsonify, render_template
from PIL import Image
import io
import numpy as np
import tensorflow as tf
import pandas as pd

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

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files.get('image')
    portion_g = float(request.form.get('portion_g', 100))

    if not file:
        return jsonify({'error': 'No image uploaded'}), 400

    img_bytes = file.read()
    x = preprocess_image(img_bytes)

    # Step 1: Predict food type
    preds_food = food_model.predict(x)[0]
    class_idx = np.argmax(preds_food)
    confidence = float(preds_food[class_idx])

    if confidence < CLASS_THRESHOLD:
        return jsonify({'error': 'Food type could not be recognized', 'confidence': confidence}), 400

    class_name = class_names[class_idx]
    nut = nutrition.loc[class_name].to_dict()
    scale = portion_g / 100.0
    scaled = {k: float(v) * scale for k, v in nut.items()}

    return jsonify({
        'food': class_name,
        'confidence': confidence,
        'nutrition': scaled
    })

if __name__ == '__main__':
    app.run(debug=True)
