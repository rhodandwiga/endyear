import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
import shutil

# ----------------------------
# 0️⃣ Merge Collected Data
# ----------------------------
DATA_ROOT = r"C:\Users\dell7470\OneDrive\Desktop\machine training"
COLLECTED_DIR = os.path.join(DATA_ROOT, "CollectedData", "train")
TRAIN_DST_DIR = os.path.join(DATA_ROOT, "Food13", "train")

if os.path.exists(COLLECTED_DIR):
    print(f"Checking for new data in {COLLECTED_DIR}...")
    for class_name in os.listdir(COLLECTED_DIR):
        class_src = os.path.join(COLLECTED_DIR, class_name)
        if not os.path.isdir(class_src): continue
        
        class_dst = os.path.join(TRAIN_DST_DIR, class_name)
        os.makedirs(class_dst, exist_ok=True)
        
        for filename in os.listdir(class_src):
            src_file = os.path.join(class_src, filename)
            dst_file = os.path.join(class_dst, filename)
            
            if not os.path.exists(dst_file):
                try:
                    shutil.move(src_file, dst_file)
                    print(f"Integrating new training data: {class_name}/{filename}")
                except Exception as e:
                    print(f"Error moving {filename}: {e}")
    
    # Optional: cleanup empty dirs
    print("New data integration complete.")

# ----------------------------
# 1️⃣ Paths to dataset splits
# ----------------------------
train_dir = r"C:\Users\dell7470\OneDrive\Desktop\machine training\Food13\train"
val_dir   = r"C:\Users\dell7470\OneDrive\Desktop\machine training\Food13\val"
test_dir  = r"C:\Users\dell7470\OneDrive\Desktop\machine training\Food13\test"

# ----------------------------
# 2️⃣ Image preprocessing
# ----------------------------
img_size = (224, 224)
batch_size = 32

train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.3,
    height_shift_range=0.3,
    horizontal_flip=True,
    zoom_range=0.3,
    shear_range=0.2
)

val_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

train_flow = train_gen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

val_flow = val_gen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

test_flow = test_gen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

# ----------------------------
# 3️⃣ Compute class weights
# ----------------------------
y_train = train_flow.classes
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weights_dict = dict(zip(np.unique(y_train), class_weights))
print("Class weights:", class_weights_dict)

# ----------------------------
# 4️⃣ Build MobileNetV2 model
# ----------------------------
base = tf.keras.applications.MobileNetV2(
    input_shape=img_size + (3,),
    include_top=False,
    weights='imagenet'
)
base.trainable = False  # freeze initially

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.4)(x)
output = layers.Dense(train_flow.num_classes, activation='softmax')(x)

model = models.Model(base.input, output)
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# 5️⃣ Initial training (frozen base)
# ----------------------------
epochs_initial = 10
history = model.fit(
    train_flow,
    validation_data=val_flow,
    epochs=epochs_initial,
    class_weight=class_weights_dict
)

# ----------------------------
# 6️⃣ Fine-tuning (unfreeze top layers)
# ----------------------------
base.trainable = True
for layer in base.layers[:-30]:  # freeze all except last 30 layers
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),  # lower LR for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

epochs_finetune = 5
history_ft = model.fit(
    train_flow,
    validation_data=val_flow,
    epochs=epochs_finetune,
    class_weight=class_weights_dict
)

# ----------------------------
# 7️⃣ Evaluate on test set
# ----------------------------
test_flow.reset()
y_pred = model.predict(test_flow)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_flow.classes

cm = confusion_matrix(y_true, y_pred_classes)
print("Confusion Matrix:\n", cm)

target_names = list(test_flow.class_indices.keys())
print(classification_report(y_true, y_pred_classes, target_names=target_names))

# ----------------------------
# 8️⃣ Save fine-tuned model
# ----------------------------
model.save(r"C:\Users\dell7470\OneDrive\Desktop\machine training\food13_mobilenetv2_finetuned.h5")
print("Fine-tuned model saved successfully!")
