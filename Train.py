import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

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
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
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
# 3️⃣ Build MobileNetV2 model
# ----------------------------
base = tf.keras.applications.MobileNetV2(
    input_shape=img_size + (3,),
    include_top=False,
    weights='imagenet'
)
base.trainable = False  # freeze base layers

x = layers.GlobalAveragePooling2D()(base.output)
x = layers.Dropout(0.3)(x)
output = layers.Dense(train_flow.num_classes, activation='softmax')(x)

model = models.Model(base.input, output)
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# 4️⃣ Train the model
# ----------------------------
epochs = 10
history = model.fit(
    train_flow,
    validation_data=val_flow,
    epochs=epochs
)

# ----------------------------
# 5️⃣ Evaluate on test set
# ----------------------------
test_flow.reset()
y_pred = model.predict(test_flow)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_flow.classes

# Confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)
print("Confusion Matrix:\n", cm)

# Classification report
target_names = list(test_flow.class_indices.keys())
print(classification_report(y_true, y_pred_classes, target_names=target_names))

# ----------------------------
# 6️⃣ Save the trained model
# ----------------------------
model.save(r"C:\Users\dell7470\OneDrive\Desktop\machine training\food13_mobilenetv2.h5")
print("Model saved successfully!")
