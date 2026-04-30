import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# ===== LOAD MODEL =====
model = tf.keras.models.load_model("cancer_model.h5")

# ===== IMAGE PATH =====
img_path = "test.jpg"   # put your image here

# ===== PREPROCESS =====
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# ===== PREDICT =====
prediction = model.predict(img_array)

# ===== RESULT =====
if prediction[0][0] > 0.5:
    print("Cancer Detected ⚠️")
else:
    print("Normal ✅")

print("Confidence:", float(prediction[0][0]))