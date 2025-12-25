import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("cnn_model.h5")


# Image path
img_path = "test.jpg"   # change if needed

# Load & preprocess image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]

# Output
if prediction > 0.5:
    print("🐶 Dog")
else:
    print("🐱 Cat")

print("Confidence:", prediction)
