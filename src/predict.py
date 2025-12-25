import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("cnn_model.h5")

img = cv2.imread("test.jpg")
img = cv2.resize(img,(128,128))
img = img/255.0
img = np.reshape(img,(1,128,128,3))

pred = model.predict(img)

print("Class 1" if pred[0][0] > 0.5 else "Class 2")
