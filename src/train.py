from model import create_model
from data_preprocessing import get_train_data
import matplotlib.pyplot as plt

model = create_model()

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

train_data = get_train_data("dataset/train")

history = model.fit(train_data, epochs=10)

# save model
# model.save("cnn_model.h5")
model.save("cnn_model.h5")
print("MODEL SAVED SUCCESSFULLY")


# accuracy graph
plt.plot(history.history['accuracy'])
plt.title("Model Accuracy")
plt.show()
