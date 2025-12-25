from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_train_data(path):
    datagen = ImageDataGenerator(
        rescale=1./255,
        zoom_range=0.2,
        shear_range=0.2,
        horizontal_flip=True
    )

    return datagen.flow_from_directory(
        path,
        target_size=(128,128),
        batch_size=32,
        class_mode='binary'
    )
