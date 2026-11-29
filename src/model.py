from tensorflow import keras
from tensorflow.keras import layers


def build_model(size, learning_rate, seed):
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.04, seed=seed + 1),
        layers.RandomZoom(0.08, seed=seed + 2),
        layers.RandomBrightness(0.06, value_range=(0, 1), seed=seed + 3),
    ], name="training_augmentation")

    inputs = keras.Input((size, size, 3))
    x = augmentation(inputs)
    for filters, stride in ((32, 2), (64, 1), (128, 1)):
        x = layers.Conv2D(filters, 3, strides=stride, padding="same",
                          activation="relu", name=f"conv_{filters}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.35, seed=seed + 4)(x)
    logits = layers.Dense(1, name="crack_logit")(x)
    probability = layers.Activation("sigmoid", name="crack_probability")(logits)
    model = keras.Model(inputs, probability, name="SteelScan_CNN")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
