from tensorflow import keras
from tensorflow.keras import layers


def build_texture_model(size, learning_rate, seed):
    augmentation = keras.Sequential([
        layers.RandomRotation(0.012, seed=seed + 1),
        layers.RandomZoom(0.035, seed=seed + 2),
    ], name="training_augmentation")

    inputs = keras.Input((size, size, 3))
    x = augmentation(inputs)
    smooth = layers.AveragePooling2D(pool_size=9, strides=1, padding="same")(x)
    x = layers.Rescaling(8.0)(layers.Subtract()([x, smooth]))
    for filters, stride in ((32, 1), (64, 1), (128, 1)):
        x = layers.Conv2D(filters, 3, strides=stride, padding="same",
                          activation="relu", name=f"conv_{filters}")(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.MaxPooling2D()(x)
    grid = layers.Flatten()(layers.AveragePooling2D(max(1, size // 32))(x))
    strongest = layers.GlobalMaxPooling2D()(x)
    x = layers.Concatenate()([grid, strongest])
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.30, seed=seed + 4)(x)
    logits = layers.Dense(1, name="crack_logit")(x)
    probability = layers.Activation("sigmoid", name="crack_probability")(logits)
    model = keras.Model(inputs, probability, name="SteelScan_Texture_CNN")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model
