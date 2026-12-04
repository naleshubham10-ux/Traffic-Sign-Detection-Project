"""
Convolutional Neural Network (deep learning) model.

A CNN learns its own features straight from pixels instead of using hand-made
HOG/colour features. Architecture (input 32x32x3):

    [Conv 32 -> BN -> Conv 32 -> BN -> MaxPool -> Dropout 0.25]
    [Conv 64 -> BN -> Conv 64 -> BN -> MaxPool -> Dropout 0.25]
    [Conv 128 -> BN -> MaxPool -> Dropout 0.30]
    Flatten -> Dense 256 -> BN -> Dropout 0.5 -> Dense(num_classes, softmax)

* Conv layers detect edges -> shapes -> pictograms (hierarchical features).
* BatchNormalization stabilises and speeds up training.
* MaxPooling gives small translation invariance and shrinks the feature maps.
* Dropout randomly switches neurons off during training -> less over-fitting.
* On-the-fly augmentation layers (small rotation / zoom / shift / contrast)
  show the network a slightly different image every epoch.
TensorFlow is optional - the classical ML part of the project runs without it.
"""
from __future__ import annotations

import numpy as np

from . import config


def tf_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except ImportError:
        return False


def build_cnn(num_classes: int, img_size: int = config.IMG_SIZE):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tf.random.set_seed(config.RANDOM_STATE)
    aug = models.Sequential([
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomContrast(0.2),
    ], name="augmentation")

    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = aug(inputs)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters, n_conv, drop in ((32, 2, 0.25), (64, 2, 0.25), (128, 1, 0.30)):
        for _ in range(n_conv):
            x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(drop)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="TrafficSignCNN")
    model.compile(optimizer=tf.keras.optimizers.Adam(config.CNN_LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def train_cnn(X_tr, y_tr, X_va, y_va, num_classes, epochs=config.CNN_EPOCHS,
              batch_size=config.CNN_BATCH_SIZE, verbose=2):
    """Train the CNN with early stopping. y_* must be integer-encoded."""
    import tensorflow as tf

    model = build_cnn(num_classes)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                         start_from_epoch=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(X_tr.astype(np.float32), y_tr, validation_data=(X_va.astype(np.float32), y_va),
                        epochs=epochs, batch_size=batch_size, callbacks=callbacks, verbose=verbose)
    return model, history.history
