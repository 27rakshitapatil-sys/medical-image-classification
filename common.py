"""Shared settings, data loading and model definitions."""
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
IMG_SIZE = (160, 160)
BATCH = 32
DATA_DIR = "data"
OUT_DIR = "outputs"
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

os.makedirs(OUT_DIR, exist_ok=True)
tf.keras.utils.set_random_seed(SEED)


def model_path(name):
    return os.path.join(OUT_DIR, f"{name}.keras")


def load_train_val():
    kw = dict(validation_split=0.2, seed=SEED, image_size=IMG_SIZE,
              batch_size=BATCH, label_mode="binary")
    train = keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/train", subset="training", **kw)
    val = keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/train", subset="validation", **kw)

    counts = {c: len(os.listdir(f"{DATA_DIR}/train/{c}")) for c in CLASS_NAMES}
    total = sum(counts.values())
    class_weight = {i: total / (2 * counts[c]) for i, c in enumerate(CLASS_NAMES)}
    print("Train image counts:", counts)
    print("Class weights:", class_weight)

    auto = tf.data.AUTOTUNE
    return train.prefetch(auto), val.prefetch(auto), class_weight, counts


def load_test():
    test = keras.utils.image_dataset_from_directory(
        f"{DATA_DIR}/test", image_size=IMG_SIZE, batch_size=BATCH,
        label_mode="binary", shuffle=False)
    return test.prefetch(tf.data.AUTOTUNE)


def get_augment():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def get_metrics():
    return [
        "accuracy",
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
    ]


def build_baseline():
    inp = keras.Input((*IMG_SIZE, 3))
    x = get_augment()(inp)
    x = layers.Rescaling(1.0 / 255)(x)
    for filters in (32, 64, 128):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="baseline_cnn"), None


def build_mobilenet():
    base = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = keras.Input((*IMG_SIZE, 3))
    x = get_augment()(inp)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="mobilenetv2_transfer"), base


BUILDERS = {"baseline": build_baseline, "mobilenet": build_mobilenet}