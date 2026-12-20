import argparse
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

from common import CLASS_NAMES, IMG_SIZE, OUT_DIR, model_path

parser = argparse.ArgumentParser()
parser.add_argument("image")
parser.add_argument("--model", choices=["baseline", "mobilenet"],
                    default="mobilenet")
args = parser.parse_args()

model = keras.models.load_model(model_path(args.model))
img = keras.utils.load_img(args.image, target_size=IMG_SIZE)
arr = keras.utils.img_to_array(img)[None, ...].astype("float32")

prob = float(model.predict(arr, verbose=0)[0][0])
label = CLASS_NAMES[int(prob > 0.5)]
confidence = prob if prob > 0.5 else 1 - prob
print(f"Prediction: {label}  (confidence {confidence:.1%}, "
      f"P(pneumonia) = {prob:.3f})")

if args.model == "mobilenet":
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    head = model.layers[-1]
    x = keras.applications.mobilenet_v2.preprocess_input(arr.copy())
    with tf.GradientTape() as tape:
        conv = base(x, training=False)
        pooled = tf.reduce_mean(conv, axis=(1, 2))
        pred = head(pooled)
    grads = tape.gradient(pred, conv)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], IMG_SIZE)[..., 0].numpy()

    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(img); ax[0].set_title("Input X-ray"); ax[0].axis("off")
    ax[1].imshow(img); ax[1].imshow(cam, cmap="jet", alpha=0.4)
    ax[1].set_title(f"Grad-CAM: {label} ({confidence:.0%})"); ax[1].axis("off")
    plt.tight_layout()
    out = f"{OUT_DIR}/gradcam_result.png"
    plt.savefig(out, dpi=150)
    print("Saved Grad-CAM to", out)