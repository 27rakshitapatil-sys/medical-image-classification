import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras

from common import (BUILDERS, get_metrics, load_train_val, model_path, OUT_DIR)

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=BUILDERS.keys(), default="mobilenet")
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--ft-epochs", type=int, default=4)
args = parser.parse_args()

train_ds, val_ds, class_weight, _ = load_train_val()
model, base = BUILDERS[args.model]()
model.summary()


def callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                      patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=2),
    ]


def compile_model(lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy", metrics=get_metrics())


compile_model(1e-3)
histories = [model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                       class_weight=class_weight, callbacks=callbacks())]

if base is not None and args.ft_epochs > 0:
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    compile_model(1e-5)
    histories.append(model.fit(train_ds, validation_data=val_ds,
                               epochs=args.ft_epochs,
                               class_weight=class_weight,
                               callbacks=callbacks()))

model.save(model_path(args.model))
print("Saved model to", model_path(args.model))

merged = {k: sum((h.history[k] for h in histories), [])
          for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(merged["accuracy"], label="train")
ax[0].plot(merged["val_accuracy"], label="validation")
ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
ax[1].plot(merged["loss"], label="train")
ax[1].plot(merged["val_loss"], label="validation")
ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/{args.model}_training_curves.png", dpi=150)
print("Saved training curves.")