import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from tensorflow import keras

from common import CLASS_NAMES, OUT_DIR, load_test, model_path

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["baseline", "mobilenet"],
                    default="mobilenet")
args = parser.parse_args()

test_ds = load_test()
model = keras.models.load_model(model_path(args.model))

y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
probs = model.predict(test_ds, verbose=0).ravel()
preds = (probs > 0.5).astype(int)

report = classification_report(y_true, preds, target_names=CLASS_NAMES, digits=3)
auc = roc_auc_score(y_true, probs)
print(report)
print("ROC-AUC:", round(auc, 4))
with open(f"{OUT_DIR}/{args.model}_report.txt", "w") as f:
    f.write(report + f"\nROC-AUC: {auc:.4f}\n")

cm = confusion_matrix(y_true, preds)
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.title(f"Confusion matrix ({args.model})")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/{args.model}_confusion_matrix.png", dpi=150)
plt.close()

fpr, tpr, _ = roc_curve(y_true, probs)
plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title(f"ROC curve ({args.model})"); plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/{args.model}_roc.png", dpi=150)
print(f"Saved report, confusion matrix and ROC curve to {OUT_DIR}/")