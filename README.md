# Medical Image Classification: Chest X-ray Pneumonia Detection

Mini project for Neural Networks & Deep Learning. Classifies chest X-rays as
NORMAL or PNEUMONIA using a baseline CNN and MobileNetV2 transfer learning,
with Grad-CAM explanations and a Flask web app.

## Results (624 test images)

| Metric | Baseline CNN | MobileNetV2 |
|---|---|---|
| Accuracy | 80.0% | 91.0% |
| ROC-AUC | 0.903 | 0.967 |
| Normal recall | 0.534 | 0.872 |
| Pneumonia recall | 0.959 | 0.933 |

## Setup
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Dataset
Download "Chest X-Ray Images (Pneumonia)" from Kaggle (paultimothymooney/chest-xray-pneumonia)
and place the `train` and `test` folders inside `data/`.

## Run
```
python train.py --model mobilenet
python evaluate.py --model mobilenet
python train.py --model baseline
python evaluate.py --model baseline
python web.py
```
Then open http://127.0.0.1:5000

> Educational project only. Not a medical diagnostic tool.