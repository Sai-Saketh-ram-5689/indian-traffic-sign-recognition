# Indian Traffic Sign Recognition

**A 59-class Indian traffic sign classifier: EfficientNet-B0 fine-tuned in PyTorch, served through a Streamlit
app.**

![Python](https://img.shields.io/badge/Python-3.9%2B-1E3A8A)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-334155)
![timm](https://img.shields.io/badge/timm-EfficientNet--B0-334155)
![Streamlit](https://img.shields.io/badge/Streamlit-app-475569)

![Streamlit app home screen](screenshots/app-home.png)

## Overview

Road-sign datasets and pretrained models mostly cover European and US signs. This project fine-tunes an
ImageNet-pretrained EfficientNet-B0 on 13,971 images of 59 Indian traffic sign classes and wraps the model in a
Streamlit app. You upload a photo and get the top five predictions with confidence scores.

## Results

| Metric | Value |
| --- | --- |
| Best validation accuracy | **92.25%** (epoch 21 of 25) |
| Final training accuracy | 93.06% |
| Parameters | 4.69 M |
| Training | 25 epochs on CPU, about 5.8 hours |

The validation accuracy and training accuracy come from [`results/training_history.json`](results/training_history.json).
The test split was not evaluated separately, so no test accuracy is reported.

![Training curves](results/training_curves.png)

## Model

- **Backbone:** `timm` EfficientNet-B0, pretrained on ImageNet, 1,280 output features
- **Head:** two hidden layers (512, 256) with batch norm, ReLU and dropout, then a 59-way output
- **Input:** 224 × 224 RGB, ImageNet normalisation
- **Training:** AdamW (learning rate 0.001), batch size 32, ReduceLROnPlateau, rotation, colour jitter and
  horizontal-flip augmentation, 70 / 15 / 15 split

More detail: [MODEL_INFO.md](MODEL_INFO.md).

## Demo

An uploaded sign and the app's prediction:

<p>
  <img src="screenshots/uploaded-sign.png" alt="Uploaded 'no vehicles in both directions' sign" width="40%">
  <img src="screenshots/prediction-results.png" alt="Top-5 predictions with confidence scores" width="55%">
</p>

## Run it

```bash
git clone https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition.git
cd indian-traffic-sign-recognition
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The app needs the trained weights, `best_model.pth` (about 57 MB), in the repository root. `streamlit_app.py`
loads them from there. The weights are not stored in this repository. See [MODEL_INFO.md](MODEL_INFO.md#download)
for the download link.

```bash
streamlit run streamlit_app.py    # opens http://localhost:8501
```

## Project structure

```text
streamlit_app.py       model definition, preprocessing and the Streamlit UI
MODEL_INFO.md          architecture, training configuration and metrics
results/               training history (JSON) and training curves
screenshots/           screenshots of the running app
requirements.txt
```

## Limitations

- **No training code.** This repository holds the inference app and training results, not the training script or
  dataset, so the 92.25% cannot be reproduced from it.
- **Class names need the dataset CSV.** `load_class_names()` reads a local path from the original machine. Elsewhere
  the app falls back to labels such as "Traffic Sign Class 12".
- **Validation accuracy only.** Results on the held-out test split and per-class errors are not reported.
- **Inference time varies with hardware.** The screenshot shows 0.27 s for one image on CPU.

## Roadmap

- Add the training script and dataset source so the result can be reproduced
- Bundle the class-name mapping with the app
- Report test-split accuracy and a confusion matrix
