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
- **Head:** Dropout 0.3, a 512-unit hidden layer with ReLU, Dropout 0.2, then a 59-way output
- **Input:** 224 × 224 RGB, ImageNet normalisation
- **Training:** AdamW (learning rate 0.001, weight decay 0.01), batch size 32, ReduceLROnPlateau, random crop,
  rotation, colour jitter and horizontal-flip augmentation, stratified 70 / 15 / 15 split ([`train.py`](train.py))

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

The app needs the trained weights, `best_model.pth` (56.8 MB), in the repository root. Download them from the
[v1.0-model release](https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition/releases/tag/v1.0-model):

```bash
curl -L -o best_model.pth https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition/releases/download/v1.0-model/best_model.pth
sha256sum best_model.pth          # b6eca0e6e34ce1635aa238b7a8d65108cd72780a595345985b7799aeda4bed6e
```

```bash
streamlit run streamlit_app.py    # opens http://localhost:8501
```

To retrain, point `train.py` at a copy of the dataset (a `traffic_sign.csv` and an `Images/<class_id>/` folder per
class). It writes `best_model.pth`, `training_history.json` and a plot to `training_results/`.

```bash
python train.py --data-dir path/to/Indian-Traffic-Sign-Dataset
```

## Project structure

```text
streamlit_app.py       model definition, preprocessing and the Streamlit UI
train.py               training script that produced best_model.pth
class_names.json       class id -> sign name, used by the app
MODEL_INFO.md          architecture, training configuration and metrics
results/               training history (JSON) and training curves
screenshots/           screenshots of the running app
requirements.txt
```

## Limitations

- **Dataset not included.** Retraining needs the Indian traffic sign dataset, whose source and license are not
  documented here.
- **Validation accuracy only.** Results on the held-out test split and per-class errors are not reported.
- **Inference time varies with hardware.** The screenshot shows 0.27 s for one image on CPU.

## Roadmap

- Document the dataset source and license
- Report test-split accuracy and a confusion matrix

## License

The code is MIT-licensed ([LICENSE](LICENSE)). See [MODEL_INFO.md](MODEL_INFO.md#license) for the terms that
apply to the trained weights.
