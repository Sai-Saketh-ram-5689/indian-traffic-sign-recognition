# 🤖 Model Information

## Download
[`best_model.pth`](https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition/releases/download/v1.0-model/best_model.pth)
(56.8 MB) is attached to the [v1.0-model release](https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition/releases/tag/v1.0-model).

```bash
curl -L -o best_model.pth https://github.com/Sai-Saketh-ram-5689/indian-traffic-sign-recognition/releases/download/v1.0-model/best_model.pth
sha256sum best_model.pth   # b6eca0e6e34ce1635aa238b7a8d65108cd72780a595345985b7799aeda4bed6e
```

## Model Architecture

### EfficientNet-B0 Backbone
```
Input: 224x224x3 RGB Image
    ↓
EfficientNet-B0 Feature Extractor
    ↓ (1280 features)
Custom Classifier:
├── Dropout(0.3)
├── Linear(1280 → 512) + ReLU
├── Dropout(0.2)
└── Linear(512 → 59) [Output Classes]
```

## Training Details

### Dataset
- **Total Images**: 13,971
- **Classes**: 59 Indian traffic signs
- **Split**: 70% train, 15% val, 15% test
- **Split method**: stratified, `random_state=42` (see `create_data_splits` in `train.py`)
- **Augmentation**: Resize 256 and random crop 224, rotation (±15°), colour jitter (brightness and contrast 0.2), horizontal flip (p = 0.1)
- **Source and license**: not documented in this repository; check the dataset's terms before redistributing it

### Training Configuration
Reproduce with `python train.py --data-dir <dataset folder>`.
```python
{
    "architecture": "EfficientNet-B0",
    "optimizer": "AdamW",
    "learning_rate": 0.001,
    "weight_decay": 0.01,
    "gradient_clip_norm": 1.0,
    "batch_size": 32,
    "epochs": 25,
    "scheduler": "ReduceLROnPlateau (mode=max, factor=0.5, patience=3)",
    "device": "CPU"
}
```

### Performance Metrics
| Metric | Value |
|--------|-------|
| **Best Validation Accuracy** | **92.25%** |
| Final Training Accuracy | 93.06% |
| Training Time | 5.8 hours |
| Total Parameters | 4,693,687 |
| Model Size | 56.8 MB |
| Inference Speed | ~165ms per image |

## Training Progress
- **Epoch 1**: 86.17% validation accuracy
- **Epoch 14**: 92.01% validation accuracy  
- **Epoch 21**: 92.25% validation accuracy (best)
- **Convergence**: Excellent with minimal overfitting

## Model Comparison
| Model | Accuracy | Parameters |
|-------|----------|------------|
| **Our EfficientNet-B0** | **92.25%** | 4.69M |
| ResNet-50 | 88.5% | 25.6M |
| MobileNet-V3 | 86.2% | 3.2M |
| VGG-16 | 84.1% | 138M |

The baseline rows come from experiments that are not included in this repository.

## Usage Example

### Loading the Model
```python
import torch
from streamlit_app import SimpleEfficientNet   # defined in streamlit_app.py

# Initialize model
model = SimpleEfficientNet(num_classes=59)

# Load trained weights
checkpoint = torch.load('best_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Model loaded with {checkpoint.get('val_acc', 'N/A')}% accuracy")
```

### Inference Example
```python
from PIL import Image
from torchvision import transforms

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load and predict
image = Image.open('traffic_sign.jpg')
input_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    confidence, predicted = torch.max(probabilities, 0)
    
print(f"Predicted class: {predicted.item()}")
print(f"Confidence: {confidence.item()*100:.2f}%")
```

## File Structure
```
best_model.pth      # trained weights (download from the release; streamlit_app.py loads them from the repository root)
streamlit_app.py    # model definition (SimpleEfficientNet) and the app
train.py            # training script that produced best_model.pth
class_names.json    # class id -> sign name, used by the app
```

## Verification
- **File Size**: 56,797,703 bytes
- **SHA-256**: `b6eca0e6e34ce1635aa238b7a8d65108cd72780a595345985b7799aeda4bed6e`
- **Checkpoint keys**: `epoch` (21), `model_state_dict`, `optimizer_state_dict`, `val_acc` (92.2488)
- **PyTorch Version**: 2.7.0+cpu
- **Python Version**: 3.13

## License
The code is released under the [MIT License](LICENSE). The weights were fine-tuned from ImageNet-pretrained `timm`
weights on a dataset whose license is not documented here, so check both sets of terms before using them commercially.
The dataset is not included.

---
**Note**: This model is trained specifically for Indian traffic signs and may not generalize well to other regions without fine-tuning.
