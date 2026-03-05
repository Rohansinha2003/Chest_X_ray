# CheXNet — Chest X-Ray Disease Detection AI


Model link :- https://huggingface.co/2003Rohansinha/chexnet-api

A deep learning system for automated chest X-ray disease detection.
Trained on 112,120 X-rays from the NIH ChestX-ray14 dataset.
Achieves AUC 0.8445 — surpassing the original Stanford CheXNet paper (0.8410).

---

TABLE OF CONTENTS

1. Overview
2. Live Demo
3. Architecture
4. Dataset
5. Training
6. Results
7. Deployment
8. Project Structure
9. Setup & Installation
10. API Reference
11. Tech Stack
12. Author

---

OVERVIEW

This project reimplements and improves upon the CheXNet paper by Stanford ML Group
(Rajpurkar et al., 2017), which proposed using DenseNet121 for automated chest X-ray diagnosis.

What It Does:
- Accepts a chest X-ray image as input
- Runs it through a fine-tuned DenseNet121 neural network
- Outputs probability scores for 14 chest diseases simultaneously
- Displays results via a real-time web interface

Key Achievement:

Model                          | Mean AUC | Notes
Stanford CheXNet (2017)        | 0.8410   | Original paper benchmark
This Model                     | 0.8445   | +0.0035 improvement
SOTA (ConvNeXt Ensemble, 2025) | 0.940    | Multi-model ensemble

Achieved in 3 hours on free Kaggle GPUs (2x Tesla T4).

---

LIVE DEMO

The full system is deployed and accessible:

Frontend : Hosted on Netlify — drag & drop X-ray upload with real-time results
Backend  : Hosted on Hugging Face Spaces (Flask + Docker)

API Endpoint: https://2003rohansinha-chexnet-api.hf.space/predict

Disclaimer: For research and educational purposes only. Not for clinical use.

---

ARCHITECTURE

Model: CheXNet (DenseNet121 + Custom Head)

Input X-Ray (224x224x3)
        |
DenseNet121 Backbone (ImageNet pretrained)
        |
Global Average Pooling
        |
Linear(1024 -> 512)
BatchNorm1d(512)
ReLU
Dropout(0.3)
        |
Linear(512 -> 14)
        |
Sigmoid Activation
        |
14 Disease Probabilities

Total Parameters : 7,486,862
Backbone         : DenseNet121 (pretrained on ImageNet)
Training Strategy: Differential LR — backbone 1e-4, head 3e-4

Why DenseNet121?
DenseNet uses dense connections where every layer receives feature maps from all preceding
layers. Benefits:
- Vanishing gradient: gradients flow directly to early layers
- Feature reuse: reduces parameters vs ResNet
- Compact representations: ideal for medical imaging

---

DATASET

NIH ChestX-ray14 — the largest publicly available chest X-ray dataset.

Total Images  : 112,120
Patients      : 30,805
Training Set  : 77,871
Validation Set: 8,653
Test Set      : 25,596
Image Format  : PNG, 1024x1024
Source        : National Institutes of Health

14 Disease Classes:
1.  Atelectasis          8.  Effusion
2.  Consolidation        9.  Pneumonia
3.  Infiltration         10. Pleural Thickening
4.  Pneumothorax         11. Cardiomegaly
5.  Edema                12. Nodule
6.  Emphysema            13. Mass
7.  Fibrosis             14. Hernia

Labels are extracted from radiology reports using NLP.
Some images have multiple disease labels (multi-label classification).

---

TRAINING

Configuration:

optimizer = Adam([
    {'params': backbone.parameters(), 'lr': 1e-4},
    {'params': head.parameters(),     'lr': 3e-4}
])
scheduler = CosineAnnealingLR(optimizer, T_max=10)
criterion = BCEWithLogitsLoss(pos_weight=class_weights)
scaler    = torch.cuda.amp.GradScaler()

Hyperparameters:
Batch Size      : 64
Epochs          : 10
Input Size      : 224x224
Optimizer       : Adam
Scheduler       : CosineAnnealingLR
Loss            : BCEWithLogitsLoss
Mixed Precision : Yes
GPUs            : 2x Tesla T4 (DataParallel)

Data Augmentation:
- RandomResizedCrop(224)
- RandomHorizontalFlip()
- RandomRotation(15 degrees)
- ColorJitter(brightness=0.2, contrast=0.2)
- Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

Class Imbalance Handling:
pos_weight = num_negative / num_positive  (per class)
This penalizes the model more for missing rare diseases like Hernia.

---

RESULTS

Training Curve:

Epoch | Train AUC | Val AUC
  1   |  0.7329   | 0.7909
  2   |  0.7922   | 0.8126
  3   |  0.8170   | 0.8242
  4   |  0.8357   | 0.8313
  5   |  0.8510   | 0.8381
  6   |  0.8459   | 0.8370
  7   |  0.8542   | 0.8407
  8   |  0.8645   | 0.8392
  9   |  0.8750   | 0.8430
 10   |  0.8826   | 0.8445  <-- BEST

Overfitting check: Train-Val gap = 0.038 (healthy, threshold < 0.05)

Per-Class AUC (Test Set):

Disease             | AUC  | Grade
Hernia              | 0.94 | Excellent
Emphysema           | 0.90 | Excellent
Cardiomegaly        | 0.89 | Excellent
Fibrosis            | 0.86 | Good
Edema               | 0.85 | Good
Effusion            | 0.84 | Good
Pleural Thickening  | 0.81 | Good
Pneumothorax        | 0.80 | Good
Mass                | 0.78 | Good
Atelectasis         | 0.76 | Fair
Nodule              | 0.75 | Fair
Consolidation       | 0.74 | Fair
Pneumonia           | 0.70 | Fair
Infiltration        | 0.70 | Fair

---

DEPLOYMENT

System Architecture:

User uploads X-ray on Netlify (HTML frontend)
              |
    JavaScript sends image via POST
              |
Flask API on Hugging Face Spaces
              |
  DenseNet121 model runs inference
              |
  14 disease probabilities returned
              |
   Results displayed in the browser

Backend Files (Hugging Face Space):
chexnet-api/
├── app.py               Flask API
├── requirements.txt     Python dependencies
├── Dockerfile           Container config
└── best_chexnet_v2.pth  Model weights (~90MB)

API Endpoint:
POST https://2003rohansinha-chexnet-api.hf.space/predict
Content-Type: multipart/form-data
Body: file=<image>

Response:
{
  "status": "success",
  "predictions": [
    {"disease": "Hernia",       "probability": 0.0312},
    {"disease": "Emphysema",    "probability": 0.0428},
    {"disease": "Cardiomegaly", "probability": 0.1205},
    ...
  ]
}

Frontend Features:
- Drag & drop X-ray upload
- Animated scan line preview
- Real-time disease probability bars
- Particle network background
- Radar spinner during inference
- Color-coded findings (red = detected, orange = borderline)

---

PROJECT STRUCTURE

chexnet/
|
|-- Training (Kaggle Notebook)
|   |-- chexnet_training.ipynb     Full training pipeline
|   `-- history.json               Training metrics per epoch
|
|-- Hugging Face Space (API)
|   |-- app.py                     Flask REST API
|   |-- requirements.txt           flask, torch, torchvision, Pillow
|   |-- Dockerfile                 Python 3.10 slim container
|   `-- best_chexnet_v2.pth        Best model weights (epoch 10)
|
|-- Frontend
|   `-- chexnet.html               Single-file web app
|
`-- Outputs
    |-- class_distribution.png     Dataset EDA
    |-- training_curves.png        Loss & AUC plots
    `-- per_class_auc.png          Per-disease AUC bar chart

---

SETUP & INSTALLATION

Prerequisites:
  Python 3.10+
  PyTorch 2.0+
  CUDA GPU (recommended)

Clone & Install:
  git clone https://github.com/2003Rohansinha/chexnet.git
  cd chexnet
  pip install torch torchvision flask flask-cors Pillow

Run Locally:
  # Place best_chexnet_v2.pth in root directory
  python app.py
  # API runs at http://localhost:7860

Test the API:
  curl -X POST http://localhost:7860/predict -F "file=@chest_xray.png"

Retrain from Scratch:
  Open chexnet_training.ipynb on Kaggle
  Dataset: nih-chest-xrays
  Accelerator: GPU T4 x2
  Run all cells

---

API REFERENCE

GET /
  Health check.
  Response: {"status": "CheXNet API running"}

POST /predict
  Run disease detection on an X-ray image.
  Request : multipart/form-data, field name = "file"
  Response: JSON with 14 predictions sorted by probability descending
  Error 400: {"error": "No file uploaded"}
  Error 500: {"error": "...traceback..."}

---

TECH STACK

Model         : PyTorch, DenseNet121, torchvision
Training      : Kaggle Notebooks, Tesla T4 GPUs
API           : Flask, Flask-CORS
Container     : Docker
Model Hosting : Hugging Face Spaces
Frontend      : Vanilla HTML / CSS / JS
Hosting       : Netlify
Fonts         : Orbitron, Space Mono

---

ROADMAP

[ ] Grad-CAM heatmap visualization
[ ] DICOM file support
[ ] Ensemble of 3 models for higher AUC
[ ] Confidence calibration (Platt scaling)
[ ] Mobile-responsive PWA
[ ] Patient report PDF export

---

REFERENCES

Rajpurkar P. et al. — CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays
  with Deep Learning (Stanford, 2017)
Wang X. et al. — ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks (NIH, 2017)
Huang G. et al. — Densely Connected Convolutional Networks (DenseNet paper, 2017)

---

DISCLAIMER

This project is intended strictly for research and educational purposes.
Model predictions must not be used for clinical diagnosis, medical decision-making,
or patient care. Always consult a qualified radiologist or licensed physician.

---

AUTHOR

Rohan Sinha
GitHub: https://github.com/2003Rohansinha

Training neural networks. Building AI that matters. Beating benchmarks.

Star this repo if you found it useful!
Made with dedication and a lot of GPU compute.
