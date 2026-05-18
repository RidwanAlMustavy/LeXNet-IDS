# LeXNet — Lightweight Explainable Network for Real-Time Intrusion Detection

> Official implementation of the paper:
> **"A Lightweight and Explainable AI Framework for Real-Time Cyber Threat Detection in Distributed Networks"**

---

## Overview

**LeXNet** is a hybrid 1D-CNN + LSTM deep learning model designed for:

- Real-time intrusion detection on the CIC-IDS2017 dataset
- Sub-2ms CPU inference latency
- Integrated DeepSHAP explainability for analyst workflows

| Model         | Accuracy  | F1-Score  | Latency    | Parameters  |
| ------------- | --------- | --------- | ---------- | ----------- |
| Random Forest | 95.9%     | 95.0%     | 0.9 ms     | —           |
| SVM (RBF)     | 92.3%     | 91.1%     | 4.8 ms     | —           |
| Std LSTM      | 96.4%     | 96.1%     | 3.2 ms     | 390,000     |
| **LeXNet**    | **97.8%** | **97.5%** | **1.7 ms** | **148,312** |

---

## Repository Structure

```
LeXNet-IDS/
├── README.md
├── requirements.txt
├── data/
│   └── README.md              # Dataset download instructions
├── preprocessing/
│   └── preprocess.py          # Full preprocessing pipeline
├── model/
│   └── lexnet.py              # CNN-LSTM model definition
├── training/
│   └── train.py               # Training script
├── inference/
│   └── realtime_window.py     # Sliding window real-time inference
├── explainability/
│   └── shap_analysis.py       # DeepSHAP integration
└── results/
    └── figures/               # Output figures
```

---

## Dataset

CIC-IDS2017 — Canadian Institute for Cybersecurity, University of New Brunswick

- **Official download:** https://www.unb.ca/cic/datasets/ids-2017.html
- **Kaggle mirror:** https://www.kaggle.com/datasets/cicdataset/cicids2017

See `data/README.md` for full setup instructions.

---

## Installation

```bash
git clone https://github.com/YOUR-USERNAME/LeXNet-IDS.git
cd LeXNet-IDS
pip install -r requirements.txt
```

---

## Quick Start

### 1. Preprocess the dataset

```bash
python preprocessing/preprocess.py \
    --input_dir ./data/raw \
    --output_dir ./data/processed
```

### 2. Train LeXNet

```bash
python training/train.py \
    --data_dir ./data/processed \
    --epochs 50 \
    --batch_size 512 \
    --output_dir ./results
```

### 3. Real-time sliding window inference

```bash
python inference/realtime_window.py \
    --model_path ./results/lexnet_model.h5 \
    --data_path ./data/processed/test.csv
```

### 4. Generate SHAP explanations

```bash
python explainability/shap_analysis.py \
    --model_path ./results/lexnet_model.h5 \
    --data_path ./data/processed/test.csv \
    --output_dir ./results/figures
```

---

## Requirements

See `requirements.txt` for full list.

Core dependencies:

- Python 3.10+
- TensorFlow 2.11.0
- scikit-learn 1.2.1
- SHAP 0.41.0
- imbalanced-learn 0.10.1

---

And the dataset:

```bibtex
@inproceedings{sharafaldin2018cicids2017,
  title     = {Toward Generating a New Intrusion Detection Dataset
               and Intrusion Traffic Characterization},
  author    = {Sharafaldin, Iman and Lashkari, Arash Habibi
               and Ghorbani, Ali A.},
  booktitle = {Proc. 4th Int. Conf. Inf. Syst. Secur. Privacy (ICISSP)},
  pages     = {108--116},
  year      = {2018}
}
```
