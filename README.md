<p align="center">
  <img src="assets/readme/hero.svg" alt="Brain Tumour Classification — EfficientNetB0 MRI Classifier" width="100%" />
</p>

<p align="center">
  <strong>4-class brain MRI tumour classification using EfficientNetB0 transfer learning and a Streamlit inference app.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/TensorFlow-2.15-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow 2.15" />
  <img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/github/last-commit/aswinkj2006/Brain-Tumour-Classification" alt="Last Commit" />
</p>

---

> **Disclaimer:** This project is for **educational and research demonstration** only and must **not** be used for clinical medical diagnosis.

## Overview

**Brain-Tumour-Classification** compares a custom CNN and transfer learning architectures in `Brain_Tumour_Classification_Aswin_K_J.ipynb`, and deploys the trained **EfficientNetB0** model (`model/efficientnet.weights.h5`) in a **Streamlit** web app (`app.py`) to classify brain MRI scans into **Glioma Tumor**, **Meningioma Tumor**, **No Tumor**, and **Pituitary Tumor**.

## Features

- **EfficientNetB0 Transfer Learning (`app.py`)**: Uses frozen ImageNet-pretrained `EfficientNetB0` + `GlobalAveragePooling2D` + dense classification head (`224×224` input).
- **Bundled Sample MRI Scans (`sample_images/`)**: Includes 8 sample images (2 per class) alongside custom image upload (`jpg`, `jpeg`, `png`).
- **Training Notebook (`Brain_Tumour_Classification_Aswin_K_J.ipynb`)**: Documents preprocessing, model comparison, and evaluation.

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | TensorFlow 2.15 (`tensorflow.keras.applications.EfficientNetB0`), `numpy` |
| Web UI & Imaging | Streamlit 1.26, Pillow |
| Notebook | Jupyter Notebook |

## Getting Started

```bash
git clone https://github.com/aswinkj2006/Brain-Tumour-Classification.git
cd Brain-Tumour-Classification
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
├── assets/readme/                                 # README hero SVG
├── model/efficientnet.weights.h5                  # Trained EfficientNetB0 weights
├── sample_images/                                 # 8 sample MRI scans (glioma, meningioma, no, pituitary)
├── Brain_Tumour_Classification_Aswin_K_J.ipynb    # Training & evaluation notebook
├── app.py                                         # Streamlit inference UI
├── requirements.txt                               # Python dependencies
└── runtime.txt                                    # Python runtime version
```

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Aswin K J** — [@aswinkj2006](https://github.com/aswinkj2006)
