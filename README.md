# 🛡️ VeriVision — AI-Powered Deepfake Image Detection System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red)
![Gradio](https://img.shields.io/badge/Gradio-Interactive%20UI-orange)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Deepfake%20Detection-green)
![Status](https://img.shields.io/badge/Status-Experimental-yellow)

**An AI-powered forensic system for detecting manipulated and synthetic images using deep learning and multi-scale image analysis.**

Built to identify visual inconsistencies, synthetic artifacts, and image manipulation patterns commonly found in AI-generated or deepfake imagery.

</div>

---

## 📌 Overview

**VeriVision** is an experimental deepfake image detection framework designed to classify images as **Authentic** or **Deepfake** using modern computer vision techniques.

The system leverages an **EfficientNet-B4 backbone** for feature extraction and introduces **multi-scale forensic inspection** to improve robustness against visual noise and image post-processing.

Designed with a lightweight deployment mindset, VeriVision includes:

* 🔍 **Real-time image analysis**
* 🧠 **Deep learning–based classification**
* 📱 **HEIC/iPhone image support**
* 🛡️ **Multi-scale forensic verification**
* ⚙️ **Interactive Gradio dashboard**
* 🚀 **Production-style architecture for experimentation**

---

## ✨ Key Features

### 🔬 Deepfake Image Detection

Analyze uploaded images and classify them as:

* **Authentic**
* **Likely Real**
* **Deepfake**

based on learned visual representations and forensic scoring.

### 🧠 EfficientNet-B4 Backbone

Uses **EfficientNet-B4**, a high-performance convolutional neural network architecture known for balancing:

* Accuracy
* Computational efficiency
* Feature extraction quality

### 📊 Multi-Scale Image Analysis

Instead of evaluating a single image version, VeriVision performs **multi-scale verification**, analyzing:

1. Original image
2. Denoised/blurred image
3. Resampled image

This helps reduce false positives caused by:

* Camera sensor noise
* Compression artifacts
* Minor image distortions

### 📱 HEIC/iPhone Support

Supports **HEIC/HEIF image formats**, enabling direct uploads from iPhones without conversion.

### 🌐 Interactive Dashboard

Comes with a user-friendly **Gradio-based interface** for real-time experimentation and testing.

### 🔄 Model Adaptation Framework

Includes a prototype workflow for:

* manual fine-tuning
* model evolution
* future adaptation to emerging AI-generated image styles

---

## 🏗️ System Architecture

```text
                Input Image
                      │
                      ▼
              Image Preprocessing
         (Resize, Crop, Normalize)
                      │
                      ▼
            Multi-Scale Augmentation
      ┌────────────┬────────────┬────────────┐
      │ Original   │ Denoised   │ Resampled  │
      └────────────┴────────────┴────────────┘
                      │
                      ▼
             EfficientNet-B4 Model
                      │
                      ▼
              Deepfake Probability
                      │
                      ▼
          Confidence-Based Decision
      ┌────────────┬───────────────┐
      │ Authentic  │ Deepfake      │
      └────────────┴───────────────┘
```

---

## 🧰 Tech Stack

| Category         | Technology      |
| ---------------- | --------------- |
| Deep Learning    | PyTorch         |
| Model Backbone   | EfficientNet-B4 |
| Interface        | Gradio          |
| Image Processing | Pillow          |
| HEIC Support     | pillow-heif     |
| Scheduling       | APScheduler     |

---

## 📂 Project Structure

```bash
VeriVision/
│── deepfakeImage.py      # Core detection architecture
│── deepImage_2.py        # Advanced Gradio dashboard
│── letsgo.py             # Optimized forensic detector
│── README.md
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/Pratyushi0/VeriVison.git

cd VeriVison
```

### 2. Create Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install torch torchvision timm gradio pillow pillow-heif apscheduler numpy
```

---

## 🚀 Running the Project

### Option 1 — Launch Optimized Detector

```bash
python letsgo.py
```

Features:

* Multi-scale verification
* HEIC support
* Confidence-based verdict system
* Interactive web UI

---

### Option 2 — Launch Dashboard Version

```bash
python deepImage_2.py
```

Features:

* Live image detection
* Simulated model training
* Auto-update monitoring framework

---

### Option 3 — CLI Testing Mode

```bash
python deepfakeImage.py
```

Then provide an image path:

```text
Enter image path to scan:
```

Example output:

```text
[RESULT] Analysis Complete:
>Status: REAL
>Confidence: 92.4%
```

---

## 🧪 Detection Methodology

VeriVision follows a **computer vision–based forensic approach**.

The detection process includes:

### 1. Preprocessing

Images are normalized and resized to a standard format.

### 2. Feature Extraction

An **EfficientNet-B4** backbone extracts visual features that may indicate:

* texture inconsistencies
* unnatural facial blending
* compression anomalies
* synthetic rendering patterns

### 3. Multi-Scale Verification

The image is analyzed under multiple transformations to improve robustness.

### 4. Confidence Gating

Prediction scores are evaluated using thresholds to reduce uncertain classifications.

---

## 📈 Example Verdict Categories

| Score Range               | Verdict                |
| ------------------------- | ---------------------- |
| High confidence fake      | 🔴 Confirmed Deepfake  |
| Medium uncertainty        | 🟡 Likely Real         |
| High confidence authentic | 🟢 Confirmed Authentic |

---

## 🔒 Limitations

VeriVision is currently an **experimental research prototype** and should not be treated as a definitive forensic authority.

Current limitations include:

* limited training transparency
* no benchmark dataset metrics yet
* no production deployment pipeline
* evolving generative AI may reduce detection reliability

Future improvements may include:

* transformer-based architectures
* frequency-domain analysis
* explainable AI heatmaps
* benchmark evaluation datasets
* model versioning

---

## 🛣️ Roadmap

* [ ] Benchmark evaluation pipeline
* [ ] Explainable AI visualizations
* [ ] REST API support
* [ ] Docker deployment
* [ ] Batch image analysis
* [ ] Cloud deployment
* [ ] Model retraining automation
* [ ] Real-time detection API

---

## 🤝 Contributing

Contributions are welcome.

If you'd like to improve VeriVision:

1. Fork the repository
2. Create a feature branch

```bash
git checkout -b feature-name
```

3. Commit changes

```bash
git commit -m "Added new feature"
```

4. Push branch

```bash
git push origin feature-name
```

5. Open a Pull Request

---

## 📜 License

This project is currently released for **educational and research purposes**.

Please add an official license before production or commercial usage.

---

## 👤 Author

**Pratyushi**

Building AI systems for computer vision, forensic intelligence, and deep learning experimentation.

---

## ⭐ Support

If you found this project useful, consider giving it a **star** on GitHub.

It helps improve visibility and supports continued development.
