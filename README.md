# Satellite Image Classifier (EuroSAT) — Convolutional Neural Network

This project implements a Convolutional Neural Network (CNN) in TensorFlow to classify satellite land-use scenes from the **EuroSAT RGB dataset**. It demonstrates practical machine learning engineering, remote-sensing applications, and an end-to-end deep learning workflow—from data ingestion to real-world inference.

---

## Project Overview
Satellite imagery plays a key role in environmental monitoring, agriculture, land management, and space-based observation systems. This project builds a CNN capable of classifying **10 land-use categories**, including Forest, Residential, River, SeaLake, Pasture, and more. The model was trained from scratch on RGB images and achieved **74% accuracy** on a held-out test set.

---

## Features
- **End-to-end ML pipeline:** dataset loading, preprocessing, augmentation, batching, and splitting  
- **Custom CNN architecture:** three convolutional layers, global average pooling, dense layers, dropout  
- **Model evaluation:** accuracy/loss plots and a multi-class confusion matrix  
- **Real-world inference:** classify custom satellite images such as fields or vegetation  
- **Deployment-ready structure:** saved model (`.h5`) and reproducible training pipeline  

---

## Dataset: EuroSAT (RGB)

EuroSAT consists of **27,000+ labeled satellite images** captured by the Sentinel-2 mission.  
This project uses the **RGB version** (64×64 resolution), with the following 10 classes:

```
AnnualCrop, Forest, HerbaceousVegetation, Highway,
Industrial, Pasture, PermanentCrop, Residential,
River, SeaLake
```

---

## Technologies Used
- Python  
- TensorFlow / Keras  
- TensorFlow Datasets (TFDS)  
- NumPy  
- Matplotlib  

---

## Training Results
- **Test Accuracy:** ~74%  
- **Loss & Accuracy Curves:** generated during training  
- **Confusion Matrix:** produced to visualize misclassifications  

Once generated, you can save and add these images to your repo:

```
training_accuracy.png
training_loss.png
confusion_matrix.png
```

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/satellite-image-classifier.git
cd satellite-image-classifier
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Classifier

### Train model + evaluate + classify a custom image:
```bash
python3 satellite_image_classifier.py
```

If you place an image—such as `example_satellite_image.jpg`—in the project folder, the script will automatically preprocess and classify it after training.

---

## Example Inference Output
```
Image: example_satellite_image.jpg
Predicted class: HerbaceousVegetation (confidence: 0.50)
```

---

## Future Improvements
- Add **transfer learning models** (ResNet, EfficientNet) for higher accuracy  
- Train on **multispectral Sentinel-2 bands**  
- Include **Grad-CAM** heatmaps for interpretability  
- Deploy as a **web app** (Flask, FastAPI, or Streamlit)  
- Add geospatial formats like GeoTIFF support  

---

## Purpose
This project demonstrates practical skills in:

- Deep learning model design  
- Data preprocessing + augmentation  
- Satellite imagery analysis  
- Evaluation and deployment workflows  

Ideal for roles in **AI/ML, remote sensing, aerospace, and data science**.

## Training Results

### Training & Validation Accuracy
![Training Accuracy](training_accuracy.png)

### Training & Validation Loss
![Training Loss](training_loss.png)

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

---

## Author
Developed by **[Your Name]**  
Feel free to open an issue or contribute improvements!
