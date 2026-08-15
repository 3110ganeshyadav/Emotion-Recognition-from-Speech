# 🎤 Emotion Recognition from Speech Using Deep Learning

## CodeAlpha Machine Learning Internship Project

### 👨‍💻 Developed By
Ganesh Yadav

---

## 📌 Project Overview

This project recognizes human emotions from speech using audio processing and deep learning techniques.

The RAVDESS Speech Emotion Recognition dataset is used to extract MFCC features from speech recordings. A CNN-LSTM model is then trained to classify different emotions.

---

## 🎯 Objective

The objective of this project is to build a Deep Learning model capable of identifying emotions from speech audio.

---

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

---

## 🎵 Dataset

The project uses the RAVDESS Speech Emotion Recognition dataset.

The dataset contains 1,440 speech recordings from 24 actors.

### Emotion Classes

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

---

## 🎧 Feature Extraction

MFCC (Mel-Frequency Cepstral Coefficients) features are extracted from the speech recordings.

The temporal structure of the MFCC features is preserved so that the CNN-LSTM model can learn patterns from the speech sequence.

---

## 🧠 Model Architecture

The project uses a hybrid CNN-LSTM architecture.

### CNN Layers
Used to learn important patterns from MFCC features.

### LSTM Layer
Used to learn sequential patterns from speech features.

### Dense Layer
Used for final classification.

### Output Layer
Contains 8 neurons representing the eight emotion classes.

---

## ⚙️ Project Workflow

1. Download RAVDESS dataset
2. Extract audio files
3. Identify emotion labels
4. Extract MFCC features
5. Encode emotion labels
6. Split data into training and testing sets
7. Build CNN-LSTM model
8. Train the model
9. Evaluate model performance
10. Generate predictions
11. Generate classification report and confusion matrix
12. Save the trained model

---

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | **66.32%** |
| Test Loss | **1.0907** |
| Model | **CNN-LSTM** |
| Features | **MFCC** |
| Emotion Classes | **8** |

---

## 💾 Saved Model

The trained model is saved as:

`emotion_recognition_model.keras`

---

## 👨‍💻 Author

**Ganesh Yadav**

CodeAlpha Machine Learning Internship Project
