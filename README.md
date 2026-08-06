# 10-Class Animal Classification Model (CNN)

> A robust Convolutional Neural Network (CNN) built with TensorFlow/Keras designed to classify images of animals into 10 distinct categories.

**[Watch the Project Demo on LinkedIn](https://www.linkedin.com/posts/muhammad-safian-46a82b360_animal-classification-model-using-cnn-i-activity-7366728278633635840-DZ1g?utm_source=share&utm_medium=member_desktop&rcm=ACoAAFnSztIBAhMN76QyZl_7UWDbTtVFcdsVvTY)**

---

## Project Overview

Image classification is a fundamental problem in computer vision. In this project, a custom deep learning model is trained to recognize and categorize animals from raw images. The model was trained from scratch using a multi-layer Convolutional Neural Network architecture, demonstrating strong capabilities in feature extraction and pattern recognition.

## Key Features

- **Architecture:** Custom multi-layer CNN (Convolutional & Max Pooling layers followed by Dense layers with Dropout for regularization).
- **Dataset:** Trained on the comprehensive [Animals-10 Dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10) from Kaggle, containing over 26,000 images across 10 animal classes.
- **High Accuracy:** Achieved an impressive **~91.89% Test Accuracy** on unseen data.
- **Image Processing:** Utilizes `ImageDataGenerator` for efficient loading, scaling (150x150), and normalization of images in batches.
- **Framework:** Built entirely using Python, TensorFlow 2.x, and Keras.

## Repository Contents

- `Animal_classification_model_CNN.ipynb`: The primary notebook for training the model. It includes downloading the dataset via the Kaggle API, setting up data generators, building the sequential CNN architecture, training for 30 epochs, and evaluating the final performance.
- `Test-Animal-Model.ipynb`: A separate notebook containing the code to load the saved `.keras` model and run predictions/inferences on new test images.

## Model Architecture Details

- **Input Shape:** `(150, 150, 3)` (RGB Images)
- **Conv Block 1:** 32 filters (3x3), ReLU, MaxPool (2x2)
- **Conv Block 2:** 64 filters (3x3), ReLU, MaxPool (2x2)
- **Conv Block 3:** 128 filters (3x3), ReLU, MaxPool (2x2)
- **Fully Connected:** Flatten -> Dense(128), ReLU -> Dropout(0.5) -> Dense(10), Softmax
- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy

## How to Use (Inference)

If you have downloaded the trained model (`animal_classifier.keras`), you can test it on your own images:

```python
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# Load the trained model
model = tf.keras.models.load_model('animal_classifier.keras')

# Load and preprocess the target image
img_path = 'path/to/your/animal_image.jpg'
img = image.load_img(img_path, target_size=(150, 150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0

# Predict
predictions = model.predict(img_array)
predicted_class_index = np.argmax(predictions)

print(f"Predicted Class Index: {predicted_class_index}")
```

## Author
Muhammad Safian
