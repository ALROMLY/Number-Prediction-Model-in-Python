# Number Prediction Model in Python

A desktop application that recognizes a handwritten digit (0-9) from an uploaded image. The program uses a TensorFlow/Keras convolutional neural network trained on MNIST and provides a Tkinter graphical interface for selecting and predicting images.

## Features

- Loads a previously trained `digit_model.keras` model or trains a new CNN when it is absent
- Downloads MNIST through Keras when `mnist.npz` is not available locally
- Converts a photo into a centered, 28x28 MNIST-style image
- Applies inversion, lighting correction, thresholding, stroke enhancement, and centering
- Displays both the predicted digit and confidence percentage
- Supports JPG, JPEG, PNG, and BMP image files

## Prerequisites

- Python 3
- A desktop environment that supports Tkinter
- Internet access during the first MNIST download if no local dataset or model is available

The application uses:

- TensorFlow/Keras
- OpenCV
- NumPy
- Pillow
- Tkinter

## Setup

Clone the repository and enter it:

```bash
git clone https://github.com/ALROMLY/Number-Prediction-Model-in-Python.git
cd Number-Prediction-Model-in-Python
```

Install the third-party packages:

```bash
python -m pip install tensorflow opencv-python numpy pillow
```

Tkinter is provided by the Python environment on many platforms, but it may require installing a separate operating-system package if `import tkinter` is unavailable.

## Usage

Run the application from the repository directory:

```bash
python num_pre.py
```

1. Wait for the model status to indicate that it is ready.
2. Select **Browse Image** and choose a JPG, JPEG, PNG, or BMP file.
3. Select **Predict Digit**.
4. Read the predicted digit and confidence, along with a 28x28 preview of the processed image.

## Model and Image Processing

The CNN uses data augmentation and convolutional, pooling, dropout, and dense layers. It is trained for 6 epochs with a batch size of 128.

On startup, the application:

- Loads `digit_model.keras` from the repository directory when it exists
- Retrains and creates that file when no usable model exists
- Loads `mnist.npz` from the repository directory when present
- Falls back to `tf.keras.datasets.mnist.load_data()`

The image pipeline crops the configured region of interest, downsizes oversized images, normalizes light and dark backgrounds, extracts the main connected digit strokes, resizes them to 20x20, and centers them on a 28x28 canvas.

## Example Output

```text
Predicted Digit: 7
Confidence: 98.42%
```

Confidence below 60% produces an additional prompt to try a clearer photo.

## Limitations

- The model recognizes a single handwritten digit rather than multiple digits or full text
- Predictions depend on image contrast, crop position, and similarity to MNIST handwriting
- The default region of interest covers only a fraction of the uploaded photo
- Training can require significant memory and processing time if no cached model exists
- Internet access or a preexisting model/dataset is needed to avoid downloading MNIST

## Project Structure

```text
.
├── num_pre.py  # GUI, preprocessing, training, and prediction
└── README.md
```
