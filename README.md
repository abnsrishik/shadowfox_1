# Task 1: Image Tagging with a CNN

This beginner-level project trains a simple image classification model for image tagging. It uses TensorFlow/Keras and the CIFAR-10 dataset to recognize common object classes such as cat, dog, car, airplane, bird, ship, truck, and horse.

## Objective

Build a practical image-tagging system that can categorize an input image into elementary classes using a straightforward machine learning model.

## Classes

The model is trained on the CIFAR-10 classes:

- airplane
- automobile, displayed as car in prediction output
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

## Project Structure

```text
.
├── train.py              # Trains and evaluates the CNN model
├── predict.py            # Tags a new image using the trained model
├── requirements.txt      # Python dependencies
├── PROJECT_REPORT.md     # Short internship-ready project report
├── .gitignore            # Files and folders ignored by Git
└── README.md             # Project instructions
```

Generated files after training:

```text
models/image_tagger.keras
models/labels.json
outputs/training_history.png
outputs/confusion_matrix.png
```

This project has already been trained for 5 epochs. The trained model reached:

- Test loss: 1.0830
- Test accuracy: 62.09%

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train.py
```

The script downloads CIFAR-10 automatically, trains the CNN, evaluates it on test data, and saves the model and output graphs.

For a quicker test run:

```bash
python train.py --epochs 2
```

## Tag a New Image

After training, run:

```bash
python predict.py path\to\your_image.jpg
```

Example output:

```text
Predicted tags:
- cat: 82.45%
- dog: 10.11%
- deer: 3.90%
```

## Model Summary

The project uses a Convolutional Neural Network with:

- Data augmentation
- Convolution layers
- Batch normalization
- Max pooling
- Dropout
- Dense classification layers

This is suitable for a beginner project because the model is small, understandable, and trains on a standard dataset.

## Upload to GitHub

From this project folder, run:

```bash
git init
git add .
git commit -m "Add Task 1 image tagging project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY` with your GitHub details.

## Notes

The trained model and output graphs are included because they are small enough for this beginner submission. The downloaded dataset cache and local dependency folders are ignored by Git.
