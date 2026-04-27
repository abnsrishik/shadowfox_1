# Project Report: Image Tagging Using Machine Learning

## Problem Statement

The task is to develop a practical image-tagging solution by training a straightforward machine learning model. The system should classify images into elementary categories such as cat, dog, car, ship, truck, and other common objects.

## Tools and Libraries Used

- Python
- TensorFlow/Keras
- NumPy
- Matplotlib
- Pillow

## Dataset

This project uses the CIFAR-10 dataset, which contains 60,000 small color images divided into 10 classes. The dataset is suitable for a beginner image classification task because it is easy to load through TensorFlow and includes everyday object categories.

The 10 classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck. In the prediction script, the automobile class is displayed as car for easier understanding.

## Methodology

1. Load the CIFAR-10 dataset using TensorFlow.
2. Normalize image pixel values from 0-255 to 0-1.
3. Build a Convolutional Neural Network.
4. Train the model using the training images.
5. Validate the model during training.
6. Evaluate the trained model on the test dataset.
7. Save the trained model and class labels.
8. Use the saved model to predict tags for new images.

## Model Architecture

The model is a Convolutional Neural Network containing:

- Data augmentation layers
- Convolution layers for feature extraction
- Batch normalization for stable training
- Max pooling for reducing image dimensions
- Dropout to reduce overfitting
- Dense layers for final classification

## Output

After training, the project generates:

- A saved model file: `models/image_tagger.keras`
- A label file: `models/labels.json`
- A training graph: `outputs/training_history.png`
- A confusion matrix: `outputs/confusion_matrix.png`

The prediction script prints the most likely tags for a provided image along with confidence scores.

## Training Result

The model was trained for 5 epochs with a batch size of 128. On the CIFAR-10 test dataset, it achieved:

- Test loss: 1.0830
- Test accuracy: 62.09%

## Conclusion

This project demonstrates a practical and accessible image-tagging system using a beginner-friendly CNN model. It shows how machine learning can classify real images into useful categories and provides a foundation for more advanced image classification applications.

## Future Improvements

- Train for more epochs to improve accuracy.
- Use a larger image dataset.
- Apply transfer learning with a pretrained model such as MobileNet or ResNet.
- Build a simple web interface for uploading and tagging images.
