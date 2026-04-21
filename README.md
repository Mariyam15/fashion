# fashion

A Convolutional Neural Network (CNN) implemented in PyTorch to classify images from the Fashion-MNIST dataset.
The project uses a TinyVGG-style architecture and includes training visualization, evaluation metrics, and feature map analysis.

---

## Project Info

* Repository: `fashion`
* Main file: `fashion_classifier.py`
* Framework: PyTorch
* Dataset: FashionMNIST

---

## Features

* TinyVGG-style CNN architecture
* Multi-class image classification (10 classes)
* Training loss and accuracy tracking
* Confusion matrix for evaluation
* Feature map visualization from convolution layers

---

## Tech Stack

* Python
* PyTorch
* Torchvision
* NumPy
* Matplotlib
* Scikit-learn

---

## How to Run

### Install dependencies

```bash
pip install torch torchvision matplotlib numpy scikit-learn
```

### Run the project

```bash
python fashion_classifier.py
```

---

## Model Architecture

Input (1×28×28)
→ Conv Block 1 (Conv → ReLU → Conv → ReLU → MaxPool)
→ Conv Block 2 (Conv → ReLU → Conv → ReLU → MaxPool)
→ Flatten
→ Fully Connected Layer (128)
→ Output Layer (10 classes)

---

## Output

* Training logs per epoch (loss and accuracy)
* Loss and accuracy graphs
* Confusion matrix visualization
* Feature maps from convolution layers

---

## Evaluation

* Accuracy
* Confusion Matrix
* Training curves (loss and accuracy)

---

## Limitations

* No model saving/loading
* No hyperparameter tuning
* CPU-based training by default

---

## Future Improvements

* Add GPU support
* Implement model saving
* Use advanced optimizers (e.g., Adam)
* Add data augmentation

---

## License

Free for educational use.

---

## Author

MARIYAM FATIMA
https://github.com/Mariyam15/fashion/

---
