# CIFAR-10 Image Classification: CNNs and Transfer Learning

A deep learning project exploring image classification on the CIFAR-10 dataset using custom Convolutional Neural
Networks (CNNs), hyperparameter tuning, data augmentation, and transfer learning with VGG16.

## Project Overview

This project investigates different deep learning approaches for classifying images into the 10 categories of the
CIFAR-10 dataset.

The experiments start with a custom CNN trained from scratch, followed by hyperparameter experiments and data
augmentation. Finally, transfer learning with an ImageNet-pretrained VGG16 model is implemented and fine-tuned.

The main objective is to compare these approaches and understand how architecture, optimization settings, data
augmentation, and pretrained features affect classification performance.

## Dataset

The project uses the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html).

CIFAR-10 contains 60,000 color images distributed across 10 classes:

- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

**Dataset characteristics:**

| Property          | Description |
|-------------------|-------------|
| Total images      | 60,000      |
| Training images   | 50,000      |
| Test images       | 10,000      |
| Image dimensions  | 32 × 32     |
| Channels          | 3 (RGB)     |
| Number of classes | 10          |

The original training set was divided into 45,000 training images and 5,000 validation images using a stratified split.
The official test set was kept separate for final evaluation.

## Methodology

### 1. Data Preprocessing

- Loaded CIFAR-10 using TensorFlow/Keras.
- Converted image values to `float32` and normalized pixels to the range [0, 1].
- Converted class labels into one-hot encoded vectors.
- Created a stratified training/validation split.

### 2. Baseline CNN

A custom CNN was developed and trained from scratch.

**Architecture:**

- Three convolutional layers with 32, 64, and 128 filters.
- 3 × 3 convolution kernels with ReLU activation.
- Max pooling after each convolutional layer.
- Flatten layer.
- Fully connected layer with 128 neurons.
- Dropout with a rate of 0.5.
- Softmax output layer with 10 classes.

**Training configuration:**

| Parameter               | Value  |
|-------------------------|--------|
| Optimizer               | Adam   |
| Learning rate           | 0.0003 |
| Batch size              | 64     |
| Maximum epochs          | 30     |
| Early stopping patience | 5      |

### 3. Hyperparameter Tuning

A series of experiments investigated the effects of different hyperparameters on validation performance.

The following parameters were explored:

- Learning rate: 0.001 and 0.0001
- Number of filters: different CNN filter configurations
- Kernel size: 3 × 3 and 5 × 5
- Batch size: 32, 64, and 128

The experiments used a one-factor-at-a-time comparison approach, changing one parameter relative to the baseline
configuration.

The selected configuration was subsequently retrained and evaluated on the test set.

### 4. Data Augmentation

A CNN with online data augmentation was trained using:

- Random horizontal flipping
- Random rotation
- Random translation

This experiment investigated whether applying image transformations during training could improve generalization.

### 5. Transfer Learning with VGG16

An ImageNet-pretrained VGG16 model was used as a feature extractor.

The implementation included:

- Resizing CIFAR-10 images from 32 × 32 to 96 × 96.
- Applying VGG16 preprocessing.
- Freezing the pretrained convolutional base.
- Adding a custom classification head consisting of Global Average Pooling, a Dense layer with 256 units, Dropout, and a
  10-class softmax output.
- Fine-tuning the final convolutional block (Block 5) using a lower learning rate.

This experiment evaluated whether pretrained visual features could improve classification performance.

## Results

The following table summarizes the final test-set performance recorded in the experiments.

| Model                      | Test Accuracy | Test Loss |
|----------------------------|--------------:|----------:|
| Baseline CNN               |        73.50% |    0.7995 |
| Tuned CNN                  |        75.30% |    0.7750 |
| CNN with Data Augmentation |        67.91% |    0.9422 |
| VGG16 with Fine-Tuning     |    **83.28%** |    1.3393 |

### Key Findings

- Hyperparameter tuning improved the custom CNN's test accuracy from 73.50% to 75.30%.
- The tested data augmentation configuration achieved lower accuracy than the baseline CNN.
- VGG16 achieved the highest test accuracy at 83.28%.
- VGG16 also produced the highest test loss, indicating that accuracy alone does not fully describe the quality of its
  predicted probabilities.
- The fine-tuning experiment showed unstable validation loss, highlighting the importance of checkpoint selection and
  monitoring both validation accuracy and loss.

These results represent a single experimental run and should not be interpreted as a guarantee that the same
configurations will perform identically in other environments.

## Model Evaluation

The tuned CNN was further evaluated using:

- Classification report (precision, recall, and F1-score)
- Confusion matrix
- Correct and incorrect prediction examples
- Model accuracy and loss comparisons

The tuned CNN correctly classified 7,530 out of 10,000 test images.

The class-level results showed stronger performance on categories such as automobiles, ships, and trucks, while cats and
birds were more challenging.

## Technologies Used

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Repository Structure

```text
cifar10-image-classification/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── notebooks/
│   └── CIFAR10_CNN_Assignment_Final.ipynb
│
└── reports/
    └── CIFAR10_CNN_Project_Report.docx
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/aliebrahiminiya01/cifar10-image-classification.git
cd cifar10-image-classification
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the notebook

```bash
jupyter notebook
```

Open `notebooks/CIFAR10_CNN_Assignment_Final.ipynb` and execute the cells from top to bottom.

The CIFAR-10 dataset is loaded through TensorFlow/Keras and downloaded automatically when it is not already available
locally.

**Note:** Training time depends on the available hardware. Running all experiments, especially VGG16 training and
fine-tuning, may require a considerable amount of time.

## Limitations and Future Improvements

Potential directions for further experimentation include:

- Exploring deeper or more specialized CNN architectures.
- Testing stronger and more carefully tuned augmentation strategies.
- Repeating experiments with multiple random seeds.
- Investigating learning-rate scheduling and additional regularization.
- Comparing alternative pretrained architectures.
- Examining probability calibration and class-specific errors.

## Author

**Ali EbrahimiNiya**

Deep Learning Course — 14051  
Urmia University

---

*This project was developed as part of a Deep Learning course assignment.*