# Cats vs Dogs Image Classification (ResNet-18 Features + Logistic Regression from Scratch)

Binary image classification pipeline combining **transfer learning** (pretrained **ResNet-18** feature extraction) with **Logistic Regression implemented from scratch in NumPy** using mini-batch gradient descent and L2 regularization.

---

## Project Highlights & Results

- **Dataset:** [Cat and Dog (Kaggle — `tongpython/cat-and-dog`)](https://www.kaggle.com/datasets/tongpython/cat-and-dog) — 10,028 total images (8,005 training pool: 4,000 cats, 4,005 dogs; 1,600 balanced test images: 800 cats, 800 dogs).
- **Feature Extraction:** Pretrained PyTorch **ResNet-18** (`IMAGENET1K_V1` weights, classification head removed) converting `224x224` RGB images into **512-dimensional** feature vectors.
- **Classifier:** Custom `LogisticRegressionScratch` class in NumPy (binary cross-entropy loss, mini-batch gradient descent, L2 regularization).
- **Held-Out Test Accuracy (1,600 images):** **99.06%** (`0.9906`), outperforming the `scikit-learn` `LogisticRegression` baseline (**97.94%**) on the same engineered features.

### Evaluation Summary

| Metric | Value |
| :--- | :--- |
| **Train Accuracy** (6,404 images) | `99.36%` (`0.9936`) |
| **Validation Accuracy** (1,601 images) | `98.44%` (`0.9844`) |
| **Test Accuracy — From-Scratch Model** (1,600 images) | **`99.06%`** (`0.9906`) |
| **Test ROC-AUC** | **`0.9991`** |
| **Test Accuracy — `sklearn` Baseline** (1,600 images) | `97.94%` (`0.9794`) |

#### Test Set Confusion Matrix (1,600 Images)

- **True Negatives (Cat -> Cat):** `790`
- **False Positives (Cat -> Dog):** `10`
- **False Negatives (Dog -> Cat):** `5`
- **True Positives (Dog -> Dog):** `795`
- **F1-Score:** `0.9906` (Cat) / `0.9907` (Dog)

---

## Pipeline & Architecture

1. **Dataset Acquisition:** Downloads `tongpython/cat-and-dog` via `kagglehub` and separates `training_set` and `test_set` images.
2. **Transfer Learning Feature Extraction:** Resizes (`256`) and center-crops (`224x224`) images, applies ImageNet normalization, and passes them through frozen ResNet-18 (`backbone.fc = nn.Identity()`) to produce 512-D embeddings.
3. **Train / Validation Split & Scaling:** Performs a stratified 80/20 split on the training pool (`random_state=42`) and standardizes features with `StandardScaler` fit strictly on the training set.
4. **From-Scratch Training:** Trains `LogisticRegressionScratch` for `100` epochs (`batch_size=128`, `lr=0.01`, `L2_LAMBDA=5.0`).
5. **Diagnostics & Comparison:** Generates training/validation loss & accuracy curves, test confusion matrix, ROC curve, sample prediction grid, and a sanity-check benchmark against `sklearn.linear_model.LogisticRegression`.

---

## Contents

- `notebook54ed730708.ipynb` — Complete runnable notebook with feature extraction, NumPy implementation, visualizations, and evaluation metrics.
- `Presentation.pptx` — Project presentation slides.
- `(183) Assignment # 1.docx` — Assignment report/documentation.

---

## How to Run

1. Open `notebook54ed730708.ipynb` in Kaggle or Jupyter with Python 3, PyTorch, `torchvision`, `numpy`, `scikit-learn`, `matplotlib`, `Pillow`, and `kagglehub` installed.
2. Ensure internet access is enabled (required by `kagglehub` and pretrained ResNet-18 weights download).
3. Run all cells sequentially. Using a GPU (e.g., T4) significantly speeds up the ResNet-18 feature extraction step.
