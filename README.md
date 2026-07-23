# Assignment 4 — Breast Cancer Wisconsin Diagnostic: KNN Classification

## Objective
Develop a K-Nearest Neighbors (KNN) classification model to predict whether a breast tumor is **Malignant (M)** or **Benign (B)** based on diagnostic measurements, in order to support a healthcare organization's screening/diagnostic workflow.

## Dataset
- **Name:** Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source:** [Kaggle — uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)
- **Records:** 569 samples, 30 numerical diagnostic features (mean, standard error, and "worst" values of 10 cell nucleus characteristics) plus an `id` column and target column `diagnosis`.
- The raw dataset is **not included in this repository** — download `data.csv` from the Kaggle link above and place it in the project root before running the notebook.

## Libraries Used
- `pandas`, `numpy` — data loading and manipulation
- `matplotlib`, `seaborn` — visualization (confusion matrix heatmap, accuracy-vs-K plot)
- `scikit-learn` — preprocessing (`StandardScaler`, `LabelEncoder`), train/test split, `KNeighborsClassifier`, and evaluation metrics

## Methodology
1. **Data Understanding** — Loaded the dataset with Pandas, inspected the first five records, identified numerical features and the target variable (`diagnosis`), and reviewed dataset info and summary statistics.
2. **Data Preprocessing**
   - Checked for missing values (the `Unnamed: 32` column was entirely empty).
   - Dropped unnecessary columns: `id` (non-predictive identifier) and `Unnamed: 32` (empty).
   - Encoded the target variable with `LabelEncoder` (Benign = 0, Malignant = 1).
   - Standardized all feature values with `StandardScaler` (zero mean, unit variance) — essential for a distance-based algorithm like KNN.
   - Split the data into 80% training / 20% testing using a stratified split to preserve class balance.
3. **Model Development** — Trained a `KNeighborsClassifier` with **K = 5** on the scaled training data and predicted labels on the test set.
4. **Model Evaluation** — Evaluated the model using accuracy, precision, recall, F1-score, and a confusion matrix. Also swept K from 1–20 to observe how model accuracy changes with the number of neighbors.

## Results
| Metric | Score |
|---|---|
| Accuracy | 0.9561 |
| Precision | 0.9744 |
| Recall | 0.9048 |
| F1-Score | 0.9383 |

**Confusion Matrix**

|  | Predicted Benign | Predicted Malignant |
|---|---|---|
| **Actual Benign** | 71 | 1 |
| **Actual Malignant** | 4 | 38 |

**Observations:**
1. The KNN model (K = 5) achieves 95.6% accuracy, with 97.4% precision and 90.5% recall on the malignant class, showing the 30 diagnostic features separate malignant and benign tumors well once standardized.
2. Of 42 actual malignant cases, 4 were misclassified as benign (false negatives) vs. only 1 benign case misclassified as malignant — in a clinical context, recall on the malignant class is the more important metric since a missed malignancy is costlier than a false alarm.
3. A sweep of K from 1–20 shows K = 5 already achieves the best accuracy in that range, with performance fairly stable nearby — very small K is more sensitive to noise, while very large K risks oversmoothing the decision boundary.

## Conclusion
The K-Nearest Neighbors classifier, trained on standardized features from the Breast Cancer Wisconsin Diagnostic dataset, accurately distinguishes malignant from benign tumors, achieving 95.6% accuracy, 97.4% precision, 90.5% recall, and a 93.8% F1-score at K = 5. Feature scaling proved essential: since KNN classifies points based on Euclidean distance, unscaled features (e.g., area in the hundreds vs. smoothness near zero) would let larger-magnitude features dominate the distance calculation and bias predictions, so standardizing all features to a common scale was a necessary preprocessing step. A key limitation of KNN is its computational cost at prediction time — because it stores the entire training set and computes distances to every point for each new prediction, it scales poorly to large datasets and high-dimensional feature spaces, and it is also sensitive to irrelevant or noisy features. Overall, this experiment shows KNN is a simple yet effective baseline for medical diagnostic classification tasks when paired with proper preprocessing.

## Repository Structure
```
.
├── Assignment-4.ipynb   # Full analysis notebook (Tasks 1–5)
├── README.md            # This file
├── confusion_matrix.png # Saved confusion matrix visualization
└── accuracy_vs_k.png    # Saved accuracy-vs-K plot
```

> **Note:** `data.csv` is intentionally excluded from this repository per the assignment instructions. Download it from the [Kaggle dataset page](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data) and place it alongside the notebook before running.
