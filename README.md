# CodeAlpha_IrisFlowerClassification

## CodeAlpha Data Science Internship — Task 1

### 📌 Objective
Classify Iris flowers (Setosa, Versicolor, Virginica) into their correct species using their sepal and petal measurements.

### 📊 Dataset
`Iris.csv` — 150 samples, 4 numeric features (SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm) and 1 target column (Species). No missing values.

### 🔧 Workflow
1. **Data Loading & Exploration** — checked shape, class balance, summary statistics.
2. **EDA** — pairplot, correlation heatmap, and boxplots to understand feature separability between species.
3. **Preprocessing** — label encoding for the target, train/test split (80/20, stratified), feature scaling with `StandardScaler`.
4. **Model Training** — compared 5 classifiers:
   - Logistic Regression
   - K-Nearest Neighbors
   - Decision Tree
   - Random Forest
   - Support Vector Machine (SVM)
5. **Evaluation** — accuracy, precision, recall, F1-score, and confusion matrix for the best-performing model.

### ✅ Results
| Model | Accuracy |
|---|---|
| **SVM** | **1.00** |
| Logistic Regression | 0.93 |
| K-Nearest Neighbors | 0.93 |
| Decision Tree | 0.90 |
| Random Forest | 0.90 |

The SVM (linear kernel) achieved perfect accuracy on the held-out test set, confirming that the Iris classes are well-separated by petal/sepal measurements (especially petal length/width).

### 📁 Files
- `iris_classification.py` — main script (data loading, EDA, training, evaluation)
- `Iris.csv` — dataset
- `eda_pairplot.png`, `eda_correlation_heatmap.png`, `eda_boxplots.png` — EDA visualizations
- `model_comparison.png` — bar chart comparing model accuracies
- `confusion_matrix.png` — confusion matrix for the best model

### ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python iris_classification.py
```

### 🛠 Tools Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

---
*Submitted as part of the CodeAlpha Data Science Internship.*
