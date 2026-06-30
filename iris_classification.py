import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

sns.set_style("whitegrid")

df = pd.read_csv("Iris.csv")
df = df.drop(columns=["Id"])

print("First 5 rows of the dataset:")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values per column:\n", df.isnull().sum())
print("\nClass distribution:\n", df["Species"].value_counts())
print("\nSummary statistics:\n", df.describe())

pairplot = sns.pairplot(df, hue="Species", diag_kind="hist")
pairplot.fig.suptitle("Pairwise Feature Relationships by Species", y=1.02)
pairplot.savefig("eda_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 5))
numeric_df = df.drop(columns=["Species"])
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_correlation_heatmap.png", dpi=150)
plt.close()

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
features = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
for ax, feature in zip(axes.ravel(), features):
    sns.boxplot(data=df, x="Species", y=feature, ax=ax)
    ax.set_title(f"{feature} by Species")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig("eda_boxplots.png", dpi=150)
plt.close()

print("\nEDA plots saved: eda_pairplot.png, eda_correlation_heatmap.png, eda_boxplots.png")

X = df.drop(columns=["Species"])
y = df["Species"]

le = LabelEncoder()
y_encoded = le.fit_transform(y)
print("\nLabel mapping:", dict(zip(le.classes_, le.transform(le.classes_))))

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="linear"),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\nModel: {name}")
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

results_df = pd.Series(results).sort_values(ascending=False)
print("\nModel Comparison (Accuracy):\n", results_df)

plt.figure(figsize=(8, 5))
results_df.plot(kind="bar", color="steelblue")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150)
plt.close()

best_model_name = results_df.index[0]
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=le.classes_, yticklabels=le.classes_
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.close()

print(f"\nBest model: {best_model_name} with accuracy {results_df.iloc[0]:.4f}")
print("Confusion matrix saved: confusion_matrix.png")