# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

# ─────────────────────────────────────────
# Step 2: Load Dataset
# ─────────────────────────────────────────
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = pd.Series(iris.target)

print("✅ Dataset loaded!")
print(f"   Total samples : {len(X)}")
print(f"   Features      : {list(X.columns)}")
print(f"   Classes       : {list(iris.target_names)}\n")

# ─────────────────────────────────────────
# Step 3: Split into Train & Test
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"✅ Data split done!")
print(f"   Training samples : {len(X_train)}")
print(f"   Testing samples  : {len(X_test)}\n")

# ─────────────────────────────────────────
# Step 4: Train the Model
# ─────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("✅ Model trained successfully!\n")

# ─────────────────────────────────────────
# Step 5: Test the Model
# ─────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"✅ Model Accuracy: {accuracy * 100:.2f}%\n")

# ─────────────────────────────────────────
# Step 6: Confusion Matrix
# ─────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=iris.target_names,
            yticklabels=iris.target_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

print("✅ Confusion matrix saved as confusion_matrix.png")

# ─────────────────────────────────────────
# Step 7: ROC Curve
# ─────────────────────────────────────────
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
y_prob = model.predict_proba(X_test)

plt.figure(figsize=(7, 5))
colors = ['blue', 'green', 'red']

for i, color in enumerate(colors):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color,
             label=f'{iris.target_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')
plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('roc_curve.png')
plt.close()

print("✅ ROC curve saved as roc_curve.png")
print("\n🎉 All done! Your model is complete.")