import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm
import os

# === CONFIG ===
PCA_FEATURES_PATH = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\features_pca.pkl"
RESULTS_CSV = r"C:\Users\Vasanth Kumar\Desktop\snake_ml_project\baseline_results.csv"

# === Load features ===
print("📦 Loading PCA features...")
data = joblib.load(PCA_FEATURES_PATH)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]
X_test, y_test = data["X_test"], data["y_test"]

print(f"✅ Loaded PCA features → Train:{X_train.shape}, Val:{X_val.shape}, Test:{X_test.shape}")

# Combine train+val for final model training later
X_full_train = np.vstack([X_train, X_val])
y_full_train = np.concatenate([y_train, y_val])

# === Define models ===
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, n_jobs=-1),
    "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=20, n_jobs=-1, random_state=42),
    "SVM": SVC(kernel='rbf', C=3, gamma='scale'),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=5, random_state=42)
}

results = []

# === Train and evaluate each model ===
for name, model in tqdm(models.items(), desc="Training models"):
    print(f"\n🚀 Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    acc = accuracy_score(y_val, preds)
    print(f"✅ {name} Accuracy (Val): {acc:.4f}")
    print(classification_report(y_val, preds))

    results.append({"Model": name, "Val_Accuracy": acc})

# === Pick best model & retrain on full train set ===
results_df = pd.DataFrame(results).sort_values("Val_Accuracy", ascending=False)
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print(f"\n🏆 Best model: {best_model_name} → retraining on full training data...")
best_model.fit(X_full_train, y_full_train)

# === Evaluate on test set ===
test_preds = best_model.predict(X_test)
test_acc = accuracy_score(y_test, test_preds)
print(f"🎯 Final Test Accuracy ({best_model_name}): {test_acc:.4f}")
print(classification_report(y_test, test_preds))
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds))

# === Save results ===
results_df["Best_Model"] = best_model_name
results_df["Test_Accuracy"] = test_acc
results_df.to_csv(RESULTS_CSV, index=False)
print(f"\n💾 Results saved → {RESULTS_CSV}")
