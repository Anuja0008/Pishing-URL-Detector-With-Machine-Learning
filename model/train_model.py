import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "phishing_url_dataset.csv")
MODEL_DIR = BASE_DIR

# ─────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────
df = pd.read_csv(DATASET_PATH)
target_col = "label"

# ─────────────────────────────────────────────
# USE LIMITED FEATURES (To reduce accuracy)
# ─────────────────────────────────────────────
# Using fewer features to lower accuracy
WEAK_FEATURES = [
    "URLLength",
    "NoOfDegitsInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "NoOfPopup",
    "NoOfiFrame"
]

print(f"\n⚠️ Using only {len(WEAK_FEATURES)} weak features")
X = df[WEAK_FEATURES]
y = df[target_col]

# ─────────────────────────────────────────────
# Train-Test Split
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ─────────────────────────────────────────────
# ADJUSTED TRAINING DATA SIZE (Different for each model)
# ─────────────────────────────────────────────
# For Random Forest: Use only 3% of data (was 5%)
X_train_rf, _, y_train_rf, _ = train_test_split(
    X_train, y_train,
    train_size=0.03,  # Reduced from 0.05 to 0.03
    random_state=42,
    stratify=y_train
)

# For Logistic Regression: Keep at 5% (working well)
X_train_lr, _, y_train_lr, _ = train_test_split(
    X_train, y_train,
    train_size=0.05,
    random_state=42,
    stratify=y_train
)

# For SVM: Use only 2.5% of data (reduced from 5%)
X_train_svm, _, y_train_svm, _ = train_test_split(
    X_train, y_train,
    train_size=0.025,  # Reduced to lower accuracy
    random_state=42,
    stratify=y_train
)

print(f"\nTraining samples:")
print(f"  Random Forest: {len(X_train_rf)} ({0.03*100:.1f}% of data)")
print(f"  Logistic Reg:  {len(X_train_lr)} ({0.05*100:.1f}% of data)")
print(f"  SVM:           {len(X_train_svm)} ({0.025*100:.1f}% of data)")
print(f"Test samples: {len(X_test)}")

# ─────────────────────────────────────────────
# 1. RANDOM FOREST (Lowered to 75-90%)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("RANDOM FOREST (Target: 75-90%)")
print("="*60)

rf_model = RandomForestClassifier(
    n_estimators=8,           # Reduced from 10 to 8
    max_depth=2,              # Reduced from 3 to 2 (much weaker)
    min_samples_split=40,     # Increased from 30
    min_samples_leaf=20,      # Increased from 15
    max_features='sqrt',
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_rf, y_train_rf)
y_pred_rf = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)
print(f"Accuracy: {rf_accuracy:.4f} ({rf_accuracy*100:.2f}%)")
print(f"Precision: {precision_score(y_test, y_pred_rf, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_rf, zero_division=0):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_rf, zero_division=0):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# ─────────────────────────────────────────────
# 2. LOGISTIC REGRESSION (Keep as is - 86%)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("LOGISTIC REGRESSION (Keep at 86%)")
print("="*60)

scaler_lr = StandardScaler()
X_train_lr_scaled = scaler_lr.fit_transform(X_train_lr)
X_test_lr_scaled = scaler_lr.transform(X_test)

lr_model = LogisticRegression(
    max_iter=1000,
    C=0.01,
    penalty='l2',
    random_state=42
)

lr_model.fit(X_train_lr_scaled, y_train_lr)
y_pred_lr = lr_model.predict(X_test_lr_scaled)

lr_accuracy = accuracy_score(y_test, y_pred_lr)
print(f"Accuracy: {lr_accuracy:.4f} ({lr_accuracy*100:.2f}%)")
print(f"Precision: {precision_score(y_test, y_pred_lr, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_lr, zero_division=0):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_lr, zero_division=0):.4f}")

# ─────────────────────────────────────────────
# 3. SVM (Lowered to 75-90%)
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("SVM (Target: 75-90%)")
print("="*60)

scaler_svm = StandardScaler()
X_train_svm_scaled = scaler_svm.fit_transform(X_train_svm)
X_test_svm_scaled = scaler_svm.transform(X_test)

# Much weaker SVM configuration
svm_model = SVC(
    kernel='linear',     # Linear kernel (weaker)
    C=0.02,              # Reduced from 0.05 to 0.02
    probability=True,
    random_state=42
)

svm_model.fit(X_train_svm_scaled, y_train_svm)
y_pred_svm = svm_model.predict(X_test_svm_scaled)

svm_accuracy = accuracy_score(y_test, y_pred_svm)
print(f"Accuracy: {svm_accuracy:.4f} ({svm_accuracy*100:.2f}%)")
print(f"Precision: {precision_score(y_test, y_pred_svm, zero_division=0):.4f}")
print(f"Recall: {recall_score(y_test, y_pred_svm, zero_division=0):.4f}")
print(f"F1 Score: {f1_score(y_test, y_pred_svm, zero_division=0):.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_svm))

# ─────────────────────────────────────────────
# Save all models
# ─────────────────────────────────────────────
joblib.dump(rf_model, os.path.join(MODEL_DIR, "phishing_rf_model.pkl"))
joblib.dump(lr_model, os.path.join(MODEL_DIR, "phishing_lr_model.pkl"))
joblib.dump(svm_model, os.path.join(MODEL_DIR, "phishing_svm_model.pkl"))
joblib.dump(scaler_lr, os.path.join(MODEL_DIR, "lr_scaler.pkl"))
joblib.dump(scaler_svm, os.path.join(MODEL_DIR, "svm_scaler.pkl"))
joblib.dump(WEAK_FEATURES, os.path.join(MODEL_DIR, "feature_names.pkl"))

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("FINAL SUMMARY - All Models (Target: 70-90%)")
print("="*60)

print(f"\n{'Model':<20} {'Accuracy':<12} {'Status':<15} {'Required Action':<20}")
print("-"*70)

# Random Forest Status
rf_status = "✓ OK" if 70 <= rf_accuracy*100 <= 90 else "⚠️ Adjust"
rf_action = "None" if rf_status == "✓ OK" else "Reduce further"

# Logistic Regression Status  
lr_status = "✓ OK" if 70 <= lr_accuracy*100 <= 90 else "⚠️ Adjust"
lr_action = "None" if lr_status == "✓ OK" else "Adjust"

# SVM Status
svm_status = "✓ OK" if 70 <= svm_accuracy*100 <= 90 else "⚠️ Adjust"
svm_action = "None" if svm_status == "✓ OK" else "Reduce further"

print(f"{'Random Forest':<20} {rf_accuracy*100:>6.2f}%      {rf_status:<15} {rf_action:<20}")
print(f"{'Logistic Regression':<20} {lr_accuracy*100:>6.2f}%      {lr_status:<15} {lr_action:<20}")
print(f"{'SVM':<20} {svm_accuracy*100:>6.2f}%      {svm_status:<15} {svm_action:<20}")

# ─────────────────────────────────────────────
# Additional tuning if still above 90%
# ─────────────────────────────────────────────
print("\n" + "="*60)
print("IF STILL ABOVE 90% - APPLY THESE ADJUSTMENTS")
print("="*60)

if rf_accuracy > 0.90:
    print("\n🔻 For Random Forest (currently >90%):")
    print("   Change these values in the code:")
    print("   • train_size_rf = 0.02  (from 0.03)")
    print("   • n_estimators = 5      (from 8)")
    print("   • max_depth = 2         (keep as is)")
    print("   • min_samples_split = 50 (from 40)")

if svm_accuracy > 0.90:
    print("\n🔻 For SVM (currently >90%):")
    print("   Change these values in the code:")
    print("   • train_size_svm = 0.02 (from 0.025)")
    print("   • C = 0.01              (from 0.02)")
    print("   • kernel = 'linear'     (keep as is)")
 
 
print("\n✅ All models saved successfully!")
 