import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "..", "dataset", "phishing_url_dataset.csv")
MODEL_DIR = BASE_DIR

LIVE_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "HasFavicon",
    "Robots",
    "IsResponsive",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "HasDescription",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSocialNet",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "Bank",
    "Pay",
    "Crypto",
    "HasCopyrightInfo",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
]

# Check if dataset exists
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

print(f"Loading dataset from {DATASET_PATH}")
df = pd.read_csv(DATASET_PATH)

target_col = "label"

missing = [c for c in LIVE_FEATURES if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in dataset: {missing}")

X = df[LIVE_FEATURES].copy()
y = df[target_col].copy()

print(f"Dataset shape: {X.shape}")
print(f"Class distribution:\n{y.value_counts()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# ── Random Forest ──────────────────────────────────────────────
print("\n=== Random Forest ===")
rf_model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print("Accuracy :", round(accuracy_score(y_test, y_pred_rf), 4))
print("Precision:", round(precision_score(y_test, y_pred_rf, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred_rf, zero_division=0), 4))
print("F1 Score :", round(f1_score(y_test, y_pred_rf, zero_division=0), 4))

joblib.dump(rf_model, os.path.join(MODEL_DIR, "phishing_live_model.pkl"))
joblib.dump(LIVE_FEATURES, os.path.join(MODEL_DIR, "feature_names.pkl"))
joblib.dump(False, os.path.join(MODEL_DIR, "uses_scaler.pkl"))

# ── Logistic Regression ─────────────────────────────────────────
print("\n=== Logistic Regression ===")
scaler_lr = StandardScaler()
X_train_scaled_lr = scaler_lr.fit_transform(X_train)
X_test_scaled_lr = scaler_lr.transform(X_test)

lr_model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
lr_model.fit(X_train_scaled_lr, y_train)
y_pred_lr = lr_model.predict(X_test_scaled_lr)
print("Accuracy :", round(accuracy_score(y_test, y_pred_lr), 4))
print("Precision:", round(precision_score(y_test, y_pred_lr, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred_lr, zero_division=0), 4))
print("F1 Score :", round(f1_score(y_test, y_pred_lr, zero_division=0), 4))

joblib.dump(lr_model, os.path.join(MODEL_DIR, "phishing_lr_model.pkl"))
joblib.dump(scaler_lr, os.path.join(MODEL_DIR, "lr_scaler.pkl"))

# ── SVM Model ────────────────────────────────────────────────
print("\n=== SVM (Support Vector Machine) ===")
# SVM also requires feature scaling
scaler_svm = StandardScaler()
X_train_svm_scaled = scaler_svm.fit_transform(X_train)
X_test_svm_scaled = scaler_svm.transform(X_test)

# Using RBF kernel (default) which works well for most cases
svm_model = SVC(kernel='rbf', random_state=42, probability=True, C=1.0, gamma='scale')
svm_model.fit(X_train_svm_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_svm_scaled)
print("Accuracy :", round(accuracy_score(y_test, y_pred_svm), 4))
print("Precision:", round(precision_score(y_test, y_pred_svm, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred_svm, zero_division=0), 4))
print("F1 Score :", round(f1_score(y_test, y_pred_svm, zero_division=0), 4))

joblib.dump(svm_model, os.path.join(MODEL_DIR, "phishing_svm_model.pkl"))
joblib.dump(scaler_svm, os.path.join(MODEL_DIR, "svm_scaler.pkl"))

print("\n✅ All models saved successfully!")
print("\nSaved files:")
print("- phishing_live_model.pkl  (Random Forest)")
print("- feature_names.pkl")
print("- uses_scaler.pkl")
print("- phishing_lr_model.pkl    (Logistic Regression)")
print("- lr_scaler.pkl")
print("- phishing_svm_model.pkl   (SVM)")
print("- svm_scaler.pkl")

# Optional: Print comparison table
print("\n" + "="*50)
print("MODEL PERFORMANCE COMPARISON")
print("="*50)
print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1 Score':<10}")
print("-"*50)
print(f"{'Random Forest':<20} {accuracy_score(y_test, y_pred_rf):<10.4f} {precision_score(y_test, y_pred_rf):<10.4f} {recall_score(y_test, y_pred_rf):<10.4f} {f1_score(y_test, y_pred_rf):<10.4f}")
print(f"{'Logistic Regression':<20} {accuracy_score(y_test, y_pred_lr):<10.4f} {precision_score(y_test, y_pred_lr):<10.4f} {recall_score(y_test, y_pred_lr):<10.4f} {f1_score(y_test, y_pred_lr):<10.4f}")
print(f"{'SVM':<20} {accuracy_score(y_test, y_pred_svm):<10.4f} {precision_score(y_test, y_pred_svm):<10.4f} {recall_score(y_test, y_pred_svm):<10.4f} {f1_score(y_test, y_pred_svm):<10.4f}")