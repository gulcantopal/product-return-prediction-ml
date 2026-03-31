import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # VS Code/Windows Tkinter hatasını engeller
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


DATA_PATH = "data\ecommerce_returns_10000_training_only.csv"
TARGET = "Return_Status"
RANDOM_STATE = 42

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


# 1) Veri oku
df = pd.read_csv(DATA_PATH)
if TARGET not in df.columns:
    raise ValueError(f"{TARGET} yok. Kolonlar: {df.columns.tolist()}")

# 2) Feature engineering (kolon varsa)
if "Product_Price" in df.columns and "Shipping_Cost" in df.columns:
    df["Price_to_Shipping"] = df["Product_Price"] / (df["Shipping_Cost"] + 1)

if "Product_Price" in df.columns and "Discount_Rate" in df.columns:
    df["Discounted_Price"] = df["Product_Price"] * (1 - df["Discount_Rate"])

if "Estimated_Delivery_Days" in df.columns and "Delivery_Delay" in df.columns:
    df["Delivery_Risk"] = df["Estimated_Delivery_Days"] + df["Delivery_Delay"]

if "Order_Quantity" in df.columns:
    df["Bulk_Order"] = (df["Order_Quantity"] >= 3).astype(int)

if "User_Past_Return_Rate" in df.columns:
    df["High_Return_User"] = (df["User_Past_Return_Rate"] > 0.30).astype(int)


# 3) Sınıf dağılımı grafiği
counts = df[TARGET].value_counts().sort_index()
plt.figure()
plt.bar(counts.index.astype(str), counts.values)
plt.title("Class Distribution (Return_Status)")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=200)
plt.close()
print("Sınıf dağılımı:", counts.to_dict())


# 4) Split
y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print("Train/Test:", X_train.shape, X_test.shape)


# 5) Preprocess
num_cols = X.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "bool"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)


def print_metrics(tag, y_true, y_pred, y_prob):
    print(f"\n=== {tag} TEST SONUÇLARI ===")
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_true, y_pred, zero_division=0), 4))
    print("F1 Score :", round(f1_score(y_true, y_pred, zero_division=0), 4))
    print("ROC-AUC  :", round(roc_auc_score(y_true, y_prob), 4))


# 6) Random Forest
rf_model = Pipeline(steps=[
    ("prep", preprocess),
    ("rf", RandomForestClassifier(
        n_estimators=500,
        max_depth=18,
        min_samples_leaf=3,
        min_samples_split=6,
        max_features="sqrt",
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

print("\nRF eğitiliyor...")
rf_model.fit(X_train, y_train)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
rf_pred = (rf_prob >= 0.5).astype(int)

print_metrics("RF", y_test, rf_pred, rf_prob)
print("\nClassification Report:\n", classification_report(y_test, rf_pred, zero_division=0))


# 6.1) Confusion Matrix (pudra pembe)
from matplotlib.colors import LinearSegmentedColormap
cm = confusion_matrix(y_test, rf_pred)
pudra_pembe = LinearSegmentedColormap.from_list(
    "pudra_pembe",
    ["#fff5f8", "#f7c6d9", "#e8a1c4"]
)

plt.figure()
plt.imshow(cm, cmap=pudra_pembe)
plt.title("Confusion Matrix (Random Forest)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
for (i, j), v in np.ndenumerate(cm):
    plt.text(j, i, str(v), ha="center", va="center")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "confusion_matrix_pink.png"), dpi=200)
plt.close()


# 6.2) RF ROC curve
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
plt.figure()
plt.plot(rf_fpr, rf_tpr)
plt.plot([0, 1], [0, 1])
plt.title("ROC Curve (Random Forest)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_curve_rf.png"), dpi=200)
plt.close()


# 6.3) RF PR curve
prec_curve, rec_curve, _ = precision_recall_curve(y_test, rf_prob)
ap = average_precision_score(y_test, rf_prob)
plt.figure()
plt.plot(rec_curve, prec_curve)
plt.title(f"Precision-Recall Curve (RF) (AP={ap:.4f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "pr_curve_rf.png"), dpi=200)
plt.close()


# 6.4) Feature importance Top 20
prep_fitted = rf_model.named_steps["prep"]
rf_fitted = rf_model.named_steps["rf"]

feature_names = []
feature_names.extend(num_cols)

if len(cat_cols) > 0:
    ohe = prep_fitted.named_transformers_["cat"].named_steps["onehot"]
    ohe_names = ohe.get_feature_names_out(cat_cols).tolist()
    feature_names.extend(ohe_names)

importances = rf_fitted.feature_importances_

# Güvenlik: boyutlar tutmazsa kırpmak
m = min(len(importances), len(feature_names))
importances = importances[:m]
feature_names = feature_names[:m]

topk = 20
idx = np.argsort(importances)[::-1][:topk]

plt.figure(figsize=(8, 6))
plt.barh([feature_names[i] for i in idx][::-1], importances[idx][::-1])
plt.title("Top 20 Feature Importances (RF)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "feature_importance_rf_top20.png"), dpi=200)
plt.close()


# 7) Logistic Regression (pipeline ile)
lr_model = Pipeline(steps=[
    ("prep", preprocess),
    ("scaler", StandardScaler(with_mean=False)),
    ("lr", LogisticRegression(max_iter=5000))
])

print("\nLogistic Regression eğitiliyor...")
lr_model.fit(X_train, y_train)
lr_prob = lr_model.predict_proba(X_test)[:, 1]
lr_pred = (lr_prob >= 0.5).astype(int)

print_metrics("LR", y_test, lr_pred, lr_prob)

plt.figure()
plt.hist(lr_prob[y_test == 0], bins=30, alpha=0.6, label="Not Returned (0)")
plt.hist(lr_prob[y_test == 1], bins=30, alpha=0.6, label="Returned (1)")
plt.axvline(0.5, linestyle="--")
plt.title("Logistic Regression Score Distribution")
plt.xlabel("Predicted Return Probability (score)")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "logreg_score_hist.png"), dpi=200)
plt.close()


# 8) XGBoost (opsiyonel ama kuruluysa çalışır)
xgb_prob = None
xgb_pred = None

if XGBClassifier is not None:
    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = (neg / max(pos, 1))

    xgb_model = Pipeline(steps=[
        ("prep", preprocess),
        ("xgb", XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight
        ))
    ])

    print("\nXGBoost eğitiliyor...")
    xgb_model.fit(X_train, y_train)
    xgb_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)

    print_metrics("XGB", y_test, xgb_pred, xgb_prob)
else:
    print("\nXGBoost import edilemedi (pip install xgboost).")


# 9) TOPLU GRAFİK: Recall karşılaştırma (RF vs XGB vs LR)
recalls = {
    "RandomForest": recall_score(y_test, rf_pred, zero_division=0),
    "LogisticReg": recall_score(y_test, lr_pred, zero_division=0),
}
if xgb_pred is not None:
    recalls["XGBoost"] = recall_score(y_test, xgb_pred, zero_division=0)

plt.figure(figsize=(7, 4))
plt.bar(list(recalls.keys()), list(recalls.values()))
plt.ylim(0, 1)
plt.title("Recall Comparison")
plt.xlabel("Model")
plt.ylabel("Recall")
for i, v in enumerate(recalls.values()):
    plt.text(i, v + 0.02, f"{v:.3f}", ha="center")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "recall_comparison.png"), dpi=200)
plt.close()


# 10) TOPLU GRAFİK: ROC eğrileri (RF vs XGB vs LR)
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_prob)

plt.figure(figsize=(7, 5))
plt.plot(rf_fpr, rf_tpr, label=f"RandomForest (AUC={roc_auc_score(y_test, rf_prob):.3f})")
plt.plot(lr_fpr, lr_tpr, label=f"LogisticReg (AUC={roc_auc_score(y_test, lr_prob):.3f})")

if xgb_prob is not None:
    xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_prob)
    plt.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC={roc_auc_score(y_test, xgb_prob):.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curves (All Models)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "roc_curves_all_models.png"), dpi=200)
plt.close()


print("\n✅ PNG dosyaları kaydedildi. Klasör:", os.path.abspath(OUT_DIR))
print("   - class_distribution.png")
print("   - confusion_matrix_pink.png")
print("   - roc_curve_rf.png")
print("   - pr_curve_rf.png")
print("   - logreg_score_hist.png")
print("   - feature_importance_rf_top20.png")
print("   - recall_comparison.png")
print("   - roc_curves_all_models.png")
