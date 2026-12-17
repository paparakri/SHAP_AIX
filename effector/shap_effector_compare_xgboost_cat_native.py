import re
import shap
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

adult = fetch_ucirepo(id=2)
X = pd.DataFrame(adult.data.features)
y = adult.data.targets.squeeze()
y_cleaned = y.str.strip().str.replace('.', '', regex=False)
y_encoded = np.where(y_cleaned == '>50K', 1, 0)

categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()

# Cast categoricals to pandas CategoricalDtype
for col in categorical_columns:
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42, stratify=y)

# Cast again after split to ensure .cat.codes works
for col in categorical_columns:
    X_train[col] = X_train[col].astype('category')
    X_test[col] = X_test[col].astype('category')

# ==============================
# Training XGBoost
bst_start = time.time()
bst_model = XGBClassifier(
    objective='binary:logistic',
    n_estimators=500,
    max_depth=8,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric='logloss',
    enable_categorical=True
)
bst_model.fit(X_train, y_train)

bst_time = time.time() - bst_start
bst_pred = bst_model.predict(X_test)
bst_accuracy = accuracy_score(y_test, bst_pred)

print(f"XGBoost Training time: {bst_time:.2f} seconds")
print(f"XGBoost Test accuracy: {bst_accuracy:.4f}")

# ==============================
# SHAP
n_explain = 2000  # reduce if needed for speed
X_explain = X_test.iloc[:n_explain].copy()

# Convert categoricals to codes for SHAP
for col in categorical_columns:
    X_explain[col] = X_explain[col].cat.codes

xgb_explainer = shap.TreeExplainer(bst_model, feature_perturbation="tree_path_dependent")
xgb_explanation = xgb_explainer(X_explain)
shap_values = xgb_explanation.values

# SHAP summary
shap.plots.beeswarm(xgb_explanation)

# ==============================
# 3. Choose two test samples with the same prediction but different reasons
print(f"Predictions: {bst_pred}")

over50k = [i for i in range(len(bst_pred)) if bst_pred[i] == 1]
under50k = [i for i in range(len(bst_pred)) if bst_pred[i] == 0]

plt.figure(figsize=(10, 8))
for i, idx in enumerate([over50k[10], over50k[20]]):
    plt.subplot(2, 1, i + 1)
    shap.plots.waterfall(xgb_explanation[idx], show=False)
plt.tight_layout()
plt.show()

# ==============================
# USER INPUT + PREDICTION + SHAP
# ==============================
print("\n--- Provide the following details to predict if income >50K ---")
user_data = {}
for col in numerical_columns:
    val = float(input(f"{col} (numeric): "))
    user_data[col] = val

print("\nChoose one of the following options exactly as shown:")
for col in categorical_columns:
    options = sorted(X[col].cat.categories)
    print(f"\n{col} options: {options}")
    val = input(f"{col}: ")
    while val not in options:
        print("Invalid input. Please try again exactly as listed.")
        val = input(f"{col}: ")
    user_data[col] = val

user_df = pd.DataFrame([user_data])

# Cast to same types
for col in categorical_columns:
    user_df[col] = pd.Categorical(user_df[col], categories=X[col].cat.categories)

# Ensure column order matches training data
user_df = user_df[X_train.columns]

# Predict
pred = bst_model.predict(user_df)[0]
proba = bst_model.predict_proba(user_df)[0][1]
print(f"\nPredicted: {'>50K' if pred == 1 else '<=50K'} (probability: {proba:.2f})")

# SHAP explanation
user_df_codes = user_df.copy()
for col in categorical_columns:
    user_df_codes[col] = user_df_codes[col].cat.codes
user_df_codes = user_df_codes[X_train.columns]

user_explanation = xgb_explainer(user_df_codes)
shap.plots.waterfall(user_explanation[0])