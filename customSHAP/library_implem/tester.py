from pytree import TreeExplainer
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
import xgboost as xgb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# Load data
X_df, y = load_wine(return_X_y=True, as_frame=True)
X_df = X_df.iloc[:, :2]  # first two features
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)

# Use XGBClassifier (sklearn API)
model = xgb.XGBClassifier(max_depth=2, objective='multi:softprob', num_class=len(np.unique(y)), eval_metric='mlogloss', use_label_encoder=False, random_state=42)
model.fit(X_train, y_train)

# SHAP explanation
explainer = TreeExplainer(model)

feature_names = list(X_df.columns)

sample = [13.64, 3.1]
sample_df = pd.DataFrame([sample], columns=feature_names)
class_idx = 0
shap_value = explainer.shap_values(sample_df)

arr2d = shap_value.squeeze(axis=0)
result = {(feature_names[i] if i < len(feature_names) else f"Feature {i+1}"): arr2d[:, i].tolist() for i in range(arr2d.shape[1])}

print("SHAP values for", sample, ":", result)

import shap
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(sample_df)

print("\nSHAP values from `shap` library:")
print(dict(zip(feature_names, shap_vals[0])))
print(f"Model Prediction: {model.predict_proba(sample_df)}")

# Visualize tree 0
class_names = list(map(str, np.unique(y)))

xgb.plot_tree(model, tree_idx=0)
xgb.plot_tree(model, tree_idx=1)
xgb.plot_tree(model, tree_idx=2)
plt.show()