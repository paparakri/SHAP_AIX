from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import lightgbm as lgb
import shap
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm

# =================================================
# Load the dataset
# =================================================
print("\n Loading the Breast Cancer dataset...")
data = load_breast_cancer()
X = data.data
y = data.target
feature_names = data.feature_names

X_df = pd.DataFrame(X, columns=feature_names)

# =================================================
# Split the dataset
# =================================================
print("\n Splitting the dataset into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.20, random_state=42)

# =================================================
# Train the LightGBM model
# =================================================
print("\n Training the LightGBM model...")
model = lgb.LGBMClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                           objective='binary', verbosity=-1)
model.fit(X_train, y_train)

# =================================================
# Evaluate the model
# =================================================
print("\n Making predictions...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")

report = classification_report(y_test, y_pred)
print("\nClassification Report:\n", report)

# =================================================
# Explain the Model using SHAP
# =================================================
print("\n Creating a SHAP explainer...")
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test)
plt.show()

# =================================================
# Plot SHAP Summaries - Split into Four Figures
# =================================================

# Calculate the split points for 4 groups
n_features = feature_names.size
group_size = n_features // 4
remainder = n_features % 4

# Create 4 groups with roughly equal sizes
groups = []
start_idx = 0
for i in range(4):
    current_group_size = group_size + (1 if i < remainder else 0)
    end_idx = start_idx + current_group_size
    groups.append(feature_names[start_idx:end_idx])
    start_idx = end_idx

for group_num, feature_group in enumerate(groups, 1):
    if len(feature_group) == 0:
        continue  # Skip empty groups
    
    n_features_group = len(feature_group)
    cols = min(3, n_features_group)
    rows = int(np.ceil(n_features_group / cols))
    
    fig, axes = plt.subplots(nrows=rows, ncols=cols, figsize=(15, 5*rows))
    
    if n_features_group == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if cols > 1 else [axes]
    else:
        axes = axes.ravel()
    
    # Plot each feature in this group
    for i, name in enumerate(feature_group):
        shap.dependence_plot(name, shap_values, X_test, ax=axes[i], show=False, interaction_index=None)
        # Add LOWESS smoothing line
        idx = np.where(X_test.columns == name)[0][0]
        x = X_test.iloc[:, idx]
        y_sv = shap_values[:, idx]
        
        lowess = sm.nonparametric.lowess(y_sv, x, frac=0.3)
        axes[i].plot(*zip(*lowess), color="red", linewidth=2)
    
    # Hide unused subplots
    for j in range(len(feature_group), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle(f'SHAP Dependence Plots - Group {group_num}', fontsize=16)
    plt.tight_layout()
    plt.show()

print(f"Total features: {n_features}")
print(f"Features per group: {[len(group) for group in groups]}")