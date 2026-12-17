import re
import shap
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

def plot_all_shap_values(shap_values, feature_names, top_n=None):
    """
    Plots the average absolute SHAP value for each feature, pooling together
    one-hot encoded categorical features (ones that start with 'cat__').
    """
    pooled_importance = {}
    for name, values in zip(feature_names, shap_values.T):
        if name.startswith("cat__"):
            base_name = re.split("_(?!.*_)", name)[0]  # Split only for cat__ features
        else:
            base_name = name
        pooled_importance.setdefault(base_name, []).append(values)

    mean_abs_values = {k: np.abs(np.vstack(v)).mean() for k, v in pooled_importance.items()}
    sorted_importance = sorted(mean_abs_values.items(), key=lambda x: x[1], reverse=True)

    if top_n is not None:
        sorted_importance = sorted_importance[:top_n]

    names, importances = zip(*sorted_importance)

    plt.figure(figsize=(10, len(names) * 0.25 + 3))
    plt.barh(range(len(names)), importances, color='royalblue')
    plt.yticks(range(len(names)), names)
    plt.xlabel("Mean |SHAP Value|")
    plt.ylabel("Feature")
    plt.title("Feature Importance from SHAP (Pooled Categorical Features)")
    plt.gca().invert_yaxis()
    plt.show()

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

adult = fetch_ucirepo(id=2)
X = pd.DataFrame(adult.data.features)

y = adult.data.targets.squeeze()
y_cleaned = y.str.strip().str.replace('.', '', regex=False)
y_encoded = np.where(y_cleaned == '>50K', 1, 0)

#random state einai san seed gia na exoume to idio split more than once
#stratify basically an exm 30% class 0 sto y, na exm 30%(or at least konta) sta splits
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42, stratify=y)

#some columns are not numerical (ie workclass, native-country etc)
categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
numerical_columns = X.select_dtypes(include=[np.number]).columns.tolist()

#this dude standardizes numeric values and turns categorical columns to nums
preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numerical_columns),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns)])

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

print(f"Shape of X_train_processed: {X_train_processed.shape}")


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
    eval_metric='logloss'
)
bst_model.fit(X_train_processed, y_train)

bst_time = time.time() - bst_start
bst_pred = bst_model.predict(X_test_processed)
bst_accuracy = accuracy_score(y_test, bst_pred)

print(f"XGBoost Training time: {bst_time:.2f} seconds")
print(f"XGBoost Test accuracy: {bst_accuracy:.4f}")

# ==============================
# SHAP
# 1.Which features does your model rely on most heavily?

n_explain = 20000 # Using 300 SHAP values cause they take a lot of time xd
# FIX: Convert sparse matrix to dense array before slicing
X_test_dense = X_test_processed.toarray() if hasattr(X_test_processed, 'toarray') else X_test_processed
X_explain = X_test_dense[:n_explain]
y_explain = y_test[:n_explain]
# Convert to DataFrame with proper feature names
X_explain_df = pd.DataFrame(X_explain, columns=feature_names)
print(f"Shape of X_explain: {X_explain.shape}")
print(f"Number of feature names: {len(feature_names)}")
xgb_explainer = shap.Explainer(bst_model)
xgb_explanation = xgb_explainer(X_explain_df)
shap_values = xgb_explanation.values

# Additional SHAP visualizations
plot_all_shap_values(shap_values, feature_names)
numerical_feature_indices = [i for i, name in enumerate(feature_names) if not name.startswith("cat__")]
numerical_feature_names = [feature_names[i] for i in numerical_feature_indices]
print(f"Original features: {len(feature_names)}")
print(f"Numerical features only: {len(numerical_feature_names)}")

# Create filtered explanation object for beeswarm plot
filtered_shap_values = shap_values[:, numerical_feature_indices]
filtered_X_explain = X_explain[:, numerical_feature_indices]

# FIX: Convert filtered_X_explain to DataFrame with proper column names
filtered_X_explain_df = pd.DataFrame(filtered_X_explain, columns=numerical_feature_names)

# Create a new explanation object with only numerical features
filtered_explanation = shap.Explanation(
    values=filtered_shap_values,
    base_values=xgb_explanation.base_values,
    data=filtered_X_explain_df,  # Use DataFrame instead of numpy array
    feature_names=numerical_feature_names
)

# ==============================
# 2. Are there any features whose impact on the
#    prediction changes direction depending on their value?

# Beeswarm plot with only numerical features
shap.plots.beeswarm(filtered_explanation)

# Calculate the split points for 2 groups
n_features = len(numerical_feature_names)
group_size = n_features // 2
remainder = n_features % 2

# Create 2 groups with roughly equal sizes
groups = []
start_idx = 0
for i in range(2):
    current_group_size = group_size + (1 if i < remainder else 0)
    end_idx = start_idx + current_group_size
    groups.append(numerical_feature_names[start_idx:end_idx])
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
        # FIX: Use DataFrame instead of numpy array
        shap.dependence_plot(name, filtered_shap_values, filtered_X_explain_df, 
                           ax=axes[i], show=False, interaction_index=None)
    
    # Hide unused subplots
    for j in range(len(feature_group), len(axes)):
        axes[j].set_visible(False)
    
    plt.suptitle(f'SHAP Dependence Plots - Group {group_num}', fontsize=16)
    plt.tight_layout()
    plt.show()


# ==============================
# 3. Choose two test samples that received the same prediction but for
#    different reasons. How do the SHAP values explain this?
print(f"Predictions: {bst_pred}")

over50k = [i for i in range(len(bst_pred)) if bst_pred[i] == 1]
under50k = [i for i in range(len(bst_pred)) if bst_pred[i] == 0]

plt.figure(figsize=(10, 8))  # Create a single figure
for i, idx in enumerate([over50k[10], over50k[20]]):  # Example: two similar predictions
    plt.subplot(2, 1, i + 1)
    shap.plots.waterfall(xgb_explanation[idx], show=False)
plt.tight_layout()
plt.show()

# ==============================
# Effector
import effector

# Prepare full dense training matrix
X_train_processed_dense = (
    X_train_processed.toarray() if hasattr(X_train_processed, 'toarray') else X_train_processed
)
# Extract only numerical features
X_train_numerical_only = X_train_processed_dense[:, numerical_feature_indices]

# Map from Effector numerical feature index → full feature vector index
numerical_idx_map = {i: idx for i, idx in enumerate(numerical_feature_indices)}

# Scaling info for Effector
scale_x_list = [
    {"mean": X_train[col].mean(), "std": X_train[col].std()}
    for col in numerical_columns
]
scale_y = {
    "mean": y_train.mean().item(),
    "std": y_train.std().item()
}
y_limits = None  # Optional (e.g., (0, 1))

# Define a full-feature-aware prediction function
def predict_fn_partial(X_partial, feature_index):
    full_feature_index = numerical_idx_map[feature_index]
    base = X_train_processed_dense[0]  # Use a valid reference row
    X_full = np.tile(base, (X_partial.shape[0], 1))  # Replicate row

    # Inject modified feature into the correct column
    X_full[:, full_feature_index] = X_partial[:, feature_index]
    return bst_model.predict_proba(X_full)[:, 1]

# Effector PDP plotting for selected features
effector_feature_names = numerical_feature_names

pdp = effector.PDP(
    data=X_train_numerical_only,
    model=None,  # Set dynamically below
    feature_names=effector_feature_names,
    target_name=">50K Probability",
    nof_instances=2000
)

# Choose feature indices to visualize
selected_features = [0, 1, 2, 3, 4, 5]  # or a subset like [1, 2, 4]. Adjust as needed

for current_feature in selected_features:
    pdp.model = lambda X, feat=current_feature: predict_fn_partial(X, feat)
    pdp.plot(
        feature=current_feature,
        centering=True,
        scale_x=scale_x_list[current_feature],
        scale_y=scale_y,
        show_avg_output=True,
        nof_ice=200,
        y_limits=y_limits
    )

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
    options = sorted(X[col].dropna().unique())
    print(f"\n{col} options: {options}")
    val = input(f"{col}: ")
    while val not in options:
        print("Invalid input. Please try again exactly as listed.")
        val = input(f"{col}: ")
    user_data[col] = val

# Convert user input to DataFrame and transform
user_df = pd.DataFrame([user_data])
user_processed = preprocessor.transform(user_df)

# Run model prediction
pred = bst_model.predict(user_processed)[0]
proba = bst_model.predict_proba(user_processed)[0][1]
print(f"\nPredicted: {'>50K' if pred == 1 else '<=50K'} (probability: {proba:.2f})")

# SHAP explanation for user input
user_dense = user_processed.toarray() if hasattr(user_processed, 'toarray') else user_processed
user_df_proc = pd.DataFrame(user_dense, columns=feature_names)
user_explanation = xgb_explainer(user_df_proc)
shap.plots.waterfall(user_explanation[0])
