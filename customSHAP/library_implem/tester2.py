from pytree import TreeExplainer
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
import numpy as np
import pandas as pd

# Load data - use simple 2D dataset
print("Loading Wine dataset...")
X_df, y = load_wine(return_X_y=True, as_frame=True)
X_df = X_df.iloc[:, :2]  # Use only first two features for simplicity
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Feature names: {list(X_df.columns)}")

# Train a simple decision tree for easier understanding
print("\nTraining simple Decision Tree...")
model = DecisionTreeClassifier(
    max_depth=2,  # Keep it simple
    random_state=42,
    min_samples_split=10,
    min_samples_leaf=5
)
model.fit(X_train, y_train)

# Create explainer
print("\nCreating TreeExplainer...")
explainer = TreeExplainer(model)

# Test on a single instance
feature_names = list(X_df.columns)
sample = [13.64, 3.1]  # Single test instance
sample_df = pd.DataFrame([sample], columns=feature_names)

print(f"\nTesting on sample: {sample}")
print(f"Features: {feature_names}")

# Get SHAP values with detailed tree traversal
shap_values = explainer.shap_values(sample_df)

print(f"\nFinal SHAP values:")
arr2d = np.squeeze(np.array(shap_values))
print("Arr2D: ", arr2d)
print("Arr2D shape: ", arr2d.shape)
result = {(feature_names[i] if i < len(feature_names) else f"Feature {i+1}"): arr2d[:, i].tolist() for i in range(arr2d.shape[1])}

print("SHAP values for", sample, ":", result)

# Compare with sklearn tree prediction
print(f"\nModel prediction: {model.predict(sample_df)}")
print(f"Model prediction probabilities: {model.predict_proba(sample_df)}")

import shap
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(sample_df)

print("\nSHAP values from `shap` library:")
print(dict(zip(feature_names, shap_vals[0])))
print(f"Model Prediction: {model.predict_proba(sample_df)}")


import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(12, 8))  # Adjust size as needed
plot_tree(
    model,
    feature_names=feature_names,
    class_names=[str(cls) for cls in model.classes_],
    filled=True,
    rounded=True,
    impurity=True,   # shows Gini impurity
    precision=3
)
plt.title("Decision Tree Visualization")
plt.show()


# Show how the tree actually splits
print(f"\n" + "="*60)
print("MANUAL TREE TRAVERSAL FOR COMPARISON")
print(f"="*60)

def manual_tree_walk(tree, x, node=0, depth=0):
    indent = "  " * depth
    feature_names = ['alcohol', 'malic_acid']
    
    if tree.children_left[node] == -1:  # Leaf
        print(f"{indent}LEAF: class probabilities = {tree.value[node][0]}")
        print(f"{indent}      normalized = {tree.value[node][0] / tree.value[node][0].sum()}")
        return tree.value[node][0] / tree.value[node][0].sum()
    
    feature = tree.feature[node]
    threshold = tree.threshold[node]
    
    print(f"{indent}NODE: {feature_names[feature]} <= {threshold:.3f}?")
    print(f"{indent}      Sample value: {x[feature]:.3f}")
    
    if x[feature] <= threshold:
        print(f"{indent}      -> Going LEFT")
        return manual_tree_walk(tree, x, tree.children_left[node], depth+1)
    else:
        print(f"{indent}      -> Going RIGHT")
        return manual_tree_walk(tree, x, tree.children_right[node], depth+1)

result = manual_tree_walk(model.tree_, sample)
print(f"\nFinal prediction from manual walk: {result}")
print(f"Predicted class: {np.argmax(result)}")