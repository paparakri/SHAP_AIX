from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import os
from lime.lime_tabular import LimeTabularExplainer

df = pd.read_csv("../trainSimpleModel/Iris.csv")  # Adjust path
labels = np.asarray(df.Species)

le = LabelEncoder()
le.fit(labels)
labels = le.transform(labels)

# Only use Petal Features
df_selected = df[["PetalLengthCm", "PetalWidthCm"]]
features = df_selected.to_numpy()
feature_names = ["PetalLengthCm", "PetalWidthCm"]

# Split data
features_train, features_test, labels_train, labels_test = train_test_split(
    features, labels, test_size=0.20, random_state=42
)

# ==========================
# TRAIN MODEL
model = LGBMClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    objective='multiclass',
    num_class=3,
    verbose=-1
)

model.fit(features_train, labels_train)

# ==========================
# TEST MODEL
test_flowers = [[1.5, 0.6], [3, 1.4], [6, 2]]
class_codes = model.predict(test_flowers)
print("\nTesting with new flowers:", test_flowers)
print("Predicted classes:", le.inverse_transform(class_codes))

# ==========================
# PLOT DECISION BOUNDARY
def plot_decision_boundary_2d(model, X, y, feature_names, title="Decision Boundary"):
    """Plot decision boundary for 2D feature space"""
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.Set1)
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.Set1)
    plt.xlabel(feature_names[0])
    plt.ylabel(feature_names[1])
    plt.title(title)
    plt.legend(*scatter.legend_elements(), title="Classes")
    plt.show()


plot_decision_boundary_2d(model, features_train, labels_train,
                           feature_names,
                           title="Train Set: Petal Length vs Petal Width")

plot_decision_boundary_2d(model, features_test, labels_test,
                           feature_names,
                           title="Test Set: Petal Length vs Petal Width")

# ==========================
# MODEL EVALUATION
train_pred = model.predict(features_train)
test_pred = model.predict(features_test)

print("\n=== Model Evaluation ===")
print(f"Train Accuracy: {accuracy_score(labels_train, train_pred):.3f}")
print(f"Test Accuracy: {accuracy_score(labels_test, test_pred):.3f}")

print("\nClassification Report:\n",
      classification_report(labels_test, test_pred, target_names=le.classes_))

print("Model classes:", model.classes_)
print("Num classes:", len(model.classes_))

# ==========================
# SHAP EXPLAINABILITY
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(features_test)

print("SHAP type:", type(shap_values))
if isinstance(shap_values, list):
    print("SHAP[0] shape:", shap_values[0].shape)
else:
    print("SHAP shape:", shap_values.shape)

for i, class_name in enumerate(le.classes_):
    print(f"Summary plot for class: {class_name}")
    shap.summary_plot(shap_values[:, :, i], features_test, feature_names=feature_names)


# ==========================
# LIME COMPARE

lime_explainer = LimeTabularExplainer(
    training_data=features_train,
    feature_names=feature_names,
    class_names=le.classes_,
    mode="classification"
)

i = 3  # pick a test instance
exp = lime_explainer.explain_instance(
    data_row=features_test[i],
    predict_fn=model.predict_proba
)
print(f"LIME Explanation for test instance {i}:")
print(exp.as_list())

# ==========================
# PERMUTATION IMPORTANCE

result = permutation_importance(
    model, features_test, labels_test, n_repeats=30, random_state=42
)

print("\n=== Permutation Importance ===")
for i in result.importances_mean.argsort()[::-1]:
    print(f"{feature_names[i]}: {result.importances_mean[i]:.4f} ± {result.importances_std[i]:.4f}")

# ==========================
# PLOT PERMUTATION IMPORTANCE

importances = result.importances_mean
std = result.importances_std
indices = np.argsort(importances)

plt.figure(figsize=(8, 5))
plt.barh(range(len(indices)), importances[indices], xerr=std[indices], align="center")
plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
plt.xlabel("Mean Importance Decrease")
plt.title("Permutation Feature Importance (Test Set)")
plt.tight_layout()
plt.show()


#Apo oti katalava to lime einai mostly local. Dld to trexeis gia ena mono test case eno ta 
#SHAP doulevoun se ena alla exoun aspoume principiled way na ginoun generalized