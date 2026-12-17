from BruteForceSHAPExplainer import BruteForceSHAPExplainer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn import tree
import matplotlib.pyplot as plt
import numpy as np

X, y = load_wine(return_X_y=True, as_frame=True)
X = X.iloc[:, :2]
column_names = X.columns
X_array = X.to_numpy()
X_bg, X_test, y_bg, y_test = train_test_split(X_array, y, test_size=0.2, random_state=42)
model = DecisionTreeClassifier(max_depth=20, random_state=42)
model.fit(X_bg, y_bg)

explainer = BruteForceSHAPExplainer(model, X_test, X_bg, class_index=0, feature_names=column_names)
shap_value = explainer.explain_prediction([13.64, 3.1])
print("Shap Value for [13.64, 3.1] in class_index=0:\n", shap_value)

shap_values = explainer.explain_multiple_predictions(X_test)
explainer.create_beeswarm_plot(shap_values)

import shap
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(np.array([13.64, 3.1]))

print("\nSHAP values from `shap` library:")
print(dict(zip(column_names, shap_vals[0])))

tree.plot_tree(model)
plt.show()
