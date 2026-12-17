from BruteForceSHAPExplainer import BruteForceSHAPExplainer
import CustomTreeSHAP as customTree
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn import tree
import matplotlib.pyplot as plt
import numpy as np
import shap
import pandas as pd
import time

if __name__ == "__main__":
    # Prepare data and train model
    X, y = load_wine(return_X_y=True, as_frame=True)
    column_names = X.columns
    X_array = X.to_numpy()
    X_bg, X_test, y_bg, y_test = train_test_split(X_array, y, test_size=0.2, random_state=42)
    model = DecisionTreeClassifier(max_depth=100, random_state=42)
    model.fit(X_bg, y_bg)

    start = time.perf_counter()
    # === TreeSHAP Values ===
    my_tree = customTree.build_my_tree(model.tree_)
    #customTree.print_tree(my_tree)
    x_input = X_test[10]
    shap_values = customTree.TreeSHAP(x_input, my_tree)
    #print(f"Tree vals type: {type(shap_values)}\nTree vals shape:{shap_values}")
    tree_multiple_vals = customTree.explain_multiple_predictions(X_bg, my_tree, class_index=0, feature_names=column_names)
    # === TreeSHAP Values ===
    end = time.perf_counter()
    print(f"Custom Tree Shap took {end-start} seconds.")

    # === Brute Force SHAP Values ===
    #bruteExplainer = BruteForceSHAPExplainer(model, X_test, X_bg, class_index=0, feature_names=column_names)
    #shap_value = bruteExplainer.explain_prediction(x_input)
    #brute_multiple_vals = bruteExplainer.explain_multiple_predictions(X_test)
    # === Brute Force SHAP Values ===

    start = time.perf_counter()
    # === SHAP Library Values ===
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(x_input.reshape(1, -1))
    multiple_shap_vals = explainer.shap_values(X_bg)
    # === SHAP Library Values ===
    end = time.perf_counter()
    print(f"Library Tree Shap took {end-start} seconds.")

    # === SHAP value comparison table ===
    class_index = 0
    print("\n==== SHAP VALUE COMPARISON TABLE ====")
    print(f"{'Feature':<40} {'TreeSHAP':>12} {'shap lib':>12}")
    for i, fname in enumerate(column_names):
        t_val = shap_values[i][class_index]  # custom TreeSHAP: 2D array [feature][class]
        #b_val = shap_value[fname]            # BruteForce: dict {feature: value}
        l_val = shap_vals[class_index][i][0] # SHAP lib: shap_values[class][sample][feature]
        print(f"{fname:<40} {t_val:12.6f} {l_val:12.6f}")
    # === SHAP value comparison table ===

    # === Plotting Values ===
    customTree.create_beeswarm_plot(tree_multiple_vals, X_bg, feature_names=column_names)
    # Make sure X_test matches your shap values

    class_index = 0
    shap_vals_for_class = multiple_shap_vals[:, :, class_index]  # shape (36 samples, 13 features)

    expl = shap.Explanation(values=shap_vals_for_class, data=X_bg, feature_names=column_names)
    shap.plots.beeswarm(expl)
    plt.show()