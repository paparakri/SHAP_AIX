import pandas as pd
import numpy as np
import itertools
import matplotlib.pyplot as plt
import seaborn as sns
from math import factorial

class BruteForceSHAPExplainer:
    def __init__(self, model, X_test, X_bg, class_index=0, feature_names=None):
        self.model = model
        self.X_test = np.array(X_test)
        self.X_bg = np.array(X_bg)
        self.class_index = class_index
        
        # Fixed: Handle different types of feature_names input
        if feature_names is not None:
            if hasattr(feature_names, 'tolist'):  # pandas Index/Series
                self.feature_names = feature_names.tolist()
            elif isinstance(feature_names, (list, tuple)):
                self.feature_names = list(feature_names)
            else:
                self.feature_names = [str(name) for name in feature_names]
        else:
            self.feature_names = [f"Feature {i}" for i in range(self.X_test.shape[1])]


    def marginal_prediction(self, x, S):
        X_marginal = np.tile(x, (len(self.X_bg), 1))
        mask = np.array([i in S for i in range(len(x))])
        X_marginal[:, ~mask] = self.X_bg[:, ~mask]
        
        preds = self.model.predict_proba(X_marginal)[:, self.class_index]
        return np.mean(preds)

    def get_all_other_feature_subsets(self, n_features, feature_of_interest):
        features = list(range(n_features))
        features.remove(feature_of_interest)
        all_subsets = []
        for r in range(len(features) + 1):
            subsets_r = itertools.combinations(features, r)
            all_subsets.extend(subsets_r)
        return all_subsets

    def explain_prediction(self, x):
        if isinstance(x, list):
            x = np.array(x)
        
        n_features = x.shape[0]
        total_factorial = factorial(n_features)
        shap_values = {}

        for i in range(n_features):
            subsets = self.get_all_other_feature_subsets(n_features, feature_of_interest=i)
            shap_value = 0
            for subset in subsets:
                subset_with_i = tuple(list(subset) + [i])
                weight = (factorial(len(subset)) *
                          factorial(n_features - len(subset) - 1)) / total_factorial

                pred_with_i = self.marginal_prediction(x, subset_with_i)
                pred_without_i = self.marginal_prediction(x, subset)

                shap_value += weight * (pred_with_i - pred_without_i)
            shap_values[self.feature_names[i]] = shap_value

        return shap_values

    def explain_multiple_predictions(self, X_calc):
        X_calc = np.array(X_calc)
        shap_values_list = []
        for x in X_calc:
            shap_values_list.append(self.explain_prediction(x))
        return shap_values_list

    def create_beeswarm_plot(self, shap_values):
        # Convert to DataFrame if needed
        if isinstance(shap_values, list):
            shap_df = pd.DataFrame(shap_values)
        else:
            shap_df = shap_values

        # Calculate mean absolute SHAP values per feature
        mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)

        # Print features sorted by average absolute SHAP value
        print("Features sorted by average absolute SHAP value:")
        for feature, val in mean_abs_shap.items():
            print(f"{feature}: {val:.4f}")

        # Reorder features based on mean_abs_shap for plotting
        feature_order = mean_abs_shap.index.tolist()

        feature_vals_df = pd.DataFrame(self.X_test, columns=self.feature_names)

        melted_shap = shap_df.melt(var_name="Feature", value_name="SHAP value")
        melted_vals = feature_vals_df.melt(var_name="Feature", value_name="Feature value")

        # Normalize feature values per feature
        melted_vals['Feature value norm'] = melted_vals.groupby('Feature')['Feature value'].transform(
            lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else 0.5
        )

        melted_df = pd.concat([melted_shap, melted_vals[['Feature value norm']]], axis=1)

        plt.figure(figsize=(10, 6))
        cmap = plt.get_cmap("coolwarm")

        ax = sns.stripplot(
            data=melted_df,
            x="SHAP value",
            y="Feature",
            hue="Feature value norm",
            palette=cmap,
            dodge=False,
            alpha=0.8,
            size=5,
            order=feature_order,
            orient="h"
        )

        plt.title("SHAP Beeswarm Plot (feature-wise normalized colors)")
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend([], [], frameon=False)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])

        plt.colorbar(sm, ax=ax, pad=0.02, label='Normalized feature value (0=low, 1=high)')

        plt.tight_layout()
        plt.show()