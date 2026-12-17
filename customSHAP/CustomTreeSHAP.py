from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn import tree
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class TreeNode:
    def __init__(self, children_left=None, children_right=None, children_default=None,
                 features=None, thresholds=None, values=None, node_sample_weight=None):
        self.children_left = children_left
        self.children_right = children_right
        self.children_default = children_default
        self.features = features
        self.thresholds = thresholds
        self.values = values
        self.node_sample_weight = node_sample_weight

def build_my_tree(sklearn_tree):
    """Build tree structure compatible with pytree.py approach"""
    n_nodes = sklearn_tree.node_count
    
    # Convert to numpy arrays with proper dtypes
    children_left = sklearn_tree.children_left.astype(np.int32)
    children_right = sklearn_tree.children_right.astype(np.int32)
    children_default = children_left.copy()  # Default to left for sklearn trees
    features = sklearn_tree.feature.astype(np.int32)
    thresholds = sklearn_tree.threshold.astype(np.float64)
    values = sklearn_tree.value[:, 0, :].astype(np.float64)  # Remove middle dimension
    node_sample_weight = sklearn_tree.weighted_n_node_samples.astype(np.float64)
    
    # Compute expectations (recompute internal node values based on weighted children)
    max_depth = compute_expectations(children_left, children_right, node_sample_weight, values, 0)
    
    return TreeNode(
        children_left=children_left,
        children_right=children_right,
        children_default=children_default,
        features=features,
        thresholds=thresholds,
        values=values,
        node_sample_weight=node_sample_weight
    )

def compute_expectations(children_left, children_right, node_sample_weight, values, i, depth=0):
    """Compute expected values for internal nodes based on weighted children"""
    if children_right[i] == -1:  # Leaf node
        return depth
    else:
        li = children_left[i]
        ri = children_right[i]
        depth_left = compute_expectations(children_left, children_right, node_sample_weight, values, li, depth + 1)
        depth_right = compute_expectations(children_left, children_right, node_sample_weight, values, ri, depth + 1)
        left_weight = node_sample_weight[li]
        right_weight = node_sample_weight[ri]
        v = (left_weight * values[li, :] + right_weight * values[ri, :]) / (left_weight + right_weight)
        values[i, :] = v
        return max(depth_left, depth_right)

def print_tree(tree_node, node_idx=0, indent=""):
    """Print tree structure using new format"""
    if tree_node.children_right[node_idx] == -1:  # Leaf node
        print(f"{indent}Leaf {node_idx}: value={tree_node.values[node_idx]}, samples={tree_node.node_sample_weight[node_idx]}")
    else:
        feature = tree_node.features[node_idx]
        threshold = tree_node.thresholds[node_idx]
        print(f"{indent}[X{feature} <= {threshold:.2f}] (samples={tree_node.node_sample_weight[node_idx]})")
        print_tree(tree_node, tree_node.children_left[node_idx], indent + "  L-")
        print_tree(tree_node, tree_node.children_right[node_idx], indent + "  R-")

def extend_path(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, zero_fraction, one_fraction, feature_index):
    """Extend the path with a new feature split"""
    feature_indexes[unique_depth] = feature_index
    zero_fractions[unique_depth] = zero_fraction
    one_fractions[unique_depth] = one_fraction
    if unique_depth == 0:
        pweights[unique_depth] = 1.0
    else:
        pweights[unique_depth] = 0.0

    for i in range(unique_depth - 1, -1, -1):
        pweights[i + 1] += one_fraction * pweights[i] * (i + 1.0) / (unique_depth + 1.0)
        pweights[i] = zero_fraction * pweights[i] * (unique_depth - i) / (unique_depth + 1.0)

def unwind_path(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, path_index):
    """Unwind the path when we encounter a feature we've already split on"""
    one_fraction = one_fractions[path_index]
    zero_fraction = zero_fractions[path_index]
    next_one_portion = pweights[unique_depth]

    for i in range(unique_depth - 1, -1, -1):
        if one_fraction != 0.0:
            tmp = pweights[i]
            pweights[i] = next_one_portion * (unique_depth + 1.0) / ((i + 1.0) * one_fraction)
            next_one_portion = tmp - pweights[i] * zero_fraction * (unique_depth - i) / (unique_depth + 1.0)
        else:
            pweights[i] = (pweights[i] * (unique_depth + 1)) / (zero_fraction * (unique_depth - i))

    for i in range(path_index, unique_depth):
        feature_indexes[i] = feature_indexes[i + 1]
        zero_fractions[i] = zero_fractions[i + 1]
        one_fractions[i] = one_fractions[i + 1]

def unwound_path_sum(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, path_index):
    """Compute the sum of weights after unwinding the path"""
    one_fraction = one_fractions[path_index]
    zero_fraction = zero_fractions[path_index]
    next_one_portion = pweights[unique_depth]
    total = 0

    for i in range(unique_depth - 1, -1, -1):
        if one_fraction != 0.0:
            tmp = next_one_portion * (unique_depth + 1.0) / ((i + 1.0) * one_fraction)
            total += tmp
            next_one_portion = pweights[i] - tmp * zero_fraction * (unique_depth - i) / (unique_depth + 1.0)
        else:
            tmp = (pweights[i] * (unique_depth + 1)) / (zero_fraction * (unique_depth - i))
            total += tmp

    return total

def tree_shap_recursive(
    children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
    x, x_missing, phi, node_index, unique_depth, parent_feature_indexes, parent_zero_fractions,
    parent_one_fractions, parent_pweights, parent_zero_fraction, parent_one_fraction,
    parent_feature_index, condition, condition_feature, condition_fraction
):
    """Recursive TreeSHAP algorithm"""
    
    # Stop if no weight
    if condition_fraction == 0.0:
        return

    # Copy path arrays
    feature_indexes = parent_feature_indexes.copy()
    zero_fractions = parent_zero_fractions.copy()
    one_fractions = parent_one_fractions.copy()
    pweights = parent_pweights.copy()

    # Extend path
    if condition == 0 or condition_feature != parent_feature_index:
        extend_path(
            feature_indexes, zero_fractions, one_fractions, pweights, unique_depth,
            parent_zero_fraction, parent_one_fraction, parent_feature_index
        )

    split_index = features[node_index]

    # LEAF NODE
    if children_right[node_index] == -1:
        for i in range(1, unique_depth + 1):
            feature_idx = feature_indexes[i]
            w = unwound_path_sum(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, i)
            fraction_diff = one_fractions[i] - zero_fractions[i]
            contribution = w * fraction_diff * values[node_index, :] * condition_fraction
            
            if feature_idx >= 0 and feature_idx < len(phi) - 1:  # Valid feature index
                phi[feature_idx, :] += contribution

    # INTERNAL NODE
    else:
        # Determine hot/cold branches
        cleft = children_left[node_index]
        cright = children_right[node_index]
        
        if x_missing[split_index] == 1:
            hot_index = children_default[node_index]
        elif x[split_index] < thresholds[node_index]:
            hot_index = cleft
        else:
            hot_index = cright
            
        cold_index = cright if hot_index == cleft else cleft

        # Calculate fractions
        w = node_sample_weight[node_index]
        hot_zero_fraction = node_sample_weight[hot_index] / w
        cold_zero_fraction = node_sample_weight[cold_index] / w

        incoming_zero_fraction = 1.0
        incoming_one_fraction = 1.0

        # Check if already split on this feature
        path_index = 0
        while path_index <= unique_depth:
            if feature_indexes[path_index] == split_index:
                break
            path_index += 1

        if path_index != unique_depth + 1:
            incoming_zero_fraction = zero_fractions[path_index]
            incoming_one_fraction = one_fractions[path_index]
            unwind_path(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, path_index)
            unique_depth -= 1

        # Calculate condition fractions
        hot_condition_fraction = condition_fraction
        cold_condition_fraction = condition_fraction
        
        if condition > 0 and split_index == condition_feature:
            cold_condition_fraction = 0.0
            unique_depth -= 1
        elif condition < 0 and split_index == condition_feature:
            hot_condition_fraction *= hot_zero_fraction
            cold_condition_fraction *= cold_zero_fraction
            unique_depth -= 1

        # RECURSIVE CALLS
        tree_shap_recursive(
            children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
            x, x_missing, phi, hot_index, unique_depth + 1, feature_indexes, zero_fractions, one_fractions, pweights,
            hot_zero_fraction * incoming_zero_fraction, incoming_one_fraction, split_index,
            condition, condition_feature, hot_condition_fraction
        )

        tree_shap_recursive(
            children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
            x, x_missing, phi, cold_index, unique_depth + 1, feature_indexes, zero_fractions, one_fractions, pweights,
            cold_zero_fraction * incoming_zero_fraction, 0, split_index,
            condition, condition_feature, cold_condition_fraction
        )

def TreeSHAP(x, tree: TreeNode):
    """Main TreeSHAP function following pytree.py approach"""
    # Initialize SHAP values array (features + bias)
    phi = np.zeros((len(x) + 1, tree.values.shape[1]))
    x_missing = np.zeros(len(x), dtype=bool)
    
    # Update bias term with root node value
    phi[-1, :] += tree.values[0, :]
    
    # Initialize path tracking arrays
    max_depth = 20  # Reasonable maximum depth
    feature_indexes = np.zeros(max_depth, dtype=np.int32)
    zero_fractions = np.zeros(max_depth, dtype=np.float64)
    one_fractions = np.zeros(max_depth, dtype=np.float64)
    pweights = np.zeros(max_depth, dtype=np.float64)
    
    # Start recursive TreeSHAP
    tree_shap_recursive(
        tree.children_left, tree.children_right, tree.children_default,
        tree.features, tree.thresholds, tree.values, tree.node_sample_weight,
        x, x_missing, phi, 0, 0, feature_indexes, zero_fractions, one_fractions, pweights,
        1.0, 1.0, -1, 0, 0, 1.0
    )
    
    # Return only feature attributions (exclude bias)
    return phi[:-1, 0] if tree.values.shape[1] == 1 else phi[:-1, :]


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

def explain_multiple_predictions(X_list, tree: TreeNode, class_index=0, feature_names=None):
    shap_vals = []
    for X in X_list:
        shap_vals.append(TreeSHAP(X, tree))

    shap_dicts = []
    for arr in shap_vals:
        if feature_names is None:
            feature_dict = {i: row[class_index] for i, row in enumerate(arr)}
        else:
            feature_dict = {feature_names[i]: row[class_index] for i, row in enumerate(arr)}
        shap_dicts.append(feature_dict)

    return shap_dicts

import pandas as pd
def create_beeswarm_plot(shap_values, X_test, feature_names=None):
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

    feature_vals_df = pd.DataFrame(X_test, columns=feature_names)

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