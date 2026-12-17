"""This module is a pure python implementation of Tree SHAP with detailed tree traversal debugging.
Focus on understanding how the algorithm walks through the tree structure.
"""

import numpy as np
import pandas as pd
import sys
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier

class TreeExplainer:
    """A pure Python implementation of Tree SHAP with tree traversal debugging."""

    def __init__(self, model, **kwargs):
        self.model_type = "internal"
        print(f"Initializing TreeExplainer for: {str(type(model))}")

        if isinstance(model, RandomForestRegressor):
            self.trees = [Tree(e.tree_) for e in model.estimators_]
        elif isinstance(model, RandomForestClassifier):
            self.trees = [Tree(e.tree_, normalize=True) for e in model.estimators_]
        elif isinstance(model, DecisionTreeClassifier):
            self.trees = [Tree(model.tree_, normalize=True)]
        elif str(type(model)).endswith("xgboost.core.Booster'>"):
            self.model_type = "xgboost"
            self.trees = model
        elif str(type(model)).endswith("lightgbm.basic.Booster'>"):
            self.model_type = "lightgbm"
            self.trees = model
        elif str(type(model)).endswith("xgboost.sklearn.XGBClassifier'>") or str(type(model)).endswith("xgboost.sklearn.XGBRegressor'>"):
            self.model_type = "xgboost"
            self.trees = model.get_booster()
        else:
            sys.exit("Model type not supported by TreeExplainer: " + str(type(model)))

        if self.model_type == "internal":
            maxd = np.max([t.max_depth for t in self.trees]) + 2
            s = (maxd * (maxd + 1)) // 2
            self.feature_indexes = np.zeros(s, dtype=np.int32)
            self.zero_fractions = np.zeros(s, dtype=np.float64)
            self.one_fractions = np.zeros(s, dtype=np.float64)
            self.pweights = np.zeros(s, dtype=np.float64)

    def shap_values(self, X, tree_limit=-1, **kwargs):
        # Use XGBoost/LightGBM built-in SHAP if available
        if self.model_type == "xgboost":
            import xgboost
            if not str(type(X)).endswith("xgboost.core.DMatrix'>"):
                X = xgboost.DMatrix(X)
            if tree_limit == -1:
                tree_limit = 0
            return self.trees.predict(X, iteration_range=(0, tree_limit), pred_contribs=True)
        elif self.model_type == "lightgbm":
            return self.trees.predict(X, num_iteration=tree_limit, pred_contrib=True)

        # Convert dataframes to numpy
        if isinstance(X, (pd.Series, pd.DataFrame)):
            X = X.values

        assert isinstance(X, np.ndarray), "Unknown instance type: " + str(type(X))
        assert len(X.shape) == 1 or len(X.shape) == 2, "Instance must have 1 or 2 dimensions!"

        n_outputs = self.trees[0].values.shape[1]
        print(f"\nProcessing input with {len(self.trees)} trees, {n_outputs} outputs")

        # Single instance processing
        if len(X.shape) == 1:
            print(f"Input instance: {X}")
            phi = np.zeros((X.shape[0] + 1, n_outputs))  # +1 for bias
            x_missing = np.zeros(X.shape[0], dtype=bool)
            
            for tree_idx, tree in enumerate(self.trees):
                print(f"\n{'='*60}")
                print(f"PROCESSING TREE {tree_idx}")
                print(f"{'='*60}")
                
                # Show tree structure first
                self._print_tree_structure(tree, X)
                
                # Track SHAP values before this tree
                phi_before = phi.copy()
                
                # Process this tree
                self.tree_shap(tree, X, x_missing, phi, tree_idx)
                
                # Show what changed
                phi_change = phi - phi_before
                print(f"\nSHAP contributions from tree {tree_idx}:")
                for i in range(len(phi_change)):
                    if i < len(X):
                        print(f"  Feature {i}: {phi_change[i, 0]:.6f}")
                    else:
                        print(f"  Bias: {phi_change[i, 0]:.6f}")
                
                print(f"Running total SHAP values after tree {tree_idx}:")
                for i in range(len(phi)):
                    if i < len(X):
                        print(f"  Feature {i}: {phi[i, 0]:.6f}")
                    else:
                        print(f"  Bias: {phi[i, 0]:.6f}")
            
            # Average across trees
            phi /= len(self.trees)
            
            print(f"\n{'='*60}")
            print("FINAL AVERAGED SHAP VALUES")
            print(f"{'='*60}")
            for i in range(len(phi)):
                if i < len(X):
                    print(f"Feature {i}: {phi[i, 0]:.6f}")
                else:
                    print(f"Bias: {phi[i, 0]:.6f}")
            
            print(f"Sum of all SHAP values: {np.sum(phi[:, 0]):.6f}")

            if n_outputs == 1:
                return phi[:, 0]
            else:
                return [phi[:, i] for i in range(n_outputs)]

        # Multiple instances (simplified output)
        elif len(X.shape) == 2:
            phi = np.zeros((X.shape[0], X.shape[1] + 1, n_outputs))
            x_missing = np.zeros(X.shape[1], dtype=bool)
            for i in range(X.shape[0]):
                for tree_idx, t in enumerate(self.trees):
                    self.tree_shap(t, X[i, :], x_missing, phi[i, :, :], tree_idx)
            phi /= len(self.trees)

            if n_outputs == 1:
                return phi[:, :, 0]
            else:
                return [phi[:, :, i] for i in range(n_outputs)]

    def _print_tree_structure(self, tree, x):
        """Print the tree structure and show the path the instance would take"""
        print(f"\nTree structure and traversal path for input {x}:")
        
        def traverse_and_print(node_idx, depth=0, prefix=""):
            indent = "  " * depth
            
            if tree.children_left[node_idx] == -1:  # Leaf node
                print(f"{indent}{prefix}LEAF {node_idx}: value={tree.values[node_idx]} (weight={tree.node_sample_weight[node_idx]:.1f})")
                return node_idx == self._find_leaf_for_instance(tree, x)
            
            # Internal node
            feature = tree.features[node_idx]
            threshold = tree.thresholds[node_idx]
            feature_value = x[feature]
            
            goes_left = feature_value < threshold
            direction = "LEFT" if goes_left else "RIGHT"
            
            print(f"{indent}{prefix}NODE {node_idx}: feature_{feature} < {threshold:.3f}? (value={feature_value:.3f}) -> {direction}")
            print(f"{indent}  (node_weight={tree.node_sample_weight[node_idx]:.1f}, expected_value={tree.values[node_idx]})")
            
            # Show both children
            left_on_path = traverse_and_print(tree.children_left[node_idx], depth+1, "L ")
            right_on_path = traverse_and_print(tree.children_right[node_idx], depth+1, "R ")
            
            return left_on_path or right_on_path
        
        traverse_and_print(0)

    def _find_leaf_for_instance(self, tree, x):
        """Find which leaf node the instance ends up at"""
        node = 0
        while tree.children_left[node] != -1:
            if x[tree.features[node]] < tree.thresholds[node]:
                node = tree.children_left[node]
            else:
                node = tree.children_right[node]
        return node

    def tree_shap(self, tree, x, x_missing, phi, tree_idx):
        print(f"\nStarting TreeSHAP recursive algorithm...")
        print(f"Initial bias update: {tree.values[0]} -> phi[-1] = {phi[-1] + tree.values[0]}")
        
        # Update bias term
        phi[-1, :] += tree.values[0, :]
        
        # Initialize path tracking
        self.path_trace = []
        self.call_count = 0
        
        # Start recursion
        tree_shap_recursive(
            tree.children_left,
            tree.children_right,
            tree.children_default,
            tree.features,
            tree.thresholds,
            tree.values,
            tree.node_sample_weight,
            x,
            x_missing,
            phi,
            0,  # node_index
            0,  # unique_depth
            self.feature_indexes,
            self.zero_fractions,
            self.one_fractions,
            self.pweights,
            1,  # parent_zero_fraction
            1,  # parent_one_fraction
            -1, # parent_feature_index
            0,  # condition
            0,  # condition_feature
            1,  # condition_fraction
            self.path_trace,
            self.call_count
        )


class Tree:
    def __init__(self, tree, normalize=False):
        if str(type(tree)).endswith("'sklearn.tree._tree.Tree'>"):
            self.children_left = tree.children_left.astype(np.int32)
            self.children_right = tree.children_right.astype(np.int32)
            self.children_default = self.children_left
            if hasattr(tree, "missing_go_to_left"):
                self.children_default = np.where(tree.missing_go_to_left, self.children_left, self.children_right)
            self.features = tree.feature.astype(np.int32)
            self.thresholds = tree.threshold.astype(np.float64)
            if normalize:
                self.values = (tree.value[:, 0, :].T / tree.value[:, 0, :].sum(1)).T
            else:
                self.values = tree.value[:, 0, :]

            self.node_sample_weight = tree.weighted_n_node_samples.astype(np.float64)

            # Recompute expectations
            self.max_depth = compute_expectations(
                self.children_left, self.children_right, self.node_sample_weight, self.values, 0
            )


def extend_path(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, zero_fraction, one_fraction, feature_index):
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
    one_fraction = one_fractions[path_index]
    zero_fraction = zero_fractions[path_index]
    next_one_portion = pweights[unique_depth]
    total = 0

    print(f"\n[DEBUG] unwound_path_sum:")
    print(f"  Path index: {path_index}")
    print(f"  Unique depth: {unique_depth}")
    print(f"  One fraction: {one_fraction}")
    print(f"  Zero fraction: {zero_fraction}")
    print(f"  Initial next_one_portion: {next_one_portion}")
    print(f"  pweights: {pweights}")
    print("")

    for i in range(unique_depth - 1, -1, -1):
        print(f"  Iteration i={i}")
        if one_fraction != 0.0:
            tmp = next_one_portion * (unique_depth + 1.0) / ((i + 1.0) * one_fraction)
            print(f"    tmp = {next_one_portion} * ({unique_depth + 1.0}) / (({i + 1.0}) * {one_fraction}) = {tmp}")
            total += tmp
            print(f"    total += {tmp} → {total}")
            adjust = tmp * zero_fraction * ((unique_depth - i) / (unique_depth + 1.0))
            print(f"    adjustment = {tmp} * {zero_fraction} * (({unique_depth - i}) / ({unique_depth + 1.0})) = {adjust}")
            next_one_portion = pweights[i] - adjust
            print(f"    next_one_portion = {pweights[i]} - {adjust} = {next_one_portion}")
        else:
            denom = (unique_depth - i) / (unique_depth + 1.0)
            tmp = (pweights[i] / zero_fraction) / denom
            print(f"    tmp = ({pweights[i]} / {zero_fraction}) / {denom} = {tmp}")
            total += tmp
            print(f"    total += {tmp} → {total}")

    print(f"\n  → Final total: {total}\n")
    return total



def compute_expectations(children_left, children_right, node_sample_weight, values, i, depth=0):
    if children_right[i] == -1:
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


def tree_shap_recursive(
    children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
    x, x_missing, phi, node_index, unique_depth, parent_feature_indexes, parent_zero_fractions,
    parent_one_fractions, parent_pweights, parent_zero_fraction, parent_one_fraction,
    parent_feature_index, condition, condition_feature, condition_fraction, path_trace, call_count
):
    call_count += 1
    indent = "  " * unique_depth
    
    print(f"\n{indent}RECURSIVE CALL #{call_count}")
    print(f"{indent}├─ Node: {node_index}")
    print(f"{indent}├─ Depth: {unique_depth}")
    print(f"{indent}├─ Condition fraction: {condition_fraction:.4f}")
    print(f"{indent}├─ Parent feature: {parent_feature_index}")
    print(f"{indent}└─ Parent zero/one fractions: {parent_zero_fraction:.4f}/{parent_one_fraction:.4f}")
    
    # Stop if no weight
    if condition_fraction == 0.0:
        print(f"{indent}   STOPPING: No weight coming down")
        return

    # Copy path arrays
    feature_indexes = parent_feature_indexes[unique_depth + 1 :]
    feature_indexes[: unique_depth + 1] = parent_feature_indexes[: unique_depth + 1]
    zero_fractions = parent_zero_fractions[unique_depth + 1 :]
    zero_fractions[: unique_depth + 1] = parent_zero_fractions[: unique_depth + 1]
    one_fractions = parent_one_fractions[unique_depth + 1 :]
    one_fractions[: unique_depth + 1] = parent_one_fractions[: unique_depth + 1]
    pweights = parent_pweights[unique_depth + 1 :]
    pweights[: unique_depth + 1] = parent_pweights[: unique_depth + 1]

    # Extend path
    if condition == 0 or condition_feature != parent_feature_index:
        print(f"{indent}   EXTENDING PATH:")
        print(f"{indent}   ├─ Adding feature {parent_feature_index} at depth {unique_depth}")
        print(f"{indent}   ├─ Zero/One fractions: {parent_zero_fraction:.4f}/{parent_one_fraction:.4f}")
        
        extend_path(
            feature_indexes, zero_fractions, one_fractions, pweights, unique_depth,
            parent_zero_fraction, parent_one_fraction, parent_feature_index
        )
        
        print(f"{indent}   └─ Current path: {[feature_indexes[i] for i in range(unique_depth + 1)]}")

    split_index = features[node_index]
    print(f"{indent}   Split feature: {split_index}")

    # LEAF NODE
    if children_right[node_index] == -1:
        print(f"{indent}   🍃 LEAF NODE!")
        print(f"{indent}   ├─ Leaf value: {values[node_index, :]}")
        print(f"{indent}   └─ Computing SHAP contributions...")
        
        for i in range(1, unique_depth + 1):
            feature_idx = feature_indexes[i]
            w = unwound_path_sum(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, i)
            fraction_diff = one_fractions[i] - zero_fractions[i]
            contribution = w * fraction_diff * values[node_index, :] * condition_fraction
            
            print(f"{indent}     Feature {feature_idx}:")
            print(f"{indent}     ├─ Weight: {w:.6f}")
            print(f"{indent}     ├─ Fraction diff: {fraction_diff:.6f}")
            print(f"{indent}     ├─ Leaf value: {values[node_index, 0]:.6f}")
            print(f"{indent}     ├─ Condition fraction: {condition_fraction:.6f}")
            print(f"{indent}     └─ Contribution: {contribution[0]:.6f}")
            
            phi[feature_idx, :] += contribution

    # INTERNAL NODE
    else:
        print(f"{indent}   🌳 INTERNAL NODE")
        print(f"{indent}   ├─ Split on feature {split_index}")
        print(f"{indent}   ├─ Threshold: {thresholds[node_index]:.4f}")
        print(f"{indent}   └─ Feature value: {x[split_index]:.4f}")

        # Determine hot/cold branches
        cleft = children_left[node_index]
        cright = children_right[node_index]
        
        if x_missing[split_index] == 1:
            hot_index = children_default[node_index]
            print(f"{indent}     Missing value -> default: {hot_index}")
        elif x[split_index] < thresholds[node_index]:
            hot_index = cleft
            print(f"{indent}     Goes LEFT (hot): {hot_index}")
        else:
            hot_index = cright
            print(f"{indent}     Goes RIGHT (hot): {hot_index}")
            
        cold_index = cright if hot_index == cleft else cleft
        print(f"{indent}     Cold branch: {cold_index}")

        # Calculate fractions
        w = node_sample_weight[node_index]
        hot_zero_fraction = node_sample_weight[hot_index] / w
        cold_zero_fraction = node_sample_weight[cold_index] / w
        
        print(f"{indent}     Branch weights:")
        print(f"{indent}     ├─ Total: {w:.1f}")
        print(f"{indent}     ├─ Hot: {node_sample_weight[hot_index]:.1f} (fraction: {hot_zero_fraction:.4f})")
        print(f"{indent}     └─ Cold: {node_sample_weight[cold_index]:.1f} (fraction: {cold_zero_fraction:.4f})")

        incoming_zero_fraction = 1.0
        incoming_one_fraction = 1.0

        # Check if already split on this feature
        path_index = 0
        while path_index <= unique_depth:
            if feature_indexes[path_index] == split_index:
                break
            path_index += 1

        if path_index != unique_depth + 1:
            print(f"{indent}     🔄 UNWINDING: Feature {split_index} already in path at index {path_index}")
            incoming_zero_fraction = zero_fractions[path_index]
            incoming_one_fraction = one_fractions[path_index]
            unwind_path(feature_indexes, zero_fractions, one_fractions, pweights, unique_depth, path_index)
            unique_depth -= 1
            print(f"{indent}     └─ New depth: {unique_depth}")

        # Calculate condition fractions
        hot_condition_fraction = condition_fraction
        cold_condition_fraction = condition_fraction
        
        if condition > 0 and split_index == condition_feature:
            cold_condition_fraction = 0.0
            unique_depth -= 1
            print(f"{indent}     Positive condition -> cold gets 0")
        elif condition < 0 and split_index == condition_feature:
            hot_condition_fraction *= hot_zero_fraction
            cold_condition_fraction *= cold_zero_fraction
            unique_depth -= 1
            print(f"{indent}     Negative condition -> scaling fractions")

        print(f"{indent}     Final condition fractions: hot={hot_condition_fraction:.4f}, cold={cold_condition_fraction:.4f}")

        # RECURSIVE CALLS
        print(f"{indent}     🔥 CALLING HOT BRANCH (node {hot_index})...")
        tree_shap_recursive(
            children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
            x, x_missing, phi, hot_index, unique_depth + 1, feature_indexes, zero_fractions, one_fractions, pweights,
            hot_zero_fraction * incoming_zero_fraction, incoming_one_fraction, split_index,
            condition, condition_feature, hot_condition_fraction, path_trace, call_count
        )

        print(f"{indent}     ❄️  CALLING COLD BRANCH (node {cold_index})...")
        tree_shap_recursive(
            children_left, children_right, children_default, features, thresholds, values, node_sample_weight,
            x, x_missing, phi, cold_index, unique_depth + 1, feature_indexes, zero_fractions, one_fractions, pweights,
            cold_zero_fraction * incoming_zero_fraction, 0, split_index,
            condition, condition_feature, cold_condition_fraction, path_trace, call_count
        )

        print(f"{indent}   ✅ COMPLETED node {node_index}")