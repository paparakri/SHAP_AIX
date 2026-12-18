# SHAP and AI Explainability (AIX)

This repository explores how to explain machine-learning models with SHAP (SHapley Additive exPlanations). It starts from simple models, builds SHAP explainers from first principles, and then applies SHAP to tree ensembles, neural networks and transformer models.

**New to SHAP?** Start with [`SHAP_Introduction.pdf`](SHAP_Introduction.pdf), a 7-page introduction covering the game theory behind Shapley values, a fully worked example, TreeSHAP, DeepSHAP and KernelSHAP, and the method's limitations.

## Highlights

- **SHAP from scratch** ([`customSHAP`](customSHAP)): a brute-force, model-agnostic Shapley explainer and a TreeSHAP implementation for tree models, written without the `shap` library.
- **Explaining a question-answering transformer** ([`questionAnswerTranformer`](questionAnswerTranformer)): explains a Hugging Face QA pipeline through the start and end logits of the answer span.
- **Advanced analysis on medical data** ([`breastCancerAdvanced`](breastCancerAdvanced)): interaction networks, SHAP-based clustering, counterfactual explanations, bootstrap uncertainty and surrogate models.

## Projects

| Folder | What it does |
|---|---|
| [`assignment`](assignment) | Interprets an XGBoost model on the UCI Adult Income dataset: global and local feature importance, dependence and waterfall plots, and model bias. |
| [`breastCancerAdvanced`](breastCancerAdvanced) | Advanced SHAP analysis of breast-cancer and heart-disease classifiers. |
| [`customSHAP`](customSHAP) | Brute-force Shapley and TreeSHAP explainers implemented from first principles. |
| [`effector`](effector) | Compares SHAP with global feature-effect methods (PDP, ALE, RHALE, SHAP dependence) from the [`effector`](https://github.com/givasile/effector) library, on XGBoost models for the Adult Income dataset, including XGBoost's native categorical support. |
| [`emotionClassificationMulticlass`](emotionClassificationMulticlass) | Explains a BERT model for multi-class emotion classification with `shap.Explainer` on a text pipeline. |
| [`interactionSHAP`](interactionSHAP) | SHAP interaction values on the California Housing dataset: interaction dependence plots and feature-interaction network graphs. |
| [`lstmIMDBsentimentClass`](lstmIMDBsentimentClass) | Explains a Keras LSTM sentiment classifier on IMDB reviews with `shap.DeepExplainer`. |
| [`MovieRecs`](MovieRecs) | A movie recommender (SVD embeddings and an XGBoost classifier) whose recommendations are explained with SHAP. |
| [`questionAnswerTranformer`](questionAnswerTranformer) | Explains a question-answering transformer through its answer-span logits. |
| [`SHAP_TreeModel`](SHAP_TreeModel) | `shap.TreeExplainer` on a LightGBM breast-cancer model, with LOWESS-smoothed dependence plots. |
| [`trainSimpleModel`](trainSimpleModel) | A baseline Random Forest on the Iris dataset (no SHAP). |
| [`visualizeModelDecisions`](visualizeModelDecisions) | Non-SHAP interpretability: decision boundaries, permutation importance and prediction confidence. |

## Running the code

**You don't need to run anything to see the results.** The notebooks are saved with their outputs, so GitHub shows every plot and result directly.

**Locally:**

```bash
git clone https://github.com/paparakri/SHAP_AIX
cd SHAP_AIX
pip install shap pandas numpy scipy scikit-learn xgboost lightgbm statsmodels matplotlib seaborn plotly networkx lime transformers datasets torch tensorflow effector ucimlrepo
```

Then open a project folder and run its script or notebook **from inside that folder**, since some of them load files next to them (for example `Iris.csv` or `CustomTreeSHAP.py`). Most projects download their datasets automatically.

**In Google Colab:** run these two lines in a cell first, then run the notebook as usual:

```python
!git clone https://github.com/paparakri/SHAP_AIX
%cd SHAP_AIX/customSHAP   # replace with the project folder you want
```

**MovieLens data.** `MovieRecs` needs the MovieLens datasets, which are not stored in this repository. Download [`ml-latest-small`](https://grouplens.org/datasets/movielens/latest/) (and `ml-32m` for the full version) from GroupLens and unzip them into `MovieRecs/`.
