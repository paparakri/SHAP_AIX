## 📘 **Assignment: Interpreting Black Box Models Using SHAP**

### **Dataset**

Use a public tabular dataset suitable for classification or regression. Suggestions:

* [Adult Income](https://archive.ics.uci.edu/ml/datasets/adult) (Classification)
* [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) (Regression)

Train a non-linear model (e.g., XGBoost, CatBoost, Random Forest, or a neural network).

---

### **Part 1: Global Behavior**

1. **Which features does your model rely on most heavily?**
   Justify your answer based on how the model behaves across the dataset, not using feature importances from the model itself.

   > *(Hint: Think about global attribution methods. Prove it using supporting visuals and quantitative summaries.)*

2. **Are there any features whose impact on the prediction changes direction depending on their value?**
   Identify one such feature and explain the behavior.

   > *(Hint: Consider plotting the contribution of the feature across its range.)*

---

### **Part 2: Individual Predictions**

3. **Choose two test samples that received the same prediction but for different reasons. How do the SHAP values explain this?**

   > *(Hint: Force plots or waterfall plots will help you here.)*

4. **Find a test case where the prediction is *very wrong*. Which features contributed most to this error? What does this tell you about model limitations?**

   > *(Optional: Add noise or adversarial tweaks to test the robustness.)*

---

### **Part 3: Trust & Fairness**

5. **Does your model exhibit any evidence of bias toward a sensitive attribute (e.g., race, gender, age)?**
   Show this with interpretability tools rather than just accuracy scores.

   > *(Hint: Use SHAP dependence plots or grouped summary stats.)*

6. **Can you find a feature that is “proxying” for a sensitive attribute?**
   Explain how you discovered this and the implications it has for your model.

---

### **Part 4: What-If Scenarios**

7. **For a specific data point, change one feature to improve the prediction. Which feature change has the highest impact? Is it realistic?**

   > *(Hint: Explore counterfactual or sensitivity analysis via SHAP.)*

---
