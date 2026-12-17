# Bike Sharing Keras Model with Effector Explanations

import random
import effector
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from effector import PDP, ALE, RHALE, ShapDP, RegionalPDP, RegionalRHALE

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)
random.seed(42)

# Prediction function for Effector
def predict_fn(X_in: np.ndarray) -> np.ndarray:
    return model(X_in).numpy().squeeze()

# Load dataset
bike_sharing_dataset = fetch_ucirepo(id=275) 
X = bike_sharing_dataset.data.features 
y = bike_sharing_dataset.data.targets
X = X.drop(["dteday", "atemp"], axis=1)

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train_scaled = x_scaler.fit_transform(X_train)
X_test_scaled = x_scaler.transform(X_test)
Y_train_scaled = y_scaler.fit_transform(Y_train.values.reshape(-1, 1))
Y_test_scaled = y_scaler.transform(Y_test.values.reshape(-1, 1))

# Train - Evaluate - Explain a neural network
model = keras.Sequential([
    keras.layers.Dense(1024, activation="relu"),
    keras.layers.Dense(512, activation="relu"),
    keras.layers.Dense(256, activation="relu"),
    keras.layers.Dense(1)
])

optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss="mse", metrics=["mae", keras.metrics.RootMeanSquaredError()])
model.fit(X_train_scaled, Y_train_scaled, batch_size=512, epochs=20, verbose=1)
model.evaluate(X_train_scaled, Y_train_scaled, verbose=1)
model.evaluate(X_test_scaled, Y_test_scaled, verbose=1)

# Evaluate model
print("Train Evaluation:")
model.evaluate(X_train_scaled, Y_train, verbose=1)
print("Test Evaluation:")
model.evaluate(X_test_scaled, Y_test, verbose=1)

# Feature names after dropping 'dteday' and 'atemp'
feature_names = list(X.columns)

# Optional scaling for visual clarity (dummy defaults — modify as needed)
scale_x_list = [
    {"mean": X_train.iloc[:, i].mean(), "std": X_train.iloc[:, i].std()}
    for i in range(X_train.shape[1])
]

scale_y = {
    "mean": Y_train.mean().item(),
    "std": Y_train.std().item()
}

y_limits = None  # or something like (0, 1000) if desired

# ==============================
# Effector Explanations & Plots
# ==============================
pdp = effector.PDP(data=X_train_scaled, model=predict_fn, feature_names=feature_names, target_name="bike-rentals", nof_instances=2000)
for i in [2, 3, 8, 9, 10]:
    pdp.plot(feature=i, centering=True, scale_x=scale_x_list[i], scale_y=scale_y, show_avg_output=True, nof_ice=200, y_limits=y_limits)
plt.show()
# Additional PDP with more samples (example for feature 3)
"""
pdp = PDP(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum",
    nof_instances=5000
)
pdp.plot(
    feature=3,
    centering=True,
    scale_x=scale_x_list[3],
    scale_y=scale_y,
    show_avg_output=True,
    nof_ice=200,
    y_limits=y_limits
)

# ALE
ale = ALE(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum"
)
ale.plot(
    feature=feature_names.index("hum"),
    centering=True,
    scale_x=1.0,
    scale_y=1.0,
    y_limits=None
)


# SHAP-based PDP
shapdp = ShapDP(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum"
)
shapdp.plot(
    feature=feature_names.index("hum"),
    centering=True,
    show_avg_output=True,
    scale_x=1.0,
    scale_y=1.0,
    y_limits=None
)

# RHALE
rhale = RHALE(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum"
)
rhale.plot(
    feature=feature_names.index("hum"),
    centering=True,
    show_avg_output=True,
    scale_x=1.0,
    scale_y=1.0,
    y_limits=None
)

# Regional PDP
regional_pdp = RegionalPDP(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum",
    region_feature="windspeed"
)
regional_pdp.plot(
    feature=feature_names.index("hum"),
    show_avg_output=True,
    scale_x=1.0,
    scale_y=1.0,
    y_limits=None
)

# Regional RHALE
regional_rhale = RegionalRHALE(
    data=X_train_scaled,
    model=predict_fn,
    feature_names=feature_names,
    target_name="hum",
    region_feature="windspeed"
)
regional_rhale.plot(
    feature=feature_names.index("hum"),
    show_avg_output=True,
    scale_x=1.0,
    scale_y=1.0,
    y_limits=None
)
"""