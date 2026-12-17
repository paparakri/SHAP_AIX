import shap
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import seaborn as sns

def split_feature_name(name, max_len=20):
    return '\n'.join([name[i:i+max_len] for i in range(0, len(name), max_len)])

# Load data
ratings = pd.read_csv("ml-32m/ratings.csv")
movies = pd.read_csv("ml-32m/movies.csv")

ratings = ratings.sample(n=500000)

# Extract genres as one-hot features
genres = set()
for g in movies['genres']:
    genres.update(g.split('|'))
genres.discard('(no genres listed)')
genres = sorted(genres)

def encode_genres(gstring):
    gset = set(gstring.split('|'))
    return [1 if genre in gset else 0 for genre in genres]

movies_genre_df = pd.DataFrame(movies['genres'].apply(encode_genres).tolist(), columns=genres)

# Normalize year extracted from title (format like 'Toy Story (1995)')
def extract_year(title):
    import re
    match = re.search(r'\((\d{4})\)', title)
    return int(match.group(1)) if match else 2000  # fallback year

movies['year'] = movies['title'].apply(extract_year)
movies['year_norm'] = (movies['year'] - movies['year'].min()) / (movies['year'].max() - movies['year'].min())

# Build movie feature DataFrame: genres + normalized year
movie_features = pd.concat([movies[['movieId', 'year_norm']], movies_genre_df], axis=1).set_index('movieId')

# Merge ratings and movies, create "liked" binary target
df = ratings.merge(movies[['movieId', 'title', 'year']], on='movieId')
df['liked'] = (df['rating'] >= 3.5).astype(int)

# Function to get user profile vector by averaging features of liked movies
def get_user_profile(liked_movie_ids):
    liked_features = []
    for mid in liked_movie_ids:
        if mid in movie_features.index:
            liked_features.append(movie_features.loc[mid].values)
    if liked_features:
        return np.mean(liked_features, axis=0)
    else:
        return np.zeros(movie_features.shape[1])

# Prepare training data
X = []
y = []

for uid in df['userId'].unique():
    user_data = df[df['userId'] == uid]
    liked = user_data[user_data['liked'] == 1]['movieId'].tolist()
    disliked = user_data[user_data['liked'] == 0]['movieId'].tolist()
    if len(liked) < 5:
        continue  # Need at least 5 liked movies

    user_profile = get_user_profile(liked[:10])

    # Positive examples (liked)
    for mid in liked[:5]:
        if mid in movie_features.index:
            features = np.concatenate([user_profile, movie_features.loc[mid].values])
            X.append(features)
            y.append(1)
    # Negative examples (disliked)
    for mid in disliked[:5]:
        if mid in movie_features.index:
            features = np.concatenate([user_profile, movie_features.loc[mid].values])
            X.append(features)
            y.append(0)

X = np.array(X)
y = np.array(y)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost model
model = xgb.XGBClassifier(eval_metric='logloss', use_label_encoder=False)
model.fit(X_train, y_train)

# Evaluate accuracy on validation set
y_pred = model.predict(X_val)
acc = accuracy_score(y_val, y_pred)
print(f"\nValidation Accuracy: {acc:.4f}")

# Prepare feature names for SHAP (user profile + candidate movie)
user_feature_names = [f"user_{feat}" for feat in movie_features.columns]
movie_feature_names = [f"movie_{feat}" for feat in movie_features.columns]
feature_names = user_feature_names + movie_feature_names

# --- Diagnostic plots ---

# 1. Distribution of user year vs movie year in the dataset

# Extract user years from user profiles in training set
# (We don't have explicit user year stored, but user_year feature is first in user_profile vector)
user_years = X_train[:, 0]  # Assuming year_norm is the first feature in user profile
movie_years = X_train[:, len(user_feature_names)]  # movie year_norm is first movie feature

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(user_years, bins=30, kde=True, color='blue')
plt.title('Distribution of User Year (Normalized)')
plt.xlabel('User Year (Normalized)')

plt.subplot(1, 2, 2)
sns.histplot(movie_years, bins=30, kde=True, color='orange')
plt.title('Distribution of Movie Year (Normalized)')
plt.xlabel('Movie Year (Normalized)')
plt.tight_layout()
plt.show()

# 2. Scatter plot user year vs movie year colored by like/dislike (training set)

plt.figure(figsize=(8, 6))
plt.scatter(user_years[y_train==1], movie_years[y_train==1], color='green', alpha=0.5, label='Liked')
plt.scatter(user_years[y_train==0], movie_years[y_train==0], color='red', alpha=0.5, label='Disliked')
plt.xlabel('User Year (Normalized)')
plt.ylabel('Movie Year (Normalized)')
plt.title('User Year vs Movie Year colored by Like/Dislike')
plt.legend()
plt.show()

# 3. Age gap distribution (user year - movie year) split by liked/disliked

age_gap = user_years - movie_years

plt.figure(figsize=(8, 6))
sns.histplot(age_gap[y_train==1], bins=30, color='green', label='Liked', kde=True)
sns.histplot(age_gap[y_train==0], bins=30, color='red', label='Disliked', kde=True, alpha=0.6)
plt.title('Age Gap Distribution (User Year - Movie Year)')
plt.xlabel('Age Gap')
plt.legend()
plt.show()

# 4. Correlation heatmap between features and target

import seaborn as sns
df_features = pd.DataFrame(X_train, columns=feature_names)
df_features['target'] = y_train

plt.figure(figsize=(12, 8))
corr = df_features.corr()
sns.heatmap(corr.loc[feature_names, ['target']], annot=True, cmap='coolwarm', center=0)
plt.title('Feature Correlation with Target (Liked)')
plt.show()

# 5. Feature importance plot from XGBoost model

xgb.plot_importance(model, max_num_features=15, importance_type='gain')
plt.title('XGBoost Feature Importance (Gain)')
plt.show()

# 6. SHAP summary plot on validation set

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val)

print("\nSHAP summary plot on validation set:")
shap.summary_plot(shap_values, X_val, feature_names=feature_names)

# --- Continue with your existing explanation code below ---

# Simulate new user input
input_movies = [1, 50, 100, 150, 199]
user_profile = get_user_profile(input_movies)

print("\nUser liked movies:")
for mid in input_movies:
    title = movies.loc[movies['movieId'] == mid, 'title'].values
    print(f"- {title[0] if len(title) > 0 else 'Unknown movie'}")

# Score all movies for recommendations
scores = []
for mid in movie_features.index:
    features = np.concatenate([user_profile, movie_features.loc[mid].values])
    pred = model.predict_proba(features.reshape(1, -1))[0, 1]
    scores.append((mid, pred))

top_movies = sorted(scores, key=lambda x: -x[1])[:5]
recommended_movies = movies[movies['movieId'].isin([m[0] for m in top_movies])]

print("\nRecommended movies:")
print(recommended_movies[['title', 'genres']])

# Function to find validation index for a given candidate movieId
def find_val_index_for_movie(movie_id, X_val, movie_features):
    target_feat = movie_features.loc[movie_id].values
    user_feat_len = movie_features.shape[1]

    for i, sample in enumerate(X_val):
        candidate_feat = sample[user_feat_len:]
        if np.allclose(candidate_feat, target_feat, atol=1e-6):
            return i
    return None

# Choose a movieId to explain prediction for:
movie_id_to_explain = 10  # <-- CHANGE THIS to any movieId you want to explain

idx = find_val_index_for_movie(movie_id_to_explain, X_val, movie_features)

while idx is None:
    print(f"\nNo sample in validation set with candidate movieId={movie_id_to_explain}, adding 1 to id...")
    movie_id_to_explain += 1
    idx = find_val_index_for_movie(movie_id_to_explain, X_val, movie_features)

candidate_title = movies.loc[movies['movieId'] == movie_id_to_explain, 'title'].values[0]

print(f"\nExplaining prediction for candidate movie: '{candidate_title}'")
print("User profile constructed from liked movies (sample):")
user_profile_sample = X_val[idx][:len(user_feature_names)]
for i, mf in enumerate(user_feature_names):
    print(f"  {mf}: {user_profile_sample[i]:.3f}")

print("\nSHAP waterfall plot shows contribution of each feature to the prediction:")
shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value,
    shap_values[idx],
    X_val[idx],
    feature_names=feature_names
)
plt.show()

print("\nSHAP beeswarm plot showing overall feature importance on validation set:")
shap.summary_plot(shap_values, X_val, feature_names=feature_names)

# Calculate SHAP interaction values and show interaction summary plot
print("\nComputing SHAP interaction values (may take a moment)...")
shap_interaction_values = explainer.shap_interaction_values(X_val)

print("\nSHAP interaction summary plot:")
shap.summary_plot(shap_interaction_values, X_val, feature_names=feature_names)

# --- Scatter plot of age gap vs SHAP interaction value (added per your earlier request) ---

user_idx = 0  # first user_year feature index
movie_idx = len(user_feature_names)  # first movie_year feature index

age_gap = X_val[:, user_idx] - X_val[:, movie_idx]
interaction_vals = shap_interaction_values[:, :, :,][..., user_idx, movie_idx]

plt.figure(figsize=(10, 6))
plt.scatter(age_gap, interaction_vals, alpha=0.6)
plt.xlabel('Age Gap (User Year - Movie Year)')
plt.ylabel('SHAP Interaction Value')
plt.title('User-Movie Age Gap vs SHAP Interaction')
plt.axvline(x=0, color='red', linestyle='--', label='Same Age')

# Optional: add a LOWESS smooth trend line if statsmodels is available
try:
    import statsmodels.api as sm
    lowess = sm.nonparametric.lowess
    smoothed = lowess(interaction_vals, age_gap, frac=0.3)
    plt.plot(smoothed[:, 0], smoothed[:, 1], color='blue', linewidth=2, label='Trend line')
except ImportError:
    pass

plt.legend()
plt.show()
