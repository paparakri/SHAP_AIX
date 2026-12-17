import shap
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split


def get_user_vector(liked_movie_ids):
    embeddings = [movie_embed_df.loc[mid].values for mid in liked_movie_ids if mid in movie_embed_df.index]
    return np.mean(embeddings, axis=0) if embeddings else np.zeros(50)

def split_feature_name(name, max_len=20):
    # Wrap long feature names by inserting \n every max_len chars
    return '\n'.join([name[i:i+max_len] for i in range(0, len(name), max_len)])

ratings = pd.read_csv("ml-latest-small/ratings.csv")
movies = pd.read_csv("ml-latest-small/movies.csv")

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

df = ratings.merge(movies, on="movieId")

df['liked'] = (df['rating'] >= 3.5).astype(int)

# Create user-movie matrix
user_movie_matrix = df.pivot(index="userId", columns="movieId", values="liked").fillna(0)
sparse_matrix = csr_matrix(user_movie_matrix.values)

svd = TruncatedSVD(n_components=50)
movie_embeddings = svd.fit_transform(sparse_matrix.T)  # shape: (num_movies, 50)

movie_id_to_index = {mid: idx for idx, mid in enumerate(user_movie_matrix.columns)}
movie_embed_df = pd.DataFrame(movie_embeddings, index=user_movie_matrix.columns)

X = []
y = []

for uid in df['userId'].unique():
    user_data = df[df['userId'] == uid]
    liked = user_data[user_data['liked'] == 1]['movieId'].tolist()
    disliked = user_data[user_data['liked'] == 0]['movieId'].tolist()

    if len(liked) < 5:
        continue

    user_vector = get_user_vector(liked[:10])

    for mid in liked[:5]:
        if mid in movie_embed_df.index:
            X.append(np.concatenate([user_vector, movie_embed_df.loc[mid].values]))
            y.append(1)
    
    for mid in disliked[:5]:
        if mid in movie_embed_df.index:
            X.append(np.concatenate([user_vector, movie_embed_df.loc[mid].values]))
            y.append(0)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

# Simulate a new user with 5 liked movies
input_movies = [1, 50, 100, 150, 199]  # 127 doesn't exist in data
user_vector = get_user_vector(input_movies)

print("\nAccording to these liked movies: ")
for movie_id in input_movies:
    print(movies.loc[movies['movieId'] == movie_id, 'title'].values[0])

scores = []
for mid in movie_embed_df.index:
    candidate_vector = movie_embed_df.loc[mid].values
    features = np.concatenate([user_vector, candidate_vector])
    pred = model.predict_proba(features.reshape(1, -1))[0, 1]
    scores.append((mid, pred))

top_movies = sorted(scores, key=lambda x: -x[1])[:5]
recommended_titles = movies[movies['movieId'].isin([m[0] for m in top_movies])]
print("\n\nHere are your recs: ")
print(recommended_titles['title'])

# Create feature names correlated to movie IDs for clarity
user_feature_names = [f'user_feat_movieId_{input_movies[i] if i < len(input_movies) else "NA"}_{i}' for i in range(50)]
movie_feature_names = [f'movie_feat_movieId_{movie_embed_df.index[i]}_{i}' for i in range(50)]
feature_names = user_feature_names + movie_feature_names

# Wrap feature names to avoid long single-line names
feature_names_wrapped = [split_feature_name(name, max_len=20) for name in feature_names]

X_val_array = np.array(X_val[:10])

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val_array)

# Summary plot with smaller fonts and wrapped labels
shap.summary_plot(shap_values, X_val_array, feature_names=feature_names_wrapped, show=False)
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.show()

# Waterfall plot for one prediction
idx = 0  # first sample in validation
shap.plots._waterfall.waterfall_legacy(
    explainer.expected_value,
    shap_values[idx],
    X_val_array[idx],
    feature_names=feature_names_wrapped
)
plt.xticks(fontsize=8)
plt.yticks(fontsize=8)
