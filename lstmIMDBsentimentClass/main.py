# This model training code is directly from:
# https://github.com/keras-team/keras/blob/master/examples/imdb_lstm.py

"""Trains an LSTM model on the IMDB sentiment classification task.
The dataset is actually too small for LSTM to be of any advantage
compared to simpler, much faster methods such as TF-IDF + LogReg.
# Notes
- RNNs are tricky. Choice of batch size is important,
choice of loss and optimizer is critical, etc.
Some configurations won't converge.
- LSTM loss decrease patterns during training can be quite different
from what you see with CNNs/MLPs/etc.
"""

from keras.datasets import imdb
from keras.layers import LSTM, Dense, Embedding
from keras.models import Sequential
from keras.preprocessing import sequence
import numpy as np

max_features = 20000
maxlen = 80  # cut texts after this number of words (among top max_features most common words)
batch_size = 32

print("Loading data...")
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)
print(len(x_train), "train sequences")
print(len(x_test), "test sequences")

print("Pad sequences (samples x time)")
x_train = sequence.pad_sequences(x_train, maxlen=maxlen)
x_test = sequence.pad_sequences(x_test, maxlen=maxlen)
print("x_train shape:", x_train.shape)
print("x_test shape:", x_test.shape)

print("Build model...")
model = Sequential()
model.add(Embedding(max_features, 128))
model.add(LSTM(128, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation="sigmoid"))

# try using different optimizers and different optimizer configs
model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

print("Train...")
model.fit(x_train, y_train, batch_size=batch_size, epochs=10, validation_data=(x_test, y_test))
score, acc = model.evaluate(x_test, y_test, batch_size=batch_size)
print("Test score:", score)
print("Test accuracy:", acc)

import tensorflow as tf
import shap

@tf.function
def model_predict(x):
    return model(x)

# Create the explainer with the TF 2.x compatible API
explainer = shap.DeepExplainer(model_predict, x_train[:100])

# Explain predictions (returns an Explanation object)
shap_values = explainer(x_test[:10])

# transform the indexes to words
import numpy as np

word_index = imdb.get_word_index()
num2word = {}
for w in word_index.keys():
    num2word[word_index[w]] = w
x_test_words = np.stack([np.array([num2word.get(x, "NONE") for x in x_test[i]]) for i in range(10)])

# plot the explanation of the first prediction
# Note the model is "multi-output" because it is rank-2 but only has one column
shap.force_plot(explainer.expected_value[0], shap_values[0][0], x_test_words[0])

def preprocess_input(text):
    # Simple tokenizer: lowercase and split
    tokens = text.lower().split()
    token_ids = [word_index.get(word, 0) + 3 for word in tokens]  # +3 to match Keras offset
    return sequence.pad_sequences([token_ids], maxlen=maxlen)

while True:
    inp_str = input("Enter a string to classify: ")
    x_input = preprocess_input(inp_str)

    # Predict class
    pred = model.predict(x_input)[0][0]
    print(f"Predicted Sentiment Score: {pred:.4f} ({'Positive' if pred > 0.5 else 'Negative'})")

    # SHAP explanation
    shap_values = explainer.shap_values(x_input)
    tokens = [word for word in inp_str.lower().split()]
    shap.plots.text(shap.Explanation(values=shap_values[0][0], data=tokens, base_values=explainer.expected_value[0]))