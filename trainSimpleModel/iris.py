import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score
plt.style.use('ggplot')

df = pd.read_csv("Iris.csv")

print("Printing df.head: \n {} \n\n".format(df.head()))
print("Printing df.describe: \n {} \n\n".format(df.describe()))

#print("Generating Sepal Width & Length Graph...")
sns.FacetGrid(df, hue="Species").map(plt.scatter, "SepalLengthCm", "SepalWidthCm").add_legend()
plt.show()

#print("Generating Petal Width & Length Graph...")
sns.FacetGrid(df, hue="Species").map(plt.scatter, "PetalLengthCm", "PetalWidthCm").add_legend()
plt.show()

#I notice that Petal Width and length creates nice clusters for each species of iris
labels = np.asarray(df.Species) #gets all 150 labels (one of the 3 species)

le = LabelEncoder()
le.fit(labels)

labels = le.transform(labels) #basically gives each species a number instead of string

df_selected = df.drop(['SepalLengthCm', 'SepalWidthCm', "Id", "Species"], axis=1) #keep only petal width and length

df_features = df_selected.to_dict(orient='records') # make df_selected to dict

vec = DictVectorizer()
features = vec.fit_transform(df_features).toarray()
print("Splitting data; 80% train 20% test")
features_train, features_test, labels_train, labels_test = train_test_split(features, labels, test_size=0.20, random_state=42) #splitting data to train and test

print("\nTraining Random Forest Classifier")
clf = RandomForestClassifier()
clf.fit(features_train, labels_train) #Training Model

print("\nTesting Classifier with test data")
test = clf.score(features_test, labels_test)
print("Test Accuracy: {}".format(test))

print("\nTesting Classifier with train data")
test = clf.score(features_train, labels_train)
print("Test Accuracy: {}".format(test))

pred = clf.predict(features_test)

precision = precision_score(labels_test, pred, average="weighted")
recall = recall_score(labels_test, pred, average="weighted")

print ("Precision:", precision) # Precision: 0.98125
print ("Recall:", recall) # Recall: 0.98

print("Testing with new flowers: [1.5,0.6], [3,1.4], [6,2]")
test_flowers = [[1.5, 0.6], [3, 1.4], [6, 2]]
class_codes = clf.predict(test_flowers)
decoded_classes = le.inverse_transform(class_codes)
print(decoded_classes)