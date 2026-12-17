# -*- coding: utf-8 -*-
"""Iris_Flower_Classification.ipynb
Original file is located at https://colab.research.google.com/drive/1fZOEFnJuh7UM-HKbge_t_Hc7O9TsOx49 """

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# load the dataset
df = pd.read_csv("Iris.csv")
df.head()

# look at the data
print(df.shape)
print(df.isnull().sum())
print(df["species"].value_counts())

# graph to compare the species
sns.pairplot(df, hue="species")
plt.savefig("pairplot.png")
plt.show()

# input and output columns
X = df.drop("species", axis=1)
y = df["species"]

# 80% data for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# train the model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# test the model
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# confusion matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.show()

