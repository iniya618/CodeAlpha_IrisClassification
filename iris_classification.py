import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix
os.makedirs("outputs", exist_ok=True)
iris = load_iris()
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)
df['species'] = iris.target
print("First 5 rows:")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nFlower Species:")
print(iris.target_names)
print("\nDataset Information:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe())
print("\nFlower Species Count:")
print(df["species"].value_counts())
df.iloc[:, :4].hist(figsize=(10,8))
plt.suptitle("Iris Flower Measurements")
plt.tight_layout()
plt.savefig("outputs/flower_visualization.png")
plt.show()
sns.scatterplot(
    data=df,
    x='petal length (cm)',
    y='petal width (cm)',
    hue='species',
)
plt.title("Petal Length vs Petal Width")
plt.savefig("outputs/petal_scatterplot.png")
plt.show()
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
x = df.drop('species', axis=1)
y = df['species']
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42,stratify=y
)
model = LogisticRegression(max_iter=200)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy *100, "%")
print("/nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted Species")
plt.ylabel("Actual Specis")
plt.title("Iris Flower  Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.show()
print("Confusion Matrix:")
print(cm)
print("\n--- Iris Flower Prediction ---")
sepal_length = float(input("Enter sepal length:"))
sepal_width = float(input("Enter sepal width:"))
petal_length = float(input("Enter petal length:"))
petal_width = float(input("Enter petal width:"))
new_flower = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]
prediction = model.predict(new_flower)
predicted_species = iris.target_names[prediction[0]]
print("\nPredicted Flower Species:", predicted_species)