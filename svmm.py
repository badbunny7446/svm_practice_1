import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
data = load_breast_cancer()
X = data.data
Y = data.target
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

models = {
    'Linear SVM': SVC(kernel='linear'),
    'Polynomial SVM': SVC(kernel='poly', degree=3),
    'RBF SVM': SVC(kernel='rbf')
}
for name , model in models.items():
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    acc=accuracy_score(y_test,y_pred)
    print(f"{name} Accuracy is : {acc*100:.2f}%")

