from sklearn.datasets import make_circles
import pandas as pd

X, y = make_circles(
    n_samples=500,
    noise=0.15,
    factor=0.5,
    random_state=42
)

df = pd.DataFrame(X, columns=["Feature1", "Feature2"])
df["Target"] = y



from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

models = {
    'Linear SVM': SVC(kernel='linear'),
    'Polynomial SVM': SVC(kernel='poly', degree=3),
    'RBF SVM': SVC(kernel='rbf')
}
for name , model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc=accuracy_score(y_test,y_pred)
    print(f"{name} Accuracy is : {acc*100:.2f}%")
print("\n")
for d in [2, 3, 4, 5]:
    model = SVC(kernel='poly', degree=d)
    model.fit(X_train, y_train)
    svm_pred = model.predict(X_test)
    acc = accuracy_score(y_test, svm_pred)
    print(f"Degree {d} : Accuracy: {acc*100:.2f}%")
print("\n")
for gama in [0.1, 1, 10, 100]:
    model = SVC(kernel='rbf', gamma=gama)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Gamma {gama} : Accuracy: {acc*100:.2f}%")
