"""Train a simple classifier on Iris and save it to model.pkl."""
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

MODEL_PATH = Path(__file__).parent / "model.pkl"

iris = load_iris()
X = iris.data
y = iris.target_names[iris.target]  # class names: setosa / versicolor / virginica

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
print(f"Test accuracy: {model.score(X_test, y_test):.2f}")

joblib.dump(model, MODEL_PATH)
print(f"Model saved to {MODEL_PATH.name}")
