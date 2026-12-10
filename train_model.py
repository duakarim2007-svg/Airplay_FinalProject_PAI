import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

data = pd.read_csv("gestures.csv")
print(data["label"].value_counts())

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

best_name = None
best_acc = 0
best_model = None

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    print(name, "accuracy:", round(acc * 100, 2), "%")
    if acc > best_acc:
        best_acc = acc
        best_name = name
        best_model = model

print()
print("Best model:", best_name)
print(classification_report(y_test, best_model.predict(X_test)))

ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test)
plt.title("Confusion Matrix - " + best_name)
plt.savefig("confusion_matrix.png")

with open("gesture_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("model saved as gesture_model.pkl")
plt.show()