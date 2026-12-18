import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score

df = pd.read_csv("data/churn_clean.csv")
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
X = pd.get_dummies(df.drop("Churn", axis=1), drop_first=True)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
}

print("--- MODEL COMPARISON ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = round(accuracy_score(y_test, preds) * 100, 2)
    rec = round(recall_score(y_test, preds) * 100, 2)
    print(f"{name:32} | Accuracy: {acc}% | Recall: {rec}%")

best_model = models["Logistic Regression (Balanced)"]
joblib.dump(best_model, "churn_model.pkl")
joblib.dump(list(X.columns), "model_columns.pkl")
print("\nSaved churn_model.pkl and model_columns.pkl!")