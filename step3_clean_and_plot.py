import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/churn.csv")

df = df.drop("customerID", axis=1)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df["TotalCharges"] = df["TotalCharges"].fillna(0)

df.to_csv("data/churn_clean.csv", index=False)
print("Saved cleaned data! Missing values left:", df.isnull().sum().sum())

sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Which Contract Type Leaves the Most?")
plt.show()