import pandas as pd
 
df = pd.read_csv("data/churn.csv")

print("--- DATA INFO ---")
print(df.info())

print("\n--- CHURN COUNT ---")
print(df["Churn"].value_counts())

blank_rows = df[df["TotalCharges"] == " "]
print("\n--- BLANK TOTAL CHARGES ---")
print("Total blank rows:", len(blank_rows))