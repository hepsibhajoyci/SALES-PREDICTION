import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


df = pd.read_csv("Advertising.csv")

# Remove unwanted column if present
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

print("First Five Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())


df.drop_duplicates(inplace=True)

print("\nStatistical Summary")
print(df.describe())

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()
sns.pairplot(df)
plt.show()
plt.figure(figsize=(7,5))
sns.histplot(df["Sales"], bins=20, kde=True, color="green")
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.show()
plt.figure(figsize=(6,4))
sns.scatterplot(x=df["TV"], y=df["Sales"])
plt.title("TV Advertising vs Sales")
plt.show()
plt.figure(figsize=(6,4))
sns.scatterplot(x=df["Radio"], y=df["Sales"])
plt.title("Radio Advertising vs Sales")
plt.show()
plt.figure(figsize=(6,4))
sns.scatterplot(x=df["Newspaper"], y=df["Sales"])
plt.title("Newspaper Advertising vs Sales")
plt.show()
plt.figure(figsize=(8,5))
sns.boxplot(data=df[["TV","Radio","Newspaper"]])
plt.title("Advertising Spend")
plt.show()


X = df[["TV","Radio","Newspaper"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)


print("\nModel Performance")

print("Mean Absolute Error :", mean_absolute_error(y_test, y_pred))

print("Mean Squared Error :", mean_squared_error(y_test, y_pred))

print("Root Mean Squared Error :", np.sqrt(mean_squared_error(y_test, y_pred)))

print("R2 Score :", r2_score(y_test, y_pred))


plt.figure(figsize=(7,6))

plt.scatter(y_test, y_pred, color="blue")

plt.xlabel("Actual Sales")

plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.plot(
    [y.min(), y.max()],
    [y.min(), y.max()],
    color="red"
)

plt.show()

importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
})

print("\nFeature Importance")
print(importance)

plt.figure(figsize=(6,4))

sns.barplot(
    x="Feature",
    y="Coefficient",
    data=importance
)

plt.title("Advertising Impact on Sales")

plt.show()
future_data = pd.DataFrame({
    "TV":[250],
    "Radio":[40],
    "Newspaper":[30]
})

future_prediction = model.predict(future_data)

print("\nFuture Sales Prediction")

print("TV Budget :", future_data["TV"][0])

print("Radio Budget :", future_data["Radio"][0])

print("Newspaper Budget :", future_data["Newspaper"][0])

print("Predicted Sales :", round(future_prediction[0],2))

print("\nRegression Equation")

print("Sales =")

print(round(model.intercept_,2),
      "+",
      round(model.coef_[0],4),"*TV +",
      round(model.coef_[1],4),"*Radio +",
      round(model.coef_[2],4),"*Newspaper")

print("\nBusiness Insights")

print("1. TV advertising has the highest impact on sales.")

print("2. Radio advertising positively affects sales.")

print("3. Newspaper advertising contributes the least.")

print("4. Increasing TV and Radio budgets can improve sales.")

print("5. The regression model can forecast future sales based on advertising budgets.")

print("\nProject Completed Successfully.")