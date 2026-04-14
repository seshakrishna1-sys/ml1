import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("cars.csv")

# Drop unnecessary column
if "name" in df.columns:
    df.drop("name", axis=1, inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in ["fuel", "seller_type", "transmission", "owner"]:
    df[col] = le.fit_transform(df[col])

# Features and target
X = df.drop("selling_price", axis=1)
y = df["selling_price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (better than Linear Regression)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Mean Absolute Error (MAE):", mean_absolute_error(y_test, y_pred))

if len(y_test) > 1:
    print("R2 Score:", r2_score(y_test, y_pred))
else:
    print("R2 Score: Not enough test data")

# Feature Importance (extra marks 💯)
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:\n", importance)

# Predict custom input (SAFE way)
sample = pd.DataFrame([[2017, 40000, 1, 0, 1, 0]], columns=X.columns)

predicted_price = model.predict(sample)
print("\nPredicted Price:", predicted_price[0])