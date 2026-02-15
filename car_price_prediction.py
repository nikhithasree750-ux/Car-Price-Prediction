# ==========================================
# CAR PRICE PREDICTION USING LINEAR REGRESSION
# ==========================================

# 1️⃣ Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ------------------------------------------
# 2️⃣ Load Dataset
# ------------------------------------------

try:
    df = pd.read_csv("car_price.csv")
    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: car_price.csv file not found!")
    exit()

print("🔹 First 5 Rows:\n")
print(df.head())

# ------------------------------------------
# 3️⃣ Basic Data Inspection
# ------------------------------------------

print("\n🔹 Dataset Information:\n")
print(df.info())

print("\n🔹 Missing Values:\n")
print(df.isnull().sum())

# ------------------------------------------
# 4️⃣ Data Cleaning
# ------------------------------------------

# Remove ID column (not useful for prediction)
if 'car_ID' in df.columns:
    df.drop('car_ID', axis=1, inplace=True)

# Convert categorical variables into numeric
df = pd.get_dummies(df, drop_first=True)

print("\n✅ Categorical columns converted successfully!")

# ------------------------------------------
# 5️⃣ Define Features and Target
# ------------------------------------------

X = df.drop('price', axis=1)
y = df['price']

# ------------------------------------------
# 6️⃣ Split Dataset
# ------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n✅ Data split into training and testing sets!")

# ------------------------------------------
# 7️⃣ Train Model
# ------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

print("\n✅ Model trained successfully!")

# ------------------------------------------
# 8️⃣ Make Predictions
# ------------------------------------------

y_pred = model.predict(X_test)

# ------------------------------------------
# 9️⃣ Model Evaluation
# ------------------------------------------

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\n📊 Model Performance:")
print(f"R² Score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Root Mean Squared Error: {rmse:.2f}")

# ------------------------------------------
# 🔟 Visualization
# ------------------------------------------

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         color='red')
plt.show()

# ------------------------------------------
# 1️⃣1️⃣ Feature Importance
# ------------------------------------------

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\n🔎 Top Influential Features:\n")
print(coefficients.head(10))

# ------------------------------------------
# 1️⃣2️⃣ Custom Prediction
# ------------------------------------------

print("\n🚗 Example Custom Prediction:")

sample_input = X_test.iloc[0:1]
predicted_price = model.predict(sample_input)

print(f"Predicted Price: {predicted_price[0]:.2f}")
# ==========================================
#  Custom User Prediction Section
# ==========================================

print("\n🔮 Predict Price For New Car")

try:
    sample = X.iloc[0:1].copy()

    print("\nUsing sample structure for prediction.")
    print("Enter new values below:\n")

    for column in X.columns:
        value = float(input(f"{column}: "))
        sample[column] = value

    prediction = model.predict(sample)
    print(f"\n💰 Estimated Car Price: {prediction[0]:.2f}")

except Exception as e:
    print("⚠️ Error in input:", e)
    import joblib

joblib.dump(model, "car_price_model.pkl")
print("\n✅ Model saved as car_price_model.pkl")