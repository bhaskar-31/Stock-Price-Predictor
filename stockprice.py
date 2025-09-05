# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load stock data (example: AAPL.csv with Date, Open, High, Low, Close, Volume)
# You can download from Yahoo Finance and save as CSV
data = pd.read_csv("AAPL.csv")

# Show first few rows
print(data.head())

# Use 'Close' price as target variable
data['Date'] = pd.to_datetime(data['Date'])
data['Days'] = (data['Date'] - data['Date'].min()).dt.days

X = np.array(data[['Days']])   # feature (time in days)
y = np.array(data['Close'])    # target (closing price)

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluate
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Plot results
plt.figure(figsize=(10,6))
plt.plot(data['Date'], y, label="Actual Price", color="blue")
plt.plot(data['Date'][len(X_train):], y_pred, label="Predicted Price", color="red")
plt.xlabel("Date")
plt.ylabel("Stock Price (USD)")
plt.title("Stock Price Prediction with Linear Regression")
plt.legend()
plt.show()
