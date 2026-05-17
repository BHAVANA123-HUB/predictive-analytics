import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("dataset/sales_dataset.csv")

# Show column names
print(data.columns)

# Convert date to datetime
data['date'] = pd.to_datetime(data['date'])

# Create numerical month index
data['month_number'] = range(1, len(data) + 1)

# Input and output
X = data[['month_number']]
y = data['sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predictions
predictions = model.predict(X)

# Accuracy
mae = mean_absolute_error(y, predictions)

print("\nModel Accuracy Error:", mae)

# Future prediction (next 3 months)
future_months = pd.DataFrame({
    'month_number': [len(data)+1, len(data)+2, len(data)+3]
})

future_predictions = model.predict(future_months)

print("\nFuture Sales Prediction:")
for i, sale in enumerate(future_predictions, start=1):
    print(f"Future Month {i}: {sale:.2f}")

# Graph
plt.figure(figsize=(10, 5))
plt.plot(data['month_number'], y, marker='o', label='Actual Sales')
plt.plot(data['month_number'], predictions, label='Predicted Trend')

plt.xlabel("Month Number")
plt.ylabel("Sales")
plt.title("Sales Forecast using Historical Data")
plt.legend()

plt.show()