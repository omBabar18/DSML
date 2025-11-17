import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import joblib

# Load the dataset
data = pd.read_csv('../data/stock_data.csv')

# Assume the dataset has 'date' and 'price' columns
data['date'] = pd.to_datetime(data['date'])
data['days'] = (data['date'] - data['date'].min()).dt.days

X = data[['days']]
y = data['price']

# Train the Linear Regression model (Least Squares)
ls_model = LinearRegression()
ls_model.fit(X, y)

# Make predictions
y_pred = ls_model.predict(X)

# Evaluate the model
mse = mean_squared_error(y, y_pred)

print(f'Mean Squared Error: {mse}')
print(f'Coefficients: {ls_model.coef_}')
print(f'Intercept: {ls_model.intercept_}')

# Predict future prices (next 5 days)
future_days = np.array([[data['days'].max() + i] for i in range(1, 6)])
future_prices = ls_model.predict(future_days)

print('Future Price Predictions:')
for i, price in enumerate(future_prices, 1):
    print(f'Day {i}: {price}')

# Save the model
joblib.dump(ls_model, 'ls_model.pkl')
