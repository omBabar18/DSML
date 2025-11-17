import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
import joblib

# Load the dataset
data = pd.read_csv('../data/machine_data.csv')

# Assume the dataset has features for classification: sensor1, sensor2, sensor3 and target 'failure_type' (0: no failure, 1: type1, 2: type2)
# And for regression: time_to_failure

# Classification: Detect failure types
X_class = data[['sensor1', 'sensor2', 'sensor3']]
y_class = data['failure_type']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_class, y_class, test_size=0.2, random_state=42)

rf_classifier = RandomForestClassifier(random_state=42)
rf_classifier.fit(X_train_c, y_train_c)

y_pred_c = rf_classifier.predict(X_test_c)
print(f'Classification Accuracy: {accuracy_score(y_test_c, y_pred_c)}')

# Regression: Estimate time to failure
X_reg = data[['sensor1', 'sensor2', 'sensor3']]
y_reg = data['time_to_failure']

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

lr_regressor = LinearRegression()
lr_regressor.fit(X_train_r, y_train_r)

y_pred_r = lr_regressor.predict(X_test_r)
print(f'Regression MSE: {mean_squared_error(y_test_r, y_pred_r)}')

# Save models
joblib.dump(rf_classifier, 'rf_classifier.pkl')
joblib.dump(lr_regressor, 'lr_regressor.pkl')
