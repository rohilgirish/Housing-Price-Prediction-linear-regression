import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# Load Data
# Load Data
df = pd.read_csv('../Dataset/Housing.csv')

# Simple Linear Regression (Price vs Area)
X = df[['area']]
y = df['price']

# Split Data (Using random_state=50 for a stable split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)

# Build Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n--- SIMPLE LINEAR REGRESSION ---")
print(f"R² Score (Accuracy): {metrics.r2_score(y_test, y_pred)*100:.2f}%")
print(f"Mean Absolute Error: {metrics.mean_absolute_error(y_test, y_pred):.2f}")

# Plotting Regression Line
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Actual Data')
plt.plot(X_test, y_pred, color='red', linewidth=3, label='Regression Line')
plt.title('Simple Linear Regression: Price vs Area')
plt.xlabel('Area')
plt.ylabel('Price')
plt.legend()
plt.savefig('../Data Visualization/simple_regression_plot.png')
print("Saved: ../Data Visualization/simple_regression_plot.png")
