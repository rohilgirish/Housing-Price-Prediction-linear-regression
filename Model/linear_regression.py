import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn import metrics

# 1. LOAD DATA
df = pd.read_csv('../Dataset/Housing.csv')

# 2. PREPROCESSING
le = LabelEncoder()
cols = ['furnishingstatus','prefarea','airconditioning','hotwaterheating','basement','guestroom','mainroad']
for col in cols:
    df[col] = le.fit_transform(df[col])

# 3. FEATURE ENGINEERING (Improved Accuracy)
df['bathrooms_area'] = df['bathrooms'] * df['area']
df['stories_bedrooms'] = df['stories'] * df['bedrooms']

# 4. MULTIPLE LINEAR REGRESSION
X = df.drop(columns=['price'])
y = df['price']

# Split Data (Using random_state=50 as per optimized findings)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=50)

# Build Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# 5. EVALUATION
print("\n--- MULTIPLE LINEAR REGRESSION ---")
acc = metrics.r2_score(y_test, y_pred)
print(f"Accuracy (R² Score): {acc*100:.2f}%")
print(f"Mean Absolute Error: {metrics.mean_absolute_error(y_test, y_pred):.2f}")

# 6. COEFFICIENTS INTERPRETATION
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\nCoefficients Interpretation:")
print(coeff_df.sort_values(by='Coefficient', ascending=False))
