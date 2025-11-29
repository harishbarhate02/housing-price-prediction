import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
import pickle

# load dataset
data = pd.read_csv('Housing.csv')
data.columns = data.columns.str.strip()

# display summary of the dataset
print(data.head())
print(data.info())
print(data.describe())

# Define features and target
X = data.drop('price', axis=1)
y = data['price']

# Define categorical columns
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
furnishing_col = ['furnishingstatus']

# Create preprocessor
# Binary columns: 'yes'/'no' -> we can use OrdinalEncoder
# Furnishing status: OneHotEncoder
# Numerical columns: StandardScaler (optional but good practice for linear models)

numerical_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('binary', OrdinalEncoder(categories=[['no', 'yes']] * len(binary_cols)), binary_cols),
        ('cat', OrdinalEncoder(categories=[['unfurnished', 'semi-furnished', 'furnished']]), furnishing_col)
    ],
    remainder='passthrough' 
)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models with pipelines
models = {
    'Linear Regression': Pipeline([('preprocessor', preprocessor), ('regressor', LinearRegression())]),
    'Ridge Regression': Pipeline([('preprocessor', preprocessor), ('regressor', Ridge(alpha=1.0))]),
    'Lasso Regression': Pipeline([('preprocessor', preprocessor), ('regressor', Lasso(alpha=1.0))]),
    'Random Forest': Pipeline([('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
}

results = {}

print("\nModel Evaluation:")
for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    results[name] = r2
    print(f'{name} - Mean squared error: {mse:.2f}')
    print(f'{name} - R2 score: {r2:.4f}')

# Select best model
best_model_name = max(results, key=results.get)
best_pipeline = models[best_model_name]
print(f'\nBest Model: {best_model_name} with R2 score: {results[best_model_name]:.4f}')

# Save the entire pipeline
model_file = 'model.pkl'
with open(model_file, 'wb') as file:
    pickle.dump(best_pipeline, file)
print(f'Best pipeline ({best_model_name}) saved to {model_file}')

# Visualize actual vs predicted for best model
plt.figure(figsize=(10, 6))
plt.scatter(y_test, best_pipeline.predict(X_test))
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title(f'Actual vs Predicted Prices ({best_model_name})')
# plt.show()

# sns.pairplot(data)
# plt.show()
