import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

# Step 1: Generate synthetic data (mimicking real California Housing)
np.random.seed(42)  # For reproducibility
n_samples = 1000  # Small size for demo; real dataset has ~20k
longitude = np.random.uniform(-124.3, -114.3, n_samples)
latitude = np.random.uniform(32.5, 41.95, n_samples)
housing_median_age = np.random.randint(1, 53, n_samples)
total_rooms = np.random.randint(2, 20000, n_samples)
total_bedrooms = np.random.randint(1, 4000, n_samples).astype(float)
# Add some missing values (NaNs) to simulate real data issues
total_bedrooms[np.random.choice(n_samples, 20)] = np.nan
population = np.random.randint(3, 20000, n_samples)
households = np.random.randint(1, 4000, n_samples)
median_income = np.random.uniform(0.5, 15, n_samples)
ocean_proximity = np.random.choice(['<1H OCEAN', 'INLAND', 'ISLAND', 'NEAR BAY', 'NEAR OCEAN'], n_samples)
# Synthetic target: Linear combo + noise (clipped to realistic range)
median_house_value = (50000 * median_income - 1000 * latitude - 500 * longitude + 100 * housing_median_age + np.random.normal(0, 20000, n_samples))
median_house_value = np.clip(median_house_value, 15000, 500000)

# Create DataFrame using Pandas for structured data handling
data = {
    'longitude': longitude,
    'latitude': latitude,
    'housing_median_age': housing_median_age,
    'total_rooms': total_rooms,
    'total_bedrooms': total_bedrooms,
    'population': population,
    'households': households,
    'median_income': median_income,
    'ocean_proximity': ocean_proximity,
    'median_house_value': median_house_value
}
df = pd.DataFrame(data)

# Step 2: Explore Data
print('Dataset shape:', df.shape)
print(df.head())  # First few rows
print(df.describe())  # Statistical summary

# Visualization 1: Scatter plot of location colored by house value
plt.figure(figsize=(10, 6))
plt.scatter(df['longitude'], df['latitude'], c=df['median_house_value'], cmap='coolwarm', alpha=0.5)
plt.colorbar(label='Median House Value')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.title('Housing Prices by Location')
plt.show()

# Visualization 2: Histogram of median house values
plt.figure(figsize=(10, 6))
plt.hist(df['median_house_value'], bins=50, color='skyblue', edgecolor='black')
plt.xlabel('Median House Value')
plt.ylabel('Frequency')
plt.title('Distribution of Median House Values')
plt.show()

# Step 3: Preprocess
# Fill missing values in total_bedrooms with mean using Pandas
df['total_bedrooms'] = df['total_bedrooms'].fillna(df['total_bedrooms'].mean())
# One-hot encode categorical feature (ocean_proximity)
df = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)
# Features (X) and target (y)
X = df.drop('median_house_value', axis=1).astype(float)
y = df['median_house_value']
# Add constant for intercept in linear regression
X = sm.add_constant(X)

# Step 4: Split into train/test (80/20)
train_size = int(0.8 * len(df))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Step 5: Train Model (Linear Regression)
model = sm.OLS(y_train, X_train)
results = model.fit()
print(results.summary())  # Model details

# Step 6: Predict and Evaluate
y_pred = results.predict(X_test)
mae = np.mean(np.abs(y_test - y_pred))
rmse = np.sqrt(np.mean((y_test - y_pred)**2))
print('MAE:', mae)
print('RMSE:', rmse)

# Visualization 3: Actual vs Predicted values
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='green')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')  # Diagonal line for perfect predictions
plt.xlabel('Actual Median House Value')
plt.ylabel('Predicted Median House Value')
plt.title('Actual vs Predicted House Values')
plt.show()