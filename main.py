import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
num_products = 5
num_days = 365
data = {
    'Product': np.repeat(np.arange(1, num_products + 1), num_days),
    'Date': pd.to_datetime(['2023-01-01'] * num_days * num_products) + pd.to_timedelta(np.tile(np.arange(num_days), num_products), unit='D'),
    'Sales': np.random.randint(10, 100, size=num_days * num_products),
    'LeadTime': np.random.randint(2, 7, size=num_days * num_products), #Lead Time in days
    'Demand': np.random.randint(5, 50, size=num_days * num_products) #Daily demand
}
df = pd.DataFrame(data)
#Adding some noise to simulate real-world scenarios
df['Sales'] += np.random.normal(0, 10, size=len(df))
df['Sales'] = df['Sales'].clip(lower=0) #Ensure no negative sales
# --- 2. Feature Engineering ---
df['MovingAverage'] = df.groupby('Product')['Sales'].transform(lambda x: x.rolling(window=30, min_periods=1).mean())
df['LeadTimeDemand'] = df['LeadTime'] * df['Demand']
# --- 3. Model Training (Linear Regression for simplicity) ---
X = df[['MovingAverage', 'LeadTimeDemand']]
y = df['Sales']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")
# --- 4. Visualization (Example: Sales vs. Moving Average) ---
plt.figure(figsize=(10, 6))
sns.scatterplot(x='MovingAverage', y='Sales', data=df)
plt.title('Sales vs. 30-Day Moving Average')
plt.xlabel('30-Day Moving Average')
plt.ylabel('Sales')
plt.grid(True)
plt.tight_layout()
output_filename = 'sales_vs_moving_average.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
# --- 5. Reorder Point Calculation (Illustrative Example) ---
# In a real-world scenario, this would involve more sophisticated methods 
# and consideration of safety stock.  This is a simplified example.
df['ReorderPoint'] = df['MovingAverage'] + 2 * df['MovingAverage'].std() #Simple example: Moving Average + 2*Standard Deviation
print("\nExample Reorder Points (Illustrative):")
print(df[['Product', 'Date', 'MovingAverage', 'ReorderPoint']].head())
#Note:  A more robust model would likely incorporate more features (e.g., seasonality, promotions, external factors), 
#more advanced forecasting techniques (e.g., ARIMA, Prophet), and a more sophisticated reorder point calculation.  
#This script serves as a simplified illustration of the process.