# House Price Prediction with Visualizations

# 1. Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # for heatmap
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Load dataset
data = pd.read_csv("house_data.csv")
print("Dataset loaded successfully!\n")
print(data)

# 3. Select features and target
X = data[['bedrooms', 'bathrooms', 'sqft_living', 'location']]
y = data['price']

# 4. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate the model
print("\nModel Performance:")
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 8. Visualization

# 8a. Bar chart: Average price by bedrooms
avg_price_bedrooms = data.groupby('bedrooms')['price'].mean()
avg_price_bedrooms.plot(kind='bar', color='skyblue')
plt.title("Average House Price by Bedrooms")
plt.xlabel("Number of Bedrooms")
plt.ylabel("Average Price")
plt.show()

# 8b. Scatter plot: Price vs Square Footage
plt.scatter(data['sqft_living'], data['price'], color='green')
plt.title("House Price vs Square Footage")
plt.xlabel("Square Footage")
plt.ylabel("Price")
plt.show()

# 8c. Heatmap: Correlation between features
corr = data.corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# 9. Predict price for a new sample house
sample_house = pd.DataFrame([[3, 2, 1800, 1]], columns=['bedrooms','bathrooms','sqft_living','location'])
predicted_price = model.predict(sample_house)
print("\nPredicted price for sample house:", predicted_price[0])
