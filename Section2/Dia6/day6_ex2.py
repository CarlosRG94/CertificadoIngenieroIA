from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#Load Dataset
data = fetch_california_housing()
X, y = data.data, data.target 

#Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Train logistic regression model
model = LinearRegression()
model.fit(X_train, y_train)

#Predict
y_predict = model.predict(X_test)

#Evaluate regression metrics
mae = mean_absolute_error(y_test, y_predict)
mse = mean_squared_error(y_test, y_predict)
r2 = r2_score(y_test, y_predict)

print(f"Mean absolute error(MAE): {mae:.2f}")
print(f"Mean Squared error(MAE): {mse:.2f}")
print(f"R2-Score(MAE): {r2:.2f}")