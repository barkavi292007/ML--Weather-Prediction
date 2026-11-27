# Implementation of Random Forest Algorithm for Weather Prediction
## AIM:
To write a program to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data using Random Forest Algorithm.

## Problem Statement and Dataset



## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm:
1. Import the required libraries such as Pandas and RandomForestClassifier.
2. Create a dataset containing temperature, humidity and weather conditions.
3. Separate the input features and target variable.
4. Train the Random Forest Classifier using the dataset.
5. Predict the weather condition and display the output. 

## Program:
```
/*
Program to implement the Random Forest Algorithm to predict daily temperature , PM2.5 pollution level and Energy based on environmental sensor data.
Developed by: BHARGAVI S
RegisterNumber: 212225230033 
*/
```
```
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Create dataset
data = {
    'Temperature': [25, 30, 20, 35, 28, 22, 32, 18, 27, 33],
    'Humidity': [80, 60, 90, 40, 70, 85, 50, 95, 75, 45],
    'Weather': ['Rainy', 'Sunny', 'Rainy', 'Sunny', 'Cloudy',
                'Rainy', 'Sunny', 'Rainy', 'Cloudy', 'Sunny']
}

df = pd.DataFrame(data)

print("Weather Dataset:")
print(df)

# Input and output
X = df[['Temperature', 'Humidity']]
y = df['Weather']

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
model.fit(X, y)

print("\nModel Training Completed Successfully")

# Predict weather
new_data = pd.DataFrame({
    'Temperature': [29],
    'Humidity': [65]
})

prediction = model.predict(new_data)

print("\nTemperature: 29")
print("Humidity: 65")
print("Predicted Weather:", prediction[0])
```
## Output:
<img width="637" height="430" alt="image" src="https://github.com/user-attachments/assets/9a75a6c3-cb1c-4c36-9cf2-2c66c0067149" />


## Result:
Thus, the Random Forest Algorithm was successfully implemented using Python to predict weather conditions based on temperature and humidity.
