import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.ensemble import RandomForestRegressor

## Load the dataset
data=pd.read_csv("sales_data.csv")

data['Date']=pd.to_datetime(data['Date'])

data['day']=data['Date'].dt.day
data['month']=data['Date'].dt.month
data['year']=data['Date'].dt.year
data['dayofweek']=data['Date'].dt.dayofweek

X=data[['day','month','year','dayofweek']]
y=data['Total Amount']

## Train test split
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

## Train the Model
model=RandomForestRegressor(n_estimators=100,max_depth=10,random_state=42)
model.fit(X_train,y_train)

# Predict the test data
prediction= model.predict(X_test)

## Evaluation
mae= mean_absolute_error(y_test, prediction)
r2=r2_score(y_test,prediction)

print("Model Performance")
print("Mean Absolute Error: ", mae)
print("R2 Score: ", r2)

# Save the trained model
pickle.dump(model,open("sales_model.pkl","wb"))

print("Model saved successfully")