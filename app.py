import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from datetime import timedelta

model=pickle.load(open("sales_model.pkl","rb"))

data=pd.read_csv("sales_data.csv")
data['Date']=pd.to_datetime(data['Date'])

st.title("Sales Forecasting using Machine Learning")
st.write("Predict future sales using historical data.")

if st.checkbox("Show Dataset"):
    st.write(data)

st.subheader("Sales Trend")

fig = plt.figure()
plt.plot(data['Date'], data['Total Amount'],marker='o')
plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Sales Trend Over Time")
st.pyplot(fig)

st.subheader("Predict Future Sales")

date_input=st.date_input("Select Date")
num_days=st.slider("Select number of future days",1,30,7)

day=date_input.day
month=date_input.month
year=date_input.year
dayofweek=date_input.weekday()

if st.button("Predict Sales"):
    future_dates=[]
    predictions=[]

    for i in range(num_days):
        future_date=date_input+timedelta(days=i)

        day=future_date.day
        month=future_date.month
        year=future_date.year
        dayofweek=future_date.weekday()

        pred=model.predict([[day,month,year,dayofweek]])

        future_dates.append(future_date)
        predictions.append(pred[0])

    future_df=pd.DataFrame({
        "Date":future_dates,
        "Predicted Sales":predictions
    })
    st.subheader("Future Predictions")
    st.write(future_df)

    
    st.subheader("Prediction Graph")
    data=data.sort_values('Date')
    fig=plt.figure(figsize=(10,5))

    plt.plot(data['Date'],data['Total Amount'],label="Actual Sales")

    plt.plot(future_dates,predictions,color='red',marker='o',label='Predicted Sales')

    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.title("Sales Prediction")
    plt.legend()

    st.pyplot(fig)