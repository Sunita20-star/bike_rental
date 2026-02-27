import streamlit as st
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

st.title("🚴 Bike Rental Forecast App")

# Load dataset
df = pd.read_csv("bike_rental.csv")

# Convert date
df['dteday'] = pd.to_datetime(df['dteday'])

# Prepare for Prophet
prophet_df = df[['dteday', 'cnt']]
prophet_df.columns = ['ds', 'y']

# Train model
model = Prophet()
model.fit(prophet_df)

# Slider for forecast days
days = st.slider("Select number of days to forecast", 7, 365, 30)

# Create future dataframe
future = model.make_future_dataframe(periods=days)

# Predict
forecast = model.predict(future)

# Plot
fig = model.plot(forecast)
st.pyplot(fig)