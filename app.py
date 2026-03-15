import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import joblib

st.set_page_config(page_title="GeoClimate AI", layout="wide")

st.title("🌍 GeoClimate AI Climate Intelligence Dashboard")

# -------------------------
# Load Dataset
# -------------------------

data = pd.read_csv("climate_change_impact_on_agriculture_2024.csv")

temp_model = joblib.load("temperature_model.pkl")
crop_model = joblib.load("crop_model.pkl")
extreme_model = joblib.load("extreme_model.pkl")

# -------------------------
# GLOBAL CLIMATE MAP
# -------------------------

st.header("🌍 Global Climate Visualization")

map_data = data.groupby("Country")["Average_Temperature_C"].mean().reset_index()

fig = px.choropleth(
    map_data,
    locations="Country",
    locationmode="country names",
    color="Average_Temperature_C",
    color_continuous_scale="Turbo",
    title="Average Temperature by Country"
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------
# LIVE WEATHER
# -------------------------

st.header("🌦 Live Weather Data")

API_KEY = "7fbed285b51bde0917c0341e907f2960"

cities = [
    "London",
    "New York",
    "Delhi",
    "Tokyo",
    "Sydney",
    "Paris",
    "Dubai",
    "Beijing"
]

weather_data = []

for city in cities:

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url).json()

    weather_data.append({
        "City": city,
        "Temperature": response["main"]["temp"],
        "Latitude": response["coord"]["lat"],
        "Longitude": response["coord"]["lon"]
    })

weather_df = pd.DataFrame(weather_data)

fig2 = px.scatter_geo(
    weather_df,
    lat="Latitude",
    lon="Longitude",
    color="Temperature",
    size="Temperature",
    hover_name="City",
    projection="orthographic",
    title="Live Global Weather"
)

st.plotly_chart(fig2)

# -------------------------
# CLIMATE TREND
# -------------------------

st.header("📊 Climate Trend Analysis")

country = st.selectbox("Select Country", data["Country"].unique())

filtered = data[data["Country"] == country]

trend = filtered.groupby("Year")["Average_Temperature_C"].mean().reset_index()

fig3 = px.line(
    trend,
    x="Year",
    y="Average_Temperature_C",
    markers=True,
    title="Temperature Trend"
)

st.plotly_chart(fig3)

# -------------------------
# AI TEMPERATURE PREDICTION
# -------------------------

st.header("🤖 AI Future Temperature Prediction")

co2 = st.slider("CO2 Emissions", 0, 1000, 200)
rain = st.slider("Precipitation", 0, 5000, 1000)
extreme = st.slider("Extreme Events", 0, 20, 3)
soil = st.slider("Soil Health Index", 0.0, 1.0, 0.5)

if st.button("Predict Temperature"):

    prediction = temp_model.predict([[co2, rain, extreme, soil]])

    st.success(f"Predicted Temperature: {prediction[0]:.2f} °C")

# -------------------------
# EXTREME WEATHER ALERT
# -------------------------

st.header("🔥 Extreme Weather Alerts")

# predict temperature first
pred_temp = temp_model.predict([[co2, rain, extreme, soil]])

if st.button("Check Extreme Risk"):

    risk = extreme_model.predict([[co2, pred_temp[0], rain]])

    if risk[0]:
        st.error("⚠ Extreme Weather Risk Detected")
    else:
        st.success("Weather Conditions Normal")

# -------------------------
# CROP YIELD PREDICTION
# -------------------------

st.header("🌱 Crop Yield Prediction")

temp = st.slider("Temperature", -10.0, 50.0, 25.0)
precip = st.slider("Rainfall", 0, 5000, 1000)
soil_health = st.slider("Soil Health Index", 0.0, 1.0, 0.6)

if st.button("Predict Crop Yield"):

    crop = crop_model.predict([[temp, precip, soil_health]])

    st.success(f"Predicted Crop Yield: {crop[0]:.2f} MT/HA")
