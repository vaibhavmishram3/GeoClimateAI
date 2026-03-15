import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import joblib

data = pd.read_csv("climate_change_impact_on_agriculture_2024.csv")

# --------------------------
# Temperature Prediction
# --------------------------

temp_features = [
    "CO2_Emissions_MT",
    "Total_Precipitation_mm",
    "Extreme_Weather_Events",
    "Soil_Health_Index"
]

X_temp = data[temp_features]
y_temp = data["Average_Temperature_C"]

temp_model = RandomForestRegressor()
temp_model.fit(X_temp, y_temp)

joblib.dump(temp_model, "temperature_model.pkl")

# --------------------------
# Crop Yield Prediction
# --------------------------

crop_features = [
    "Average_Temperature_C",
    "Total_Precipitation_mm",
    "Soil_Health_Index"
]

X_crop = data[crop_features]
y_crop = data["Crop_Yield_MT_per_HA"]

crop_model = RandomForestRegressor()
crop_model.fit(X_crop, y_crop)

joblib.dump(crop_model, "crop_model.pkl")

# --------------------------
# Extreme Weather Detection
# --------------------------

data["Extreme_Risk"] = data["Extreme_Weather_Events"] > 5

extreme_features = [
    "CO2_Emissions_MT",
    "Average_Temperature_C",
    "Total_Precipitation_mm"
]

X_extreme = data[extreme_features]
y_extreme = data["Extreme_Risk"]

extreme_model = RandomForestClassifier()
extreme_model.fit(X_extreme, y_extreme)

joblib.dump(extreme_model, "extreme_model.pkl")

print("Models trained successfully")
