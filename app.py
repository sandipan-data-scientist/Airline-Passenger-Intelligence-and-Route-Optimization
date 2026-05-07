# This is the FastAPI application code

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

app = FastAPI(title="Airline Intelligence API", version="1.0")

# Load models at startup (not per-request — for efficiency)
xgb_flight = joblib.load("xgb_flight_model.pkl")
scaler_flight = joblib.load("scaler_flight.pkl")
xgb_roi = joblib.load("xgb_roi_model.pkl")
scaler_roi = joblib.load("scaler_xgb.pkl")
sarima = SARIMAXResults.load("sarima_model.pkl")


# Request schema for flight delay prediction
class FlightInput(BaseModel):
    age: float
    gender_code: int             # 1=Male, 0=Female
    month: int
    day_of_week: int             # 0=Monday, 6=Sunday
    quarter: int
    is_weekend: int              # 1 or 0
    departure_country_freq: float
    nationality_freq: float
    continent_code: int          # 0=NAM, 1=EU, 2=AS, 3=AF, 4=SAM, 5=OC


# Request schema for ROI prediction
class ROIInput(BaseModel):
    total_passengers: float
    unique_routes: float
    unique_nationalities: float
    avg_age: float
    weekend_share: float
    cancelled_share: float
    delayed_share: float
    on_time_share: float


@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Airline Intelligence API is running"}


@app.post("/predict/flight-status")
def predict_flight_status(data: FlightInput):
    features = np.array([[
        data.age, data.gender_code, data.month, data.day_of_week,
        data.quarter, data.is_weekend, data.departure_country_freq,
        data.nationality_freq, data.continent_code
    ]])
    features_scaled = scaler_flight.transform(features)
    prediction = xgb_flight.predict(features_scaled)[0]
    probability = xgb_flight.predict_proba(features_scaled)[0].tolist()
    label_map = {0: "On Time", 1: "Delayed", 2: "Cancelled"}
    return {
        "predicted_status": label_map[int(prediction)],
        "probabilities": {
            "On Time": round(probability[0], 4),
            "Delayed": round(probability[1], 4),
            "Cancelled": round(probability[2], 4)
        }
    }


@app.post("/predict/roi")
def predict_roi(data: ROIInput):
    features = np.array([[
        data.total_passengers, data.unique_routes, data.unique_nationalities,
        data.avg_age, data.weekend_share, data.cancelled_share,
        data.delayed_share, data.on_time_share
    ]])
    features_scaled = scaler_roi.transform(features)
    prediction = xgb_roi.predict(features_scaled)[0]
    probability = xgb_roi.predict_proba(features_scaled)[0].tolist()
    return {
        "roi_potential": "High" if int(prediction) == 1 else "Low",
        "confidence": round(max(probability), 4)
    }


@app.get("/forecast/monthly")
def get_forecast(steps: int = 6):
    forecast = sarima.get_forecast(steps=steps)
    mean = forecast.predicted_mean.tolist()
    ci = forecast.conf_int()
    return {
        "forecast_months": steps,
        "predicted_values": [round(v, 0) for v in mean],
        "confidence_intervals": [
            {"lower": round(ci.iloc[i, 0], 0), "upper": round(ci.iloc[i, 1], 0)}
            for i in range(steps)
        ]
    }