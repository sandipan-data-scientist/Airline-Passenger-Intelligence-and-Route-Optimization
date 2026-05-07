# Airline Intelligence — End-to-End Data Science Project

## What This Project Does

This project analyses airline passenger data to:
1. Forecast monthly passenger footfall using SARIMA and Prophet.
2. Identify underserved routes for connecting flight opportunities.
3. Cluster passengers by nationality and geographic profile using K-Means.
4. Predict aviation investment ROI by country using XGBoost.
5. Predict individual flight delay or cancellation using XGBoost.

All insights are served through a REST API built with FastAPI and containerised with Docker.

## Project Structure
airline-project/
app/
main.py               FastAPI application
Airline_Dataset.csv       Raw data
notebook.ipynb            Full analysis notebook
xgb_flight_model.pkl      Trained flight status model
xgb_roi_model.pkl         Trained ROI prediction model
scaler_flight.pkl         Scaler for flight model
scaler_xgb.pkl            Scaler for ROI model
sarima_model.pkl          Trained SARIMA time series model
Dockerfile
docker-compose.yml
requirements.txt
README.md

## How to Run the Notebook

1. Create and activate a virtual environment.
2. Install dependencies: pip install -r requirements.txt
3. Open the notebook: jupyter notebook notebook.ipynb
4. Run all cells from top to bottom.

## How to Build and Run the Docker Container

Step 1: Make sure Docker Desktop is installed and running.

Step 2: Build the Docker image.
    docker build -t airline-api .

Step 3: Run the container.
    docker run -d -p 8000:8000 --name airline_api airline-api

Or using docker-compose:
    docker-compose up --build -d

Step 4: The API is now running at http://localhost:8000

Step 5: Access the interactive API documentation at http://localhost:8000/docs
    This shows all endpoints with example inputs and lets you test from the browser.

## API Endpoints

GET /health
    Returns status check. No input needed.

POST /predict/flight-status
    Input: JSON with passenger and flight features.
    Output: Predicted status (On Time / Delayed / Cancelled) and probabilities.
    
    Example:
    curl -X POST http://localhost:8000/predict/flight-status \
         -H "Content-Type: application/json" \
         -d '{"age":35, "gender_code":1, "month":6, "day_of_week":2,
              "quarter":2, "is_weekend":0, "departure_country_freq":4500,
              "nationality_freq":8000, "continent_code":0}'

POST /predict/roi
    Input: JSON with country-level aggregated statistics.
    Output: ROI label (High / Low) and confidence score.
    
    Example:
    curl -X POST http://localhost:8000/predict/roi \
         -H "Content-Type: application/json" \
         -d '{"total_passengers":5000, "unique_routes":120,
              "unique_nationalities":45, "avg_age":38,
              "weekend_share":0.3, "cancelled_share":0.25,
              "delayed_share":0.3, "on_time_share":0.45}'

GET /forecast/monthly?steps=6
    Returns SARIMA forecast for the next N months (default 6).
    
    Example:
    curl http://localhost:8000/forecast/monthly?steps=6

## How to Stop the Container

    docker stop airline_api
    docker rm airline_api

Or:
    docker-compose down

## Retraining the Models

If you get new data:
1. Add it to the CSV.
2. Re-run the full notebook.
3. The .pkl files will be overwritten with the retrained models.
4. Rebuild the Docker image: docker-compose up --build -d