from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
import joblib
import pandas as pd

app=FastAPI()
model=joblib.load('knn_velora.joblib')

class SensorInput(BaseModel):
    air_temp: Optional[float] = 28.0
    air_humidity: Optional[float] = 70.0
    soil_moisture: Optional[float] = 60.0
    light_percent: Optional[float] = 70.0
    
@app.post("/predict")
def predict_condition(data: SensorInput):
    input_df=pd.DataFrame([{
        'air_temp': data.air_temp if data.air_temp is not None else 28.0,
        'air_humidity': data.air_humidity if data.air_humidity is not None else 70.0,
        'soil_moisture': data.soil_moisture if data.soil_moisture is not None else 60.0,
        'light_percent': data.light_percent if data.light_percent is not None else 70.0,
    }])
    
    hasil_kelas=model.predict(input_df)[0]
    return {
        "kelas": hasil_kelas,
        "pump_active": hasil_kelas in ["Nyalain Pompa", "Darurat"],
        "fan_active": hasil_kelas in ["Nyalain Kipas", "Darurat"],
        "butuh_ai": hasil_kelas != "Aman"
    }