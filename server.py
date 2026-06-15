"""
Server prediksi klasifikasi risiko pengemudi berbasis Random Forest.
Menerima input: alcohol_level (0-1), heart_rate (BPM)
Mengembalikan: kategori risiko + confidence score per kelas
"""

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Alkoloid AI Prediction API")

model = joblib.load("model_rf.pkl")

class PredictionInput(BaseModel):
    alcohol_level: float
    heart_rate: float

class PredictionOutput(BaseModel):
    risk_category: str
    confidence: float
    probabilities: dict

@app.post("/predict", response_model=PredictionOutput)
def predict(data: PredictionInput):
    X = np.array([[data.alcohol_level, data.heart_rate]])
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes = model.classes_

    proba_dict = {cls: float(p) for cls, p in zip(classes, proba)}
    confidence = float(max(proba))

    return PredictionOutput(
        risk_category=pred,
        confidence=confidence,
        probabilities=proba_dict
    )

@app.get("/")
def root():
    return {"status": "Alkoloid AI Prediction API is running"}
