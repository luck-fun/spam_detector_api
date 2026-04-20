from catboost import CatBoostClassifier
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

import src.predict

app = FastAPI()

model = CatBoostClassifier()
model.load_model("spam_detector.cbm")


class Maintext(BaseModel):
    text: str


class PredResponce(BaseModel):
    is_spam: bool
    proba: float


@app.get("/")
async def main():
    return {"status": "ok"}


@app.post("/predict")
async def predict(text: Maintext):
    # df = pd.DataFrame({"v1": [text.text]})

    # pred = model.predict(df)[0]
    # ver = model.predict_proba(df)[0][1]

    # return PredResponce(is_spam=bool(pred), proba=float(ver))
    
    is_spam, probability = src.predict.predict(text.text)
    
    return PredResponce(is_spam=bool(is_spam), proba=float(probability))