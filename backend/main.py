from fastapi import FastAPI
from fastapi.responses import JSONResponse
import os
import sys
import pickle
from Schema.userinput import Question
from Schema.response_verify import PredictionResponse
from model.prediction import predict_question 

app=FastAPI()


@app.get("/")
def home():
    return {"message":"Welcome to Quora Duplicate Question Detection API"}


@app.post("/predict",response_model=PredictionResponse)
def predict(question:Question):
    question1=question.question1
    question2=question.question2
    prediction=predict_question(question1,question2)
    try:
        return prediction
    except Exception as e:
        return JSONResponse(status_code=500,content={"error":str(e)})


    




