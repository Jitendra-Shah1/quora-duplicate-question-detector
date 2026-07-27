import pickle
import os 
import sys
import pandas as pd


basedir=os.path.dirname(__file__)

# Ensure the model helper modules can be imported when loading the pickled pipeline.
sys.path.insert(0, os.path.join(basedir, 'model'))

model_path=os.path.join(basedir,"quora_final.pkl")
with open(model_path,"rb") as f:
    model=pickle.load(f)

def predict_question(question1:str,question2:str):
    df=pd.DataFrame([[question1,question2]],columns=["question1","question2"])

    model_prediction=model.predict(df)[0]
    predict_probability=model.predict_proba(df)[0][1]
    try:
        model_prediction=int(model_prediction)
        predict_probability=float(predict_probability)
    except Exception:
        try:
            model_prediction=model_prediction.item()
            predict_probability=predict_probability.item()
        except Exception:
            pass
    return {"prediction": model_prediction,
            "probability": predict_probability}