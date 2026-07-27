from pydantic import BaseModel,Field
from typing import Annotated

class PredictionResponse(BaseModel):
    prediction: Annotated[int, Field(..., description="Prediction Result",example=1)]
    probability: Annotated[float, Field(..., description="Probability of the prediction",example=0.85)]
    
                                     