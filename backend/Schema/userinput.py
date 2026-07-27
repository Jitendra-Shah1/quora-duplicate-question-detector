from pydantic import BaseModel,Field
from typing import Annotated

class Question(BaseModel):
    question1: Annotated[str, Field(..., description="First Question", example="What is the capital of Nepal?")]
    question2: Annotated[str, Field(..., description="Second Question", example="Who is  the prime minister of Nepal?")]