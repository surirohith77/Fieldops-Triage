from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from .model import ARTIFACT,load_model,predict_one
app=FastAPI(title="FieldOps Triage API",version="0.1.0",description="Demo maintenance-ticket classifier; outputs require human review.")
class Ticket(BaseModel): description:str=Field(min_length=5,max_length=2000)
@app.get("/health")
def health(): return {"status":"ok","model_ready":ARTIFACT.exists()}
@app.post("/predict")
def predict(ticket:Ticket):
 if not ARTIFACT.exists(): raise HTTPException(status_code=503,detail="Model not trained. Run python -m fieldops_triage.train first.")
 return predict_one(load_model(),ticket.description)
