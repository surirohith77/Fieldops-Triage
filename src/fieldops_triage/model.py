from pathlib import Path
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
ARTIFACT=Path("artifacts/category_model.joblib")
def build_model():
 return Pipeline([("tfidf",TfidfVectorizer(ngram_range=(1,2),min_df=1,strip_accents="unicode")),("classifier",LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42))])
def train_model(data_path,artifact=ARTIFACT):
 import pandas as pd
 df=pd.read_csv(data_path); model=build_model().fit(df.description,df.category); artifact=Path(artifact); artifact.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,artifact); return model
def load_model(artifact=ARTIFACT): return joblib.load(artifact)
SAFETY_TERMS=("smoke","fire","gas smell","carbon monoxide","sparks","electric shock","flooding")
def is_safety_escalation(description): return any(term in description.casefold() for term in SAFETY_TERMS)
def predict_one(model,description,review_threshold=.55):
 probabilities=model.predict_proba([description])[0]; idx=probabilities.argmax(); confidence=float(probabilities[idx]); safety=is_safety_escalation(description)
 return {"category":str(model.classes_[idx]),"confidence":round(confidence,4),"needs_review":confidence<review_threshold,"safety_escalation":safety,"note":"Demo heuristic only; contact emergency services for immediate danger." if safety else None}
