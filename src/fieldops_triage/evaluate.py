import argparse
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,classification_report,f1_score
from sklearn.model_selection import train_test_split
from .model import build_model
def evaluate(data_path):
 df=pd.read_csv(data_path); xt,xv,yt,yv=train_test_split(df.description,df.category,test_size=.25,random_state=42,stratify=df.category)
 baseline=DummyClassifier(strategy="most_frequent").fit(xt.to_frame(),yt); model=build_model().fit(xt,yt); bp=baseline.predict(xv.to_frame()); mp=model.predict(xv)
 return {"n_train":len(xt),"n_test":len(xv),"baseline_accuracy":round(accuracy_score(yv,bp),4),"baseline_macro_f1":round(f1_score(yv,bp,average="macro",zero_division=0),4),"model_accuracy":round(accuracy_score(yv,mp),4),"model_macro_f1":round(f1_score(yv,mp,average="macro"),4),"report":classification_report(yv,mp,zero_division=0)}
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/demo_tickets.csv"); r=evaluate(p.parse_args().data); print(f"Split: {r['n_train']} train / {r['n_test']} test"); print(f"Majority baseline accuracy={r['baseline_accuracy']:.3f}, macro-F1={r['baseline_macro_f1']:.3f}"); print(f"TF-IDF + LogisticRegression accuracy={r['model_accuracy']:.3f}, macro-F1={r['model_macro_f1']:.3f}"); print(r["report"])
if __name__=="__main__": main()
