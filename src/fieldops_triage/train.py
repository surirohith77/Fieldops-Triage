import argparse
from .model import train_model
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/demo_tickets.csv"); p.add_argument("--artifact",default="artifacts/category_model.joblib"); a=p.parse_args(); m=train_model(a.data,a.artifact); print(f"Trained {len(m.classes_)}-class model; saved to {a.artifact}")
if __name__=="__main__": main()
