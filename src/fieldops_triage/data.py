"""Generate clearly synthetic, reproducible demo tickets."""
import argparse, random
from pathlib import Path
import pandas as pd

TEMPLATES = {
 "plumbing": ["Water is leaking from the {place}", "The {place} drain is clogged", "No water comes from the {place}", "Pipe under the {place} is dripping", "Toilet in the {place} keeps running"],
 "electrical": ["The {place} outlet sparks when used", "Lights in the {place} flicker", "Power is out in the {place}", "A breaker trips in the {place}", "The {place} switch feels hot"],
 "heating_cooling": ["The {place} heater is not working", "Air conditioner in the {place} blows warm air", "Room in the {place} is too cold", "Thermostat in the {place} has stopped responding", "Heating unit in the {place} makes noise"],
 "appliance": ["The {place} refrigerator is not cooling", "Oven in the {place} will not turn on", "Washer in the {place} is not draining", "Dishwasher in the {place} leaks", "Dryer in the {place} will not start"],
 "structural": ["There is a crack in the {place} ceiling", "The {place} window will not close", "A section of {place} flooring is loose", "The {place} door frame is damaged", "Water stain appeared on the {place} wall"]}
PLACES = ["kitchen", "bathroom", "bedroom", "hallway", "unit"]
def generate(n_per_class=100, seed=42):
 rng=random.Random(seed); rows=[]
 for label, templates in TEMPLATES.items():
  for _ in range(n_per_class):
   text=rng.choice(templates).format(place=rng.choice(PLACES))
   if rng.random()<.35: text=rng.choice(["Please help: ","Since yesterday, ","Urgent, ","We noticed that "])+text.lower()
   rows.append({"description":text,"category":label})
 rng.shuffle(rows); return pd.DataFrame(rows)
def main():
 p=argparse.ArgumentParser(); p.add_argument("--output",default="data/demo_tickets.csv"); p.add_argument("--per-class",type=int,default=100); a=p.parse_args()
 path=Path(a.output); path.parent.mkdir(parents=True,exist_ok=True); generate(a.per_class).to_csv(path,index=False); print(f"Wrote {a.per_class*len(TEMPLATES)} synthetic examples to {path}")
if __name__=="__main__": main()
