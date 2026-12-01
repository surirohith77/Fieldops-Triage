from fieldops_triage.data import generate
from fieldops_triage.model import build_model,is_safety_escalation,predict_one
def test_demo_data_is_reproducible(): assert generate(3).equals(generate(3))
def test_safety_heuristic():
 assert is_safety_escalation("There is a gas smell in the hallway")
 assert not is_safety_escalation("The refrigerator is not cooling")
def test_prediction_shape():
 df=generate(12); model=build_model().fit(df.description,df.category); result=predict_one(model,"Water is leaking under the kitchen sink")
 assert result["category"] in set(df.category); assert 0<=result["confidence"]<=1; assert isinstance(result["needs_review"],bool)
