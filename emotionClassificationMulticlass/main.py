import datasets
import pandas as pd
import transformers
import shap

"""load the emotion dataset"""

dataset = datasets.load_dataset("emotion", split="train")
data = pd.DataFrame({"text": dataset["text"], "emotion": dataset["label"]})

"""load the model and tokenizer<br>
look up transformers to completely get how they work
"""

tokenizer = transformers.AutoTokenizer.from_pretrained("nateraw/bert-base-uncased-emotion", use_fast=True)
model = transformers.AutoModelForSequenceClassification.from_pretrained("nateraw/bert-base-uncased-emotion") # add .cuda() if using cuda

"""build a pipeline object to do predictions"""

pred = transformers.pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=-1, # if no cuda = -1
    return_all_scores=True,
)
# return_all_scores=True for the pipeline so we can observe the modelâ€™s behavior for all classes, not just the top output.

explainer = shap.Explainer(pred)

while True:
    inp_str = input("Enter a string to classify: ")
    if inp_str.lower() in ["exit", "quit"]:
        break
    try:
        shap_values = explainer([inp_str])
        shap.plots.text(shap_values)
    except Exception as e:
        print(f"An error occurred: {e}")