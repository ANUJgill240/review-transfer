from pathlib import Path
import numpy as np

report = []
def result(label, number):
    assert np.isfinite(number)
    report.append(f"| {label} | {number:.4f} |")


import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from train import domains, metrics

torch.set_num_threads(2)
checkpoint = "distilbert/distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(checkpoint)
def inputs(texts):
    return tok(list(texts), padding=True, truncation=True, max_length=64, return_tensors="pt")

for domain, test in domains.items():
    torch.manual_seed(42)
    seen = {s.strip().lower() for s, _ in test}
    train_rows = [(s, int(y)) for name, rows in domains.items() if name != domain
                  for s,y in rows if s.strip().lower() not in seen]
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2,
                                                                use_safetensors=True)
    # Fine-tune the final transformer block and classifier on CPU.
    model.distilbert.requires_grad_(False)
    model.distilbert.transformer.layer[-1].requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
    model.train()
    for epoch in range(2):
        for ids in torch.randperm(len(train_rows)).split(16):
            texts, labels = zip(*(train_rows[i] for i in ids.tolist()))
            loss = model(**inputs(texts), labels=torch.tensor(labels)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0,len(test),32):
            batch = [s for s,_ in test[start:start+32]]
            predictions.extend(model(**inputs(batch)).logits.argmax(1).tolist())
    assert len(predictions) == len(test)
    result(domain+" TF-IDF macro F1", metrics[domain+" F1"])
    result(domain+" DistilBERT macro F1", f1_score([int(y) for _,y in test],predictions,average="macro"))
    del model, opt
description = "Each fold starts from [DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased). Only the final transformer block and classification head are fine-tuned, for two epochs on the other two domains. Exact overlaps with test reviews are excluded."
limits = "The 64-token limit may truncate long reviews. This reports one seed per fold and evaluates held-out domains. It does not replace the deployed local TF-IDF API."

assert len(report) >= 2
Path("EXPERIMENT.md").write_text(
    "# DistilBERT across review domains\n\n" + description + "\n\n| Measure | Value |\n|---|---:|\n" +
    "\n".join(report) + "\n\n" + limits +
    "\n\nReproduce from the repository root with Python 3.12. Install requirements.txt and experiment-requirements.txt, then run `python experiment.py` in a clean checkout. The original API remains available.\n", encoding="utf8")
