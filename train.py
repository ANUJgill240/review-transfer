from pathlib import Path
import csv
import hashlib
import json
import urllib.request
import zipfile

import numpy as np

out = Path('docs')
out.mkdir(exist_ok=True)
rng = np.random.default_rng(42)


def download(name, url, digest):
    path = Path(name)
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected version of {name}')
    return path

download('pantry-polarity', 'https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip', 'afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343')


from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

domains = {}
with zipfile.ZipFile("pantry-polarity") as z:
    for name in z.namelist():
        if name.endswith("_labelled.txt") and not name.startswith("__"):
            rows = z.read(name).decode().strip().split(chr(10))
            domains[name.split("/")[-1].split("_")[0]] = [s.strip().rsplit(chr(9), 1) for s in rows if chr(9) in s]
options, metrics = [], {}
for domain, test in domains.items():
    texts, y = zip(*test)
    seen = set(s.lower().strip() for s in texts)
    x, labels = zip(*[(s,l) for key,rows in domains.items() if key != domain
                      for s,l in rows if s.lower().strip() not in seen])
    model = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True),
                          LogisticRegression(C=4))
    model.fit(x, labels)
    pred = model.predict(texts)
    metrics[domain+" F1"] = round(f1_score(y, pred, average="macro"), 3)
    baseline = f1_score(y, [max(["0","1"], key=labels.count)]*len(y), average="macro")
    options.append([domain, f"{sum(pred == np.array(y))} / {len(y)} correct",
                    f"Macro F1 {metrics[domain+' F1']} · Majority baseline {baseline:.3f}"])

assert len(options) >= 2 and all(len(row) == 3 for row in options)
assert all(np.isfinite(float(v)) for v in metrics.values())
payload = dict(metrics=metrics, options=options)
(out / 'results.js').write_text('const results = ' + json.dumps(payload, allow_nan=False, default=float) + ';', encoding='utf8')
print(metrics)

# Serving artifact
import joblib
texts_all, labels_all = zip(*(item for rows in domains.values() for item in rows))
model.fit(texts_all, labels_all)
bundle = model
example = dict(text="The service was excellent and the food was delicious.")
joblib.dump(bundle, "model.joblib", compress=3)
Path("sample.json").write_text(json.dumps(example, indent=2), encoding="utf8")
