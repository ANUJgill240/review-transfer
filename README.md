# Review sentiment

[![ML checks](https://github.com/ANUJgill240/review-transfer/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/review-transfer/actions/workflows/tests.yml)

**Does sentiment learned in one domain transfer to another?**

[Explore results](https://anujgill240.github.io/review-transfer/) · [Training code](train.py) · [Validation checks](check.py)

Train TF-IDF logistic regression on two domains and evaluate on the third. Rotate Amazon, IMDb and Yelp through the test position. Exclude exact text overlaps before fitting. Compare macro F1 to a majority baseline.

## Results

| Measure | Result |
| --- | ---: |
| amazon F1 | 0.793 |
| imdb F1 | 0.722 |
| yelp F1 | 0.778 |



## Limits

These short, balanced snippets from UCI Sentiment Labelled Sentences (Kotzias et al.) do not represent the distribution of live reviews.

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

## Data and attribution

- [pantry-polarity](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip)

[UCI Machine Learning Repository](https://archive.ics.uci.edu/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Anuj · Developed with assistance from OpenAI Codex.
## Local inference

Send one English review. Serving refits on all three domains. The monitor flags text with no terms in the fitted vocabulary.

Use a trusted checkout. Joblib models can execute Python when loaded. Only use the supplied artifact from a source you trust or regenerate it with train.py. Install requirements as above. Retraining is optional.

```sh
python -m unittest -v test_api
python -m uvicorn api:app --host 127.0.0.1 --port 8104
```

Open [Swagger UI](http://127.0.0.1:8104/docs) and try POST /predict with [sample.json](sample.json). The GitHub Pages site is a separate static explorer.

## Monitoring

GET /health reports readiness. GET /metrics reports status counts, p95 latency over the last 500 requests and a warning rate over the last 100 successful predictions. An alert appears at 20% warnings with at least 20 predictions. These are demonstration thresholds. Counters are per process and reset on restart. No request bodies are stored by the monitor. Input warnings cannot establish accuracy loss without outcome labels.

GitHub Actions validates the saved evaluation results, API responses, rejection handling and alert threshold on pushes and pull requests.
