# Can a restaurant review help classify a movie review?

I trained a sentiment classifier on two kinds of reviews and tested it on the third.

[Compare the three test domains](https://anujgill240.github.io/review-transfer/) · [Training code](train.py) · [API tests](test_api.py)

Movie reviews gave the model the most trouble. After training on Amazon and Yelp, the classifier got **726 of 1,000 IMDb reviews** right.

| Reviews left out of training | Correct out of 1,000 | Macro F1 |
| --- | ---: | ---: |
| Amazon | 793 | 0.793 |
| Yelp | 778 | 0.778 |
| IMDb | 726 | 0.722 |

## Why switch domains?

A phrase like “unpredictable” might be praise for a thriller and a complaint about a phone. That’s the kind of ambiguity I’d look for in the mistakes. The scores alone can’t tell us what caused the gap.

I used TF-IDF features for single words and word pairs with logistic regression. For each test, I removed matching review text from the training set. A majority-class prediction scored 0.333 macro F1.

The UCI samples are short and balanced. The local API uses a separate fit on all three domains, so its predictions won’t reproduce the held-out scores above.

[![ML checks](https://github.com/ANUJgill240/review-transfer/actions/workflows/tests.yml/badge.svg)](https://github.com/ANUJgill240/review-transfer/actions/workflows/tests.yml)

## Reproduce the experiment

Use Python 3.12 in a fresh virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python train.py
python check.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. The training script checks downloaded data against recorded SHA-256 hashes. If a source changes or the download fails, place the matching file in the repository root using the filename in train.py. The browser explores precomputed results locally. No inference service is required.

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

## Data and attribution

- [Sentiment Labelled Sentences (ZIP)](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip)

[UCI Machine Learning Repository](https://archive.ics.uci.edu/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Anuj · Developed with assistance from OpenAI Codex.
