# Review sentiment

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
