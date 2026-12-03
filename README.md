# What time of day are social-media posts more positive or negative?
## A 2026 Mastodon pilot replication

**Research question:** How do predicted positive, neutral and negative shares vary by hour in sampled public feeds? The original 2009 Twitter peaks (01:00 positive; 16:00 negative) are motivation, not assumed replication targets. Mastodon is a different platform, the class definitions differ, and the historic timezone convention must be verified before any aligned comparison.

**Target window:** 26 Nov–2 Dec 2026 inclusive (UTC). Communities are the units of coverage. A server's configured reference clock, when shown, is not the poster's own timezone or residence. For example, Sydney is a reference for the Australia-associated feed, not all Australian timezones. Africa-associated posts, if eligible, are analysed only in UTC because the instance does not establish one local clock.

## Files
- `outputs/index.html`: open locally, no JavaScript, tracking, or external dependencies.
- `outputs/report.json`: source audit, reporting thresholds, hourly aggregates, comparison and model digest.
- `outputs/hourly.csv`: suppressed cells blank, not zero.
- `outputs/benchmark.json`: independent code path for external English benchmark, not current in-domain validation; potential model-development overlap.
- `audit.ipynb`: reproduces aggregate display from supplied JSON, no live connections needed.
- `STUDY.md`: run-specific findings and limitations.
- `collect.py`, `score.py`, `analyze.py`, `test_pipeline.py`: pipeline and tests.

## Re-run on approved data
Python 3.12 recommended. Re-collection is not guaranteed: posts can be deleted, feeds are mutable and servers can disable public preview. Agree your university's review route, server terms, storage, retention and deletion handling before extending collection or sharing data. The source manifest is an attempted set, not a claim that every server permitted access. Do not work around an authenticated feed, denial or rate limit.

```sh
python -m pip install -r requirements.txt
bash setup_model.sh
mkdir -m 700 private
python collect.py --start 2026-11-26T00:00:00Z --end 2026-12-03T00:00:00Z --private private
python score.py --private private --out private/scores.jsonl
python analyze.py --private private --scores private/scores.jsonl
python -m unittest -v
```

Optional English benchmark: retrieve the official TweetEval sentiment test text and labels into a private benchmark folder, then run `python score.py --benchmark /path/to/benchmark --out outputs/benchmark.json`. The notebook chart cell also needs matplotlib (the main pipeline does not). Independent scoring on existing labels does not imply an independent dataset relative to the model's original development.

## Measurement
We use the documented Mastodon public local timeline with backwards pagination and a finite page cap. Public posts only. Reblogs, account-flagged bots, content-warning/sensitive posts, empty or very short text and languages outside each source's list are dropped. Ordinary automated accounts and false language tags can still remain. Within-source/author/day exact text duplicates are dropped and hosts and geography are not inferred from profile text. Excluding content warnings may alter negative sentiment estimates.

A deterministic random sample caps transformer scoring at 22 posts per host × UTC date-hour. Estimates use inverse sampling fractions from those strata. Sentiment is the argmax of XLM-T's three outputs. Primary aggregate results exclude languages not among the eight reported sentiment fine-tuning languages; machine scores are not labels provided by people. English VADER is a sensitivity comparator; agreement is not accuracy. The confident-only check (maximum softmax ≥0.65) is a sensitivity analysis, not a calibrated abstention rule.

Only complete calendar dates inside the retrieved range are used. The oldest/newest returned records establish an observed coverage boundary, not proof the platform never missed deletions or events. A host/clock requires at least two complete dates and each hourly share at least 15 distinct sampled accounts. A date-block bootstrap interval is reported only for bins with at least seven complete dates and six dates represented; these pointwise descriptive intervals do not correct for selecting the largest hour or quantify classifier error. A four-hour fallback and separate weekday/weekend views retain the same account threshold and require at least two represented dates. The equal-community UTC comparison keeps the contributor set fixed for every nonmissing hour; it is not a world-population estimate.

## Privacy and interpretation
The supplied package contains no raw social text, user names, profile details, post identifiers, or per-post records. The temporary author keys support deduplication and disclosure control only. We analyse expressed sentiment, not mental health, clinical mood, or personal traits. No map of individuals and no national or national-population claims. Treat cross-language differences as potentially confounded by measurement, timezone reference, platform selection and posting mix.

## Primary references
- Mastodon, [Timelines API](https://docs.joinmastodon.org/methods/timelines/) and [rate limits](https://docs.joinmastodon.org/api/rate-limits/).
- Barbieri et al., [XLM-T: Multilingual Language Model Toolkit for Twitter](https://aclanthology.org/2022.lrec-1.27/) and [sentiment model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment).
- [ONNX conversion used](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX/tree/3112e85dea04f0019bf01282916588e3c9dd9bc8).
- [TweetEval source and data](https://github.com/cardiffnlp/tweeteval).
- Hutto & Gilbert, [VADER](https://ojs.aaai.org/index.php/ICWSM/article/view/14550).

## Hybrid prediction study
See the [model card](MODEL_CARD.md), [confirmatory protocol](PROTOCOL.md) and [run report](STUDY.md). To reproduce the experiments, download the six official TweetEval sentiment train/val/test text and label files into a private directory and run the command below.

    python hybrid.py --benchmark /path/to/tweeteval/sentiment --out outputs/hybrid-benchmark.json

For a separate English sensitivity analysis, add --private private --english-out private/hybrid-english.jsonl --hosts mastodon.nz mastodon.au mastodon.me.uk. Then run:

    python hybrid_sensitivity.py --scores private/hybrid-english.jsonl --private private --out outputs/hybrid-english-aggregate.json

The English comparison on current posts measures agreement, **not** accuracy. Methods references: [TweetEval](https://aclanthology.org/2020.findings-emnlp.148/) and [temperature scaling](https://proceedings.mlr.press/v70/guo17a.html).

## Temporal prediction
The pilot also contrasts a no-hour historical class-mix baseline with a Fourier-feature multinomial model on forward-held-out days. Run:

    python temporal.py --private private --scores private/scores.jsonl --out outputs/temporal.json

This estimates time-pattern predictability for classifier-assigned labels, not a clinical or population forecast. The confirmatory design in PROTOCOL.md remains to be executed.
