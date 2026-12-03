# Run report: 2026 Mastodon pilot
Cohort window: **2026-11-26T00:00:00Z to 2026-12-03T00:00:00Z** (end exclusive). **5,665** real public posts scored across **7 of 10** audited feeds. Scoring totals are before calendar-date and language exclusions. Counts are not people.

| Feed | Collection outcome | Posts scored | Supported UTC hours | Supported reference-clock hours |
|---|---|---:|---:|---:|
| bolha.us | start_reached | 402 | 7/24 | 4/24 |
| mastodon.africa | start_reached | 105 | 0/24 | Not assigned |
| mastodon.au | start_reached | 696 | 10/24 | 7/24 |
| mastodon.me.uk | start_reached | 682 | 14/24 | 14/24 |
| mastodon.nz | start_reached | 785 | 16/24 | 15/24 |
| mastodon.uy | http_422 | 0 | 0/24 | 0/24 |
| mstdn.ca | http_422 | 0 | 0/24 | 0/24 |
| mstdn.jp | page_cap | 0 | 0/24 | 0/24 |
| piaille.fr | page_cap | 725 | 0/24 | 0/24 |
| sfba.social | start_reached | 2,270 | 20/24 | 20/24 |

On the historical English TweetEval benchmark (12,284 labelled examples), macro-F1 was **0.676** for XLM-T and **0.529** for VADER. This is a benchmark reproduction with possible training/development overlap, not evidence of current Mastodon or multilingual validity.

## What the current posts support
Full 24-hour coverage cleared the reporting threshold for **0** host/clock combinations. The remaining hourly cells are withheld where fewer than 15 distinct sampled accounts were available, the retrieval window did not support two full dates, or no validated-language items were available. We did not select an overall global peak or claim to reproduce the 2009 peaks.

Reference-clock four-hour bands, all complete dates, where all six bands were reportable:

| Community | Reference clock | Highest observed positive band | Highest observed negative band |
|---|---|---|---|
| sfba.social | America/Los_Angeles | 08:00–11:59 (27.6%) | 00:00–03:59 (36.9%) |

These are descriptive maxima, not statistically confirmed differences, and can change with the reference clock, posting mix, threshold or classifier. Check JSON sensitivity outputs and source coverage before comparing.

## Hybrid benchmark, transfer check and temporal challenger

English benchmark held-out test: 12,280 after exact de-duplication; train 45,585, development 2,000.

| Model | Macro-F1 | Log loss | Multiclass Brier | Paired macro-F1 change vs XLM-T (95% interval) |
|---|---:|---:|---:|---:|
| xlmt | 0.676 | 0.738 | 0.453 |  |
| sparse_word_char | 0.599 | 0.841 | 0.509 |  |
| hybrid_late_fusion | 0.693 | 0.692 | 0.418 | +0.017 (+0.011 to +0.023) |
| hybrid_nonlinear_stack | 0.689 | 0.751 | 0.436 | +0.013 (+0.006 to +0.019) |
| stack_no_vader | 0.691 | 0.740 | 0.432 |  |

Both hybrids were applied to 2,163 recent English posts from three communities as a sensitivity run. After restricting to complete reference-clock dates and disclosure thresholds, 14 four-hour cells are reportable. Model agreement is not accuracy.
The exploratory forward-chaining cyclic model beat the no-hour baseline on log loss in 0 of 5 reportable communities. This evaluates forecasting of model-assigned labels, not clinical mood or ground truth.

## Before a publication claim
1. Confirm the review route, permitted platforms, data retention and deletion policy before scaling.
2. Define a multi-platform sampling frame and collect at least four weeks, including multiple weekends and independent later validation weeks; expand coverage rather than silently substituting unrepresentative feeds. Determine sample size by precision at the hour × community level.
3. Obtain consented or otherwise appropriately governed timezone evidence where needed. Otherwise keep the UTC and community-clock estimands separate. Avoid geolocating people from biography, nationality or language.
4. Double-code a stratified current sample with independent language-competent annotators. Measure agreement, macro-F1 and class-wise errors by platform and language, including sarcasm, code-switching and uncertainty. Keep texts in the approved environment.
5. Preregister the peak contrast, bootstrap/check heterogeneity across weeks and clusters, and validate on held-out weeks. Match label definitions and clock conventions before a direct 2009 comparison. Do not attribute differences to historical change if platform, sample and time measurement also changed.

AI assistance log: the assistant proposed and implemented the collection, scoring and analysis workflow, ran its tests and drafted this pilot report. A researcher should independently verify citations and code and take responsibility for any scholarly interpretation.
