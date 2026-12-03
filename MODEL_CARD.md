# Model card: social-media sentiment measurement
**Unit:** one short public post. **Classes:** negative, neutral, positive. Predictions reflect language in the text as seen by the model and are not assessments of the author.

| Model | Trainable components and role |
| --- | --- |
| VADER | Fixed English polarity rules; transparent benchmark and sensitivity comparator |
| XLM-T | Frozen multilingual transformer; primary pilot measurement, without target fitting |
| Word/character n-grams | Sparse TF-IDF branches and multinomial logistic regression fitted on English TweetEval train |
| Late fusion | Temperature calibrates XLM-T and sparse probabilities on development; fixed development-selected weight blends predictions |
| Nonlinear stack | Gradient-boosted trees combine calibrated transformer and sparse probabilities and VADER features; dev-only fitting |
| Stack without VADER | Same architecture and fitting inputs but VADER feature block set to zero |
| Temporal challenger | Fourier hour features and weekend indicator; expanding-day evaluation against historical class mix using classifier labels |

**Evaluation:** English labels held out for benchmark comparison; class counts, confusion matrices, macro-F1, accuracy, log loss, Brier score, and paired stratified bootstrap intervals. These intervals compare test items assuming independent evaluation rows conditional on label, not transport to new platforms. Dev reuse means calibration/fusion scores on dev are not unbiased estimates. The model-development provenance of the frozen transformer may include benchmark-like tweets or relevant benchmark data. Validation on freshly annotated posts from each target language/platform remains necessary.

**Important limitations:** Post text can be ironic, code-switched, quoted, clipped, or missing reply context; declared language may be incorrect. XLM-T outputs do not have established prevalence calibration in the pilot. The English fusion cannot be promoted to multilingual use based on this benchmark. Compositional topic or user shifts can create hourly effects without any within-user change.
