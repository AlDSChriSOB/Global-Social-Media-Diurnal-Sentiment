# Confirmatory replication protocol (draft; not preregistered)

## Scientific objective
Test whether **the share of positive versus negative expressions in public posts** varies over the day, and whether timing transfers to other weeks, communities and platforms. The 2009 analysis motivates the 01:00 and 16:00 contrasts. Recover the original code, timestamp semantics, decision rule and uncertainty before interpreting those as local times. No claim about human mood, sleep cycles, causation or a biological circadian mechanism follows from observational posting times.

Related primary studies: [Golder and Macy, Science, 2011](https://pubmed.ncbi.nlm.nih.gov/21960633/) and [Dzogang et al., 2017](https://journals.sagepub.com/doi/full/10.1177/2398212817744501). These motivate a replication; daily sentiment patterns are not a novel hypothesis.

## Design and sampling
1. Freeze a frame of platforms, public communities and languages with authorised research access. Choose several consecutive weeks plus a later holdout; determine required duration by a precision simulation using pilot variability, repeated users and missingness. Do not quietly replace inaccessible communities or infer residence from profile text.
2. Keep UTC, community reference clock and separately verified participant-local time distinct. Use named IANA zones and explicitly account for skipped/repeated daylight-saving hours. Validate original archive timestamps before a historical comparison.
3. Use post-weighted curves within each community, a secondary fixed-composition comparison, and an author-balanced sensitivity analysis. Start with the positive share at 01:00 and the negative share at 16:00 versus the mean of their two adjacent hours. Treat estimated maxima as secondary with simultaneous bands or held-out confirmation.
4. Track API coverage, deletions, bot exclusions, unvalidated languages and abstentions explicitly. Report which communities and languages are absent. Do not extrapolate to national populations.

## Scoring and independent annotation
Use the frozen transformer, a word/character n-gram classifier, VADER, temperature-scaled late fusion, and a nonlinear stack with a no-VADER ablation. The benchmark train split fits the sparse base, and development fits calibration, fusion and stacking. Exact duplicates across the train, development and test sets are excluded from the later split; fuzzy overlap and frozen model-development overlap are possible. English hybrid inference is separate from the multilingual primary curves.

Before confirmatory measurement, obtain an approved new sample stratified by platform, language and hour. Have two language-competent annotators, blinded to model score and time, independently mark positive, negative, neutral, mixed/ambiguous or unrateable. Record thresholds for irony, code-switching, quoted versus expressed attitude and unavailable context, then adjudicate. Report agreement and uncertainty; keep raw text in an approved environment. Assess macro-F1 and class-wise errors by supported strata, plus log loss, Brier score and reliability plots. Use a later, author/duplicate-aware holdout. Propagate uncertainty in the new confusion matrices into prevalence estimates rather than treating model predictions as truth.

## Confirmatory statistical model
Fit a cyclic multinomial model with Fourier terms or constrained splines, weekday/weekend and day effects, and community/language-specific phase shifts with partial pooling. Compare held-out log loss to a no-hour baseline. Test fixed contrasts first; propagate author and temporal-block dependence, estimate simultaneous intervals for secondary peaks, and check alternative block lengths, classifiers and exposure definitions. Tracked real-world events can enter prespecified robustness analyses; never drop days because of their observed outcome.

## Governance
Document the relevant university review, platform rules, collection and deletion permissions, the protected data environment, retention, and minimum reporting thresholds. Public access is not a substitute for ethics review. No raw text, timestamps at individual level, profile details or identifiers are released. Retain an AI assistance log and independently audit the sources, code and interpretation before scholarly use.
