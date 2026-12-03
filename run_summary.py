import json
from pathlib import Path
from collections import Counter
out=Path('outputs')
r=json.loads((out/'report.json').read_text())
b=json.loads((out/'benchmark.json').read_text())
curves=r['curves']; bands=r['four_hour_blocks']
counts=Counter((x['host'],x['clock']) for x in curves if 'positive' in x)
group=[(h,c) for (h,c),n in counts.items() if n==24]
dates=r['source_audit'][0]
eligible=[x for x in r['source_audit'] if x['scored']>0]
lines=['# Run report: 2026 Mastodon pilot',
f"Cohort window: **{dates['requested_start']} to {dates['requested_end']}** (end exclusive). **{r['n_scored']:,}** real public posts scored across **{len(eligible)} of {len(r['source_audit'])}** audited feeds. Scoring totals are before calendar-date and language exclusions. Counts are not people.",
'',
'| Feed | Collection outcome | Posts scored | Supported UTC hours | Supported reference-clock hours |',
'|---|---|---:|---:|---:|']
for s in r['source_audit']:
    h=s['host']; lines.append(f"| {h} | {s['status']} | {s['scored']:,} | {counts.get((h,'UTC'),0)}/24 | "+(f"{counts.get((h,'Reference local'),0)}/24" if s['zone'] else 'Not assigned')+' |')
lines+=['',
f"On the historical English TweetEval benchmark ({b['xlmt']['n']:,} labelled examples), macro-F1 was **{b['xlmt']['macro_f1']:.3f}** for XLM-T and **{b['vader']['macro_f1']:.3f}** for VADER. This is a benchmark reproduction with possible training/development overlap, not evidence of current Mastodon or multilingual validity.",
'',
'## What the current posts support',
f"Full 24-hour coverage cleared the reporting threshold for **{len(group)}** host/clock combinations. The remaining hourly cells are withheld where fewer than 15 distinct sampled accounts were available, the retrieval window did not support two full dates, or no validated-language items were available. We did not select an overall global peak or claim to reproduce the 2009 peaks.",
'',
'Reference-clock four-hour bands, all complete dates, where all six bands were reportable:',
'',
'| Community | Reference clock | Highest observed positive band | Highest observed negative band |',
'|---|---|---|---|']
enough_bands=0
for s in r['source_audit']:
    z=[x for x in bands if x['host']==s['host'] and x['clock']=='Reference local' and x['day_type']=='all days' and 'positive' in x]
    if len(z)!=6:continue
    enough_bands+=1
    def cell(c):
        m=max(z,key=lambda row:row[c]);h=m['band_start'];return f"{h:02d}:00–{h+3:02d}:59 ({m[c]:.1%})"
    lines.append(f"| {s['host']} | {s['zone']} | {cell('positive')} | {cell('negative')} |")
if not enough_bands:
    lines=lines[:-2]+['No community cleared the reporting threshold in all six reference-clock bands. The dashboard displays the reportable bands without ranking over withheld periods.']
lines+=['',
'These are descriptive maxima, not statistically confirmed differences, and can change with the reference clock, posting mix, threshold or classifier. Check JSON sensitivity outputs and source coverage before comparing.',
'',
'## Before a publication claim',
'1. Confirm the review route, permitted platforms, data retention and deletion policy before scaling.',
'2. Define a multi-platform sampling frame and collect at least four weeks, including multiple weekends and independent later validation weeks; expand coverage rather than silently substituting unrepresentative feeds. Determine sample size by precision at the hour × community level.',
'3. Obtain consented or otherwise appropriately governed timezone evidence where needed. Otherwise keep the UTC and community-clock estimands separate. Avoid geolocating people from biography, nationality or language.',
'4. Double-code a stratified current sample with independent language-competent annotators. Measure agreement, macro-F1 and class-wise errors by platform and language, including sarcasm, code-switching and uncertainty. Keep texts in the approved environment.',
'5. Preregister the peak contrast, bootstrap/check heterogeneity across weeks and clusters, and validate on held-out weeks. Match label definitions and clock conventions before a direct 2009 comparison. Do not attribute differences to historical change if platform, sample and time measurement also changed.',
'',
'AI assistance log: the assistant proposed and implemented the collection, scoring and analysis workflow, ran its tests and drafted this pilot report. A researcher should independently verify citations and code and take responsibility for any scholarly interpretation.']
if (out/'hybrid-benchmark.json').exists():
    h=json.loads((out/'hybrid-benchmark.json').read_text())
    t=json.loads((out/'temporal.json').read_text())
    e=json.loads((out/'hybrid-english-aggregate.json').read_text())
    section=['## Hybrid benchmark, transfer check and temporal challenger','',
    f"English benchmark held-out test: {h['split_sizes']['test']:,} after exact de-duplication; train {h['split_sizes']['train']:,}, development {h['split_sizes']['val']:,}.",
    '',
    '| Model | Macro-F1 | Log loss | Multiclass Brier | Paired macro-F1 change vs XLM-T (95% interval) |',
    '|---|---:|---:|---:|---:|']
    for k,v in h['metrics'].items():
        c=h['paired_macro_f1_delta_vs_xlmt_ci95'].get(k)
        x='' if c is None else f"{v['macro_f1']-h['metrics']['xlmt']['macro_f1']:+.3f} ({c[0]:+.3f} to {c[1]:+.3f})"
        section.append(f"| {k} | {v['macro_f1']:.3f} | {v['log_loss']:.3f} | {v['brier']:.3f} | {x} |")
    k=sum(v['weighted_log_loss_delta_cyclic_minus_no_hour']<0 for v in t['results'].values())
    section += ['',
        f"Both hybrids were applied to {h.get('english_pilot_n',0):,} recent English posts from three communities as a sensitivity run. After restricting to complete reference-clock dates and disclosure thresholds, {len(e['rows'])} four-hour cells are reportable. Model agreement is not accuracy.",
        f"The exploratory forward-chaining cyclic model beat the no-hour baseline on log loss in {k} of {len(t['results'])} reportable communities. This evaluates forecasting of model-assigned labels, not clinical mood or ground truth.",
        '']
    marker=lines.index('## Before a publication claim')
    lines[marker:marker]=section
(out.parent/'STUDY.md').write_text('\n'.join(lines)+'\n')
