# Recomputes every descriptive count reported in the manuscript from the
# data files (37 included studies).
import csv
from collections import Counter

papers = list(csv.DictReader(open('studies_extraction_37.csv', encoding='utf-8-sig')))
lims = list(csv.DictReader(open('dataset_dependence_analysis/limitations_37.csv', encoding='utf-8-sig')))
rtfp = list(csv.DictReader(open('dataset_dependence_analysis/rtfp_fourlevel_37.csv', encoding='utf-8-sig')))
assert len(papers) == len(lims) == len(rtfp) == 37

print('Included studies:', len(papers))

years = Counter(int(str(p['Year']).split('/')[-1]) for p in papers)
print('\nPublication years:', dict(sorted(years.items())))

modality_map = {
    'EEG': ['eeg'], 'ECG/HR': ['ecg', 'hr', 'heart rate', 'hrv'], 'EDA/GSR': ['eda', 'gsr'],
    'BVP/PPG': ['bvp', 'ppg', 'rppg'], 'EMG': ['emg'],
    'Respiratory': ['resp', 'rsp', 'respiration', 'respiratory belt'],
    'Temperature': ['temp', 'tmp', 'skt'], 'ACC/Gyro': ['acc', 'gyro'],
    'Eye': ['eye movement', 'eye tracking', 'eog'],
    'Facial/Video': ['facial', 'visual (video)'], 'Speech': ['speech'], 'fNIRS': ['fnirs'],
}
print('\nModality counts:')
for m, kws in modality_map.items():
    n = sum(1 for p in papers if any(k in str(p['Sensing Modalities']).lower() for k in kws))
    print(f'  {m}: {n}')

public_names = ['DEAP', 'WESAD', 'AMIGOS', 'MAHNOB-HCI', 'DREAMER', 'DECAF', 'SEED-IV', 'SEED',
                'SEED-FRA', 'ASCERTAIN', 'K-EmoCon', 'CASE', 'UBFC-Phys', 'POPANE', 'EMOGNITION',
                'MSSFT', 'HR-EEG4EMO', 'TERS-ER', 'Ulm-TSST', 'CVDiMo']
ds = Counter()
selfc = 0
for p in papers:
    d = str(p['Dataset(s) Used']).lower()
    if any(x in d for x in ['self-collected', 'self-col', 'custom']):
        selfc += 1
    for pub in public_names:
        if pub.lower() in d:
            ds[pub] += 1
print('\nSelf-collected:', selfc)
print('Public dataset use:', dict(ds.most_common()))

emo = Counter()
for p in papers:
    e = str(p['Emotion Representation']).lower()
    hd, hdim, hb = 'discrete' in e, 'dimensional' in e or '4-quadrant' in e, e.startswith('binary')
    emo['Both' if (hd and (hdim or hb)) else 'Discrete' if hd else 'Dimensional' if hdim
        else 'Binary' if hb else 'Other'] += 1
print('\nEmotion representation:', dict(emo))

LEVEL_MAP = {
    'Early/Feature-level': 'Feature-level (early)',
    'Feature-level (EEG + ECG)': 'Feature-level (early)',
    'Feature-level (top-10 multimodal features)': 'Feature-level (early)',
    'Feature-level (multimodal features)': 'Feature-level (early)',
    'Late/Decision-level': 'Decision-level (late)',
    'Decision-level (linear SVM meta-classifier)': 'Decision-level (late)',
    'Hybrid': 'Hybrid',
}
MECH_MAP = {
    'Feature concatenation': 'Feature concatenation', 'Ensemble/Stacking': 'Ensemble/stacking',
    'Correlation-based': 'Correlation-based', 'Majority voting': 'Majority voting',
    'Cross-modal attention': 'Cross-modal attention', 'Attention-based': 'Attention-based',
    'Switch/Dynamic': 'Switch/dynamic', 'Broad Learning': 'Broad learning',
}
NR_TOKENS = ('Not reported', 'Not specified', 'Not detailed', 'Not mentioned', 'N/A')
levels, mechs, fus_nr = Counter(), Counter(), 0
for p in papers:
    toks = [t.strip() for t in str(p['Fusion Strategy']).split(';') if t.strip()]
    if all(t in NR_TOKENS for t in toks):
        fus_nr += 1
    for t in toks:
        if t in LEVEL_MAP:
            levels[LEVEL_MAP[t]] += 1
        elif t in MECH_MAP:
            mechs[MECH_MAP[t]] += 1
print('\nFusion levels:', dict(levels.most_common()))
print('Fusion mechanisms:', dict(mechs.most_common()))
print('Fusion not reported:', fus_nr)

print('\nLimitation profile (high severity, mean):')
for L in ['L1', 'L2', 'L3', 'L4', 'L5', 'L6']:
    v = [int(r[L]) for r in lims if str(r[L]).strip().isdigit()]
    hi = sum(1 for x in v if x == 3)
    print(f'  {L}: high {hi}/{len(v)} ({hi/len(v)*100:.1f}%), mean {sum(v)/len(v):.2f}')

print('\nRTFP per-criterion profile (not reported / discussed / implemented / evaluated):')
for c in range(1, 11):
    v = [int(r[f'C{c}']) for r in rtfp]
    counts = [sum(1 for x in v if x == k) for k in range(4)]
    pct = ' / '.join(f'{n}/37 ({n / 37 * 100:.1f}%)' if n else '0' for n in counts)
    print(f'  C{c}: {pct}')
