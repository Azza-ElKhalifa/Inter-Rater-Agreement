# Figure 5: (a) fusion strategies, (b) sensor platforms (37 included studies).
# Requires: studies_37_extraction.csv (same folder).
import csv
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                     'savefig.facecolor': 'white', 'savefig.dpi': 500, 'savefig.bbox': 'tight'})

PASTEL_YELLOW   = '#F5DEB3'
PASTEL_LAVENDER = '#C8B8DB'

papers = list(csv.DictReader(open('studies_37_extraction.csv', encoding='utf-8-sig')))
print(f'Loaded {len(papers)} papers')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7),
                               gridspec_kw={'width_ratios': [1.2, 1]})

# Panel (a): fusion levels and fusion mechanisms (lollipop, two groups)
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
    'Feature concatenation': 'Feature concatenation',
    'Ensemble/Stacking': 'Ensemble/stacking',
    'Correlation-based': 'Correlation-based',
    'Majority voting': 'Majority voting',
    'Cross-modal attention': 'Cross-modal attention',
    'Attention-based': 'Attention-based',
    'Switch/Dynamic': 'Switch/dynamic',
    'Broad Learning': 'Broad learning',
}
NOT_REPORTED = ('Not reported', 'Not specified', 'Not detailed', 'Not mentioned', 'N/A')

level_counts, mech_counts = Counter(), Counter()
for p in papers:
    for part in str(p.get('Fusion Strategy', '')).split(';'):
        part = part.strip()
        if not part or part in NOT_REPORTED:
            continue
        if part in LEVEL_MAP:
            level_counts[LEVEL_MAP[part]] += 1
        elif part in MECH_MAP:
            mech_counts[MECH_MAP[part]] += 1
        else:
            raise ValueError(f'Unmapped fusion token: {part}')
print('Fusion levels:', dict(level_counts))
print('Fusion mechanisms:', dict(mech_counts))

rows = [('Fusion level', None)]
rows += sorted(level_counts.items(), key=lambda x: x[1], reverse=True)
rows += [('Fusion mechanism', None)]
rows += sorted(mech_counts.items(), key=lambda x: x[1], reverse=True)

header_idx = [i for i, (_, c) in enumerate(rows) if c is None]
group_tops = {header_idx[0] + 1, header_idx[1] + 1}

for i, (name, count) in enumerate(rows):
    if count is None:
        continue
    ax1.plot([0, count], [i, i], color='#CCCCCC', linewidth=0.8,
             linestyle='--', zorder=1)
    color = '#555555' if i in group_tops else '#AAAAAA'
    size = 140 if i in group_tops else 100
    ax1.scatter(count, i, marker='X', s=size, c=color, zorder=2)
    ax1.text(count + 0.3, i, str(count), ha='left', va='center',
             fontsize=17, fontweight='bold')

ax1.set_yticks(range(len(rows)))
ax1.set_yticklabels([name for name, _ in rows], fontsize=19)
for i, tick in enumerate(ax1.get_yticklabels()):
    if i in header_idx:
        tick.set_fontweight('bold')
        tick.set_fontsize(20)
ax1.invert_yaxis()
ax1.set_xlabel('Number of Studies', fontsize=18)
ax1.set_xlim(0, max(list(level_counts.values()) + list(mech_counts.values())) + 2)
ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

ax1.text(0, 1.03, r'$\bf{a}$', fontsize=18, transform=ax1.transAxes, ha='left', va='bottom')

# Panel (b): sensor/platform type (pie)
platform_counts = Counter()
for p in papers:
    sensor = str(p.get('Sensor / Device Type', '')).lower()
    is_wearable = any(x in sensor for x in ['wearable', 'smartwatch', 'mobile', 'smartphone'])
    is_lab = 'lab' in sensor or 'vr' in sensor
    is_contactless = any(x in sensor for x in ['contactless', 'camera', 'kinect'])

    if is_wearable and is_lab:
        platform_counts['Hybrid'] += 1
    elif is_wearable and is_contactless:
        platform_counts['Hybrid'] += 1
    elif is_wearable:
        platform_counts['Wearable'] += 1
    elif is_contactless:
        platform_counts['Contactless'] += 1
    elif is_lab:
        platform_counts['Lab-based'] += 1
    else:
        platform_counts['Other'] += 1
print('Platforms:', dict(platform_counts))

sorted_plat = sorted(platform_counts.items(), key=lambda x: x[1], reverse=True)
pl_labels = [x[0] for x in sorted_plat]
pl_sizes = [x[1] for x in sorted_plat]

color_map = {
    'Wearable': '#A8D5E2',
    'Lab-based': '#F5C6C6',
    'Contactless': PASTEL_YELLOW,
    'Hybrid': PASTEL_LAVENDER,
    'Other': '#CCCCCC',
}
pl_colors = [color_map.get(l, '#CCCCCC') for l in pl_labels]
explode = [0.03 if s / sum(pl_sizes) < 0.15 else 0 for s in pl_sizes]

wedges, texts, autotexts = ax2.pie(
    pl_sizes, colors=pl_colors,
    autopct=lambda pct: f'{int(round(pct/100.*sum(pl_sizes)))} ({pct:.1f}%)',
    pctdistance=0.55, startangle=90,
    explode=explode,
    wedgeprops=dict(edgecolor='white', linewidth=2.5)
)
for t in autotexts:
    t.set_fontsize(16)

if len(autotexts) > 1:
    pos = autotexts[-1].get_position()
    autotexts[-1].set_position((pos[0] + 0.04, pos[1] + 0.20))
for _t in autotexts:
    if _t.get_text().startswith('4 ('):
        _p = _t.get_position()
        _t.set_position((_p[0] + 0.10, _p[1] + 0.05))
    autotexts[-1].set_fontsize(15)

legend_labels = [f'{l}' for l in pl_labels]
ax2.legend(wedges, legend_labels, loc='lower right', fontsize=17,
           frameon=False, bbox_to_anchor=(1.05, -0.15))

ax2.text(0.5, 1.0, f'n={sum(pl_sizes)}', fontsize=18, fontweight='bold',
         color='#444444', ha='center', va='bottom', transform=ax2.transAxes)

ax2.text(0, 1.03, r'$\bf{b}$', fontsize=18, transform=ax2.transAxes, ha='left', va='bottom')

plt.tight_layout()
plt.savefig('Fig5.png')
plt.close()
print('Saved Fig5.png')
