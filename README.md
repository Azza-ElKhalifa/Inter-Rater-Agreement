# Supporting Data and Code

Supporting data and analysis code for the systematic review:

> **Translational evidence gaps in multimodal affective-state recognition for digital health: a systematic review**

The final synthesis includes 37 peer-reviewed empirical journal articles. Two reviewers (A.E. and M.K.) independently performed all screening, limitation assessment, Reported Translational Features Profile (RTFP) coding, and data extraction, with disagreements resolved by consensus and, where necessary, adjudication. A third reviewer (H.Y.) independently validated the title-and-abstract screening and the limitation assessment.

## Contents

### Final eligible set (37 articles)

| File | Description |
|------|-------------|
| `studies_extraction_37.csv` | Study-level data extraction for the 37 included articles (19 fields) |
| `participant_characteristics_37.csv` | Participant age, sex, health status, and population per article (Supplementary Table 20) |
| `fulltext_exclusion_log.csv` | The 9 full-text exclusions, each with citation and specific reason |
| `agreement_eligible_set.py` | Inter-rater agreement on the eligible set: four-level RTFP (370 ratings), L1-L6 (222 ratings), and the independent-reviewer L1-L6 agreement, with bootstrap 95% CIs |
| `agreement_eligible_set_results.txt` | Output of `agreement_eligible_set.py` |
| `reported_counts.py` | Recomputes every descriptive count reported in the manuscript |

### Figures

| File | Description |
|------|-------------|
| `figures/Fig1_PRISMA_source.pptx` | PRISMA 2020 flow diagram source (Figure 1) |
| `figures/fig2_timeline.py` | Figure 2: publication timeline |
| `figures/fig3_modalities.py` | Figure 3: sensing-modalities heatmap |
| `figures/fig4_datasets_emotion.py` | Figure 4: dataset usage and emotion representation |
| `figures/fig5_fusion_platforms.py` | Figure 5: fusion strategies and sensor platforms |
| `figures/fig6_limitations.py` | Figure 6: L1-L6 limitation heatmap and distributions |
| `figures/fig7_rtfp.py` | Figure 7: four-level RTFP domain profile, reporting gaps, and recommendations |
| `figures/studies_37_extraction.csv`, `figures/limitations_37.csv`, `figures/rtfp_fourlevel_37.csv` | Input data for the figure scripts |

### Dataset-dependence sensitivity analysis

| File | Description |
|------|-------------|
| `dataset_dependence_analysis/dataset_cluster_assignments.csv` | Primary dataset, cluster, and role of each article |
| `dataset_dependence_analysis/dataset_dependence_sensitivity.py` | Reduced-set and leave-one-dataset-out analysis (Supplementary Tables 13-14) |
| `dataset_dependence_analysis/sensitivity_results.txt` | Output of the analysis |

### Scoring-threshold sensitivity analysis

| File | Description |
|------|-------------|
| `sample_sizes_37.csv` | Largest analyzed cohort per article (L1 input; one article Unclear) |
| `threshold_sensitivity.py` | L1 band-shift and high-severity definition sensitivity (Supplementary Table 18) |
| `threshold_sensitivity_results.txt` | Output of the analysis |

### Use-case profile analysis

| File | Description |
|------|-------------|
| `use_case_profiles.py` | Limitation and RTFP profiles by stated primary use case (Supplementary Table 19) |
| `use_case_profiles_results.txt` | Output of the analysis |

### Reviewer ratings and screening records

| File | Description |
|------|-------------|
| `screening_title_abstract.csv` | Title-and-abstract screening decisions, both reviewers (n = 170) |
| `screening_fulltext.csv` | Full-text screening decisions, both reviewers (n = 46) |
| `rtfs_fourlevel_comparison.csv` | Four-level RTFP ratings: pre-consensus (AE, MK) and consensus (FINAL) |
| `limitation_scores_comparison.csv` | L1-L6 ratings, both reviewers |
| `limitation_scores_three_reviewers.csv` | L1-L6 ratings including the validation reviewer |
| `hayam_screening_title_abstract.csv` | Validation reviewer title-and-abstract screening decisions (n = 170) |
| `trs_criteria_comparison.csv` | Binary C1-C10 coding, both reviewers |
| `data_extraction_disagreements.csv` | Data-extraction disagreements and resolutions |
| `calculate_kappa.py` | Cohen's kappa with bootstrap 95% CIs for all stages |
| `kappa_results.txt` | Output of `calculate_kappa.py` |

All rating files list the 37 eligible studies. The screening files record the full screening history, and the 9 full-text exclusions appear in `fulltext_exclusion_log.csv`.

## Agreement statistics

| Assessment | n | Cohen's kappa | 95% CI | Weighting |
|---|---|---|---|---|
| Title-and-abstract screening | 170 | 0.97 | 0.92-1.00 | Unweighted |
| Full-text screening | 46 | 0.94 | 0.79-1.00 | Unweighted |
| Four-level RTFP, eligible studies | 370 | 0.94 | 0.90-0.98 | Quadratic |
| Limitation ratings, eligible studies | 222 | 0.92 | 0.87-0.96 | Quadratic |
| Validation reviewer: title/abstract | 170 | 0.93 | 0.86-0.98 | Unweighted |
| Validation reviewer: limitations | 222 | 0.88 | 0.82-0.92 | Quadratic |

CIs from a 2000-iteration bootstrap (seed 42); pooled study-by-criterion ratings use a study-clustered bootstrap. Kappa values are pre-consensus. Interpretation follows Landis and Koch (1977): 0.81-1.00, almost perfect.

## Reproducing the results

```bash
pip install numpy pandas scikit-learn matplotlib

python reported_counts.py            # every descriptive count in the manuscript
python agreement_eligible_set.py     # agreement statistics (Supplementary Table 17)
python calculate_kappa.py            # agreement statistics, all stages
python threshold_sensitivity.py       # scoring-threshold sensitivity (Supplementary Table 18)
python use_case_profiles.py           # profiles by stated use case (Supplementary Table 19)
cd dataset_dependence_analysis && python dataset_dependence_sensitivity.py
cd ../figures && python fig2_timeline.py && python fig3_modalities.py && python fig4_datasets_emotion.py && python fig5_fusion_platforms.py && python fig6_limitations.py && python fig7_rtfp.py
```

Figure 1 (the PRISMA flow diagram) is drawn in PowerPoint; the source file is `figures/Fig1_PRISMA_source.pptx`.
