# Reported experimental summaries

These files document numeric results from the student-provided terminal logs. They are not copies of the original generated result files and are not independent reruns. They are kept separate from `results/final_evaluation/` to preserve provenance.

- [SSDD test](ssdd_test_reported.json): exact JSON object parsed from the provided terminal output.
- [Cross-dataset comparison](cross_dataset_comparison.csv): selected SSDD and HRSID reported metrics, with rates as proportions.
- [Background test](background_comparison.csv): verified-from-log counts and rates.
- [Degradation test](degradation_summary.csv): reported metrics from the seven simulated conditions; values are rounded as displayed in the console.

See [implementation progress](../../docs/IMPLEMENTATION_PROGRESS.md) for interpretation. No direct inference about statistical significance or field deployment is made. The original artifacts have since been synchronized; see [original evaluations](../final_evaluation/) and [statistical report](../journal_analysis/statistical_report.json). These transcriptions are retained for provenance.
