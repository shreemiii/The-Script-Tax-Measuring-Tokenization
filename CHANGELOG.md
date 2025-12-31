### Added
- `scripts/10_export_overleaf_bundle.py`: One-click bundling for Overleaf submission.
- `latex_paper/`: Complete LaTeX template with modular sections and camera-ready checklist.
- `scripts/09_smoke_test.py`: Full end-to-end orchestration and result aggregation.

### Added
- `scripts/run_all.py`: Central orchestrator for the entire pipeline.
- `src/utils.py` enhancements: Environment logging, deterministic seeding, timestamped directory management.
- `tests/`: Unit tests for data pairing alignment and split leakage detection.
- Statistical Rigor in `05_stats_report.py`:
  - Shapiro-Wilk normality testing.
  - Wilcoxon Signed-Rank fallback for non-normal distributions.
  - Holm-Bonferroni correction for multiple hypothesis testing.
  - Bootstrap 95% Confidence Intervals for mean and median differences.
- `analysis_plan.txt`: Automatically generated pre-registration summary.

### Fixed
- Determinism issues in torch/numpy operations.
- Hardcoded logging paths; now using timestamped output roots.
- Data validation: Added normalization and minimum length filtering.
- Improved error handling in the manual transliteration script.
