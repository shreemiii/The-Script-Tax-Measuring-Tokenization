# Punjabi Orthography Research: Script as a Structural Bottleneck

This repository contains the experimental pipeline for investigating the effect of script choice (Gurmukhi vs. Shahmukhi) on low-resource Language Models (Punjabi).

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure experiment in `configs/base_config.yaml`.

## Reproduction Pipeline
Run the entire pipeline (including robustness) with:
```bash
python scripts/run_all.py --config configs/base_config.yaml
```

### Robustness & Ablation Stages
1. **Transliteration Quality**: `python scripts/01b_translit_quality.py`
   - Evaluates round-trip CER/WER to quantify noise.
2. **Tokenizer Ablation**: `python scripts/07_tokenizer_ablation.py`
   - Trains a shared SentencePiece tokenizer to isolate script effects from vocabulary bias.
3. **Stratified Analysis**: Integrated into `scripts/05_stats_report.py`.
   - Bins results by sentence length and fragmentation.

## Smoke Testing
Run a quick end-to-end verification (verifies paths and scripts):
```bash
python scripts/09_smoke_test.py --quick
```
For a full paper-ready run:
```bash
python scripts/09_smoke_test.py --full
```

## Troubleshooting & Common Failures
- **GPU OOM**: If working with large models (e.g., mBERT) on limited VRAM, reduce `batch_size` in `configs/base_config.yaml`.
- **Model Cache**: Ensure `~/.cache/huggingface` has enough space.
- **Translit Failures**: If CER/WER is unexpectedly high, check the `src/transliteration.py` library versioning.
- **Statistics Errors**: `Shapiro-Wilk` fails if the sample size is too small; the smoke test handles this by bypassing if N < 3.

## Results & Paper Assets
Final results and summaries are located in:
- **Summary**: `outputs/<run_id>/results_summary.md`
- **Exported Assets**: `paper_assets/<run_id>/`
- **Tex Tables**: `paper_assets/<run_id>/*.tex`
