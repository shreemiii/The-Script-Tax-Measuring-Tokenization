# The Script Tax

**One language, two scripts, and what a tokenizer makes of each.** Research code and data for our LoResLM 2026 workshop paper at EACL.

### [Read the paper](https://arxiv.org/abs/2602.11174) · [Try PolyglotBench, the interactive follow-up](https://polyglot-bench.vercel.app)

[![The Script Tax: the word Punjabi written in Gurmukhi and in Shahmukhi](docs/images/cover.jpg)](https://arxiv.org/abs/2602.11174)

*The Script Tax: Measuring Tokenization-Driven Efficiency and Latency Disparities in Multilingual Language Models*, by Aradhya Dixit and Shreem Dixit.

## The question

Punjabi is written in Gurmukhi, mostly in India, and in Shahmukhi, mostly in Pakistan. A language model never sees either script directly. A tokenizer first cuts the text into pieces, and the model pays for every piece in time and computation.

So if the words are the same and only the writing changes, does the cost change too?

## How it works

![The same sentence in two scripts goes through mBERT and XLM-R, and three things are measured](docs/images/method.jpg)

1. **Pair the text.** Punjabi Wikipedia sentences in Gurmukhi are converted to Shahmukhi by software, so both sides say the same thing.
2. **Run both through the same models.** mBERT and XLM-R, with the same settings.
3. **Measure three costs.** Tokens per word, sentences per second, and bits per character.

The results and their limitations are in the [paper](https://arxiv.org/abs/2602.11174).

## What's in the repo

| Folder | What you'll find |
|---|---|
| [`data/splits`](data/splits) | 5,000 sentence pairs: 4,000 train, 500 validation, 500 test |
| [`scripts`](scripts) | The pipeline, numbered in the order it runs |
| [`src`](src) | Shared code for script conversion and statistics |
| [`configs`](configs) | One settings file for the whole pipeline |
| [`figures`](figures) | Figures made for the paper |
| [`tests`](tests) | Checks on the sentence pairs and the splits |

## Run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/shreemiii/The-Script-Tax-Measuring-Tokenization.git
cd The-Script-Tax-Measuring-Tokenization
pip install -r requirements.txt
export PYTHONPATH=.
```

Count tokens on the included test sentences. This is the quickest step and needs no GPU:

```bash
python scripts/02_tokenize_analysis.py
```

Check the data:

```bash
python -m unittest discover tests
```

<details>
<summary><b>Every step of the pipeline</b></summary>

| Script | What it does |
|---|---|
| `get_wikipedia_corpus.py` | Downloads and cleans Punjabi Wikipedia text |
| `01_build_dataset.py` | Converts the script, pairs the sentences and makes the splits |
| `01b_translit_quality.py` | Converts there and back, and measures character errors |
| `02_tokenize_analysis.py` | Counts tokens per word and per character |
| `03_lm_eval.py` | Runs mBERT and XLM-R on both scripts |
| `04_downstream_task.py` | Compares sentiment predictions for the two scripts |
| `05_stats_report.py` | Significance tests, effect sizes and confidence intervals |
| `06_generate_plots.py` | Draws the plots |
| `07_tokenizer_ablation.py` | Trains one shared tokenizer for both scripts |
| `run_all.py` | Runs the whole pipeline once the Wikipedia text is downloaded |

Each run saves its results in a new folder under `outputs/`. If you run out of GPU memory, lower `batch_size_gpu` in `configs/base_config.yaml`.

</details>

## Explore it further

[**PolyglotBench**](https://github.com/shreemiii/PolyglotBench) takes the same question to 439 languages. It shows how four AI tokenizers split one document in each language and what that adds to the bill. It is [free to try](https://polyglot-bench.vercel.app), with no sign-up.

## Cite the paper

```bibtex
@misc{dixit2026scripttax,
  title         = {The Script Tax: Measuring Tokenization-Driven Efficiency and Latency Disparities in Multilingual Language Models},
  author        = {Dixit, Aradhya and Dixit, Shreem},
  year          = {2026},
  eprint        = {2602.11174},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL}
}
```
