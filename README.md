# PII detection in Kazakh, Russian and code-switched LLM prompts

Code and data for the paper "Accuracy and Latency of Personal Data Detection in Kazakh, Russian and Code-Switched LLM Prompts" (Amina Dossan, Nazerke Abzhamal, Aivar Sakhipov; School of Software Engineering, Astana IT University).

**Research question:** How do rule-based, NER-based and hybrid approaches compare in recall and processing time when detecting personal data in Kazakh, Russian and code-switched Kazakh–Russian prompts, relative to English prompts?

The repository contains a synthetic benchmark with valid Kazakhstani identifiers (IIN, KZ IBAN, +7 phone numbers), eight detectors behind one interface (rules, three NER models, their hybrids with the rules, Microsoft Presidio), an entity-level scorer with latency measurement, hypothesis tests and the figures of the paper. Every number in the `results*` directories is produced by the code below.

## Structure
```
src/resources.py              entity taxonomy, name, place and organisation pools, gazetteers
src/generate_prompts.py       main set: template-based generator, gold spans recorded at generation time
src/generate_hard.py          hard set: casual prompts without field labels, one perturbation each
src/detectors.py              RuleDetector, NERDetector (spaCy), HFNERDetector, HybridDetector, PresidioDetector
src/evaluate.py               predictions, latency, metrics, bootstrap CIs, Fisher, McNemar and Wilcoxon tests
src/seed_robustness.py        re-runs the evaluation with seeds 1-5
src/plots.py                  diagnostic figures for one results directory
src/make_figures.py           figures of the paper
src/export_error_sample.py    stratified sample of errors for two coders
src/kappa.py                  Cohen's kappa between the coders
src/tests/test_detectors.py   unit tests
data/prompts.jsonl            main set: 240 prompts (60 per condition), 988 gold entities
data/prompts_hard.jsonl       hard set: 160 prompts (40 per condition), 612 gold entities
results_cpu/                  main set, all detectors on the CPU
results_gpu/                  main set, transformer models on the GPU
results_hard/                 hard set, transformer models on the GPU
results/                      seed robustness check
figures/                      figures of the paper
```

## Installation
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-extra.txt
pip install https://github.com/explosion/spacy-models/releases/download/xx_ent_wiki_sm-3.8.0/xx_ent_wiki_sm-3.8.0-py3-none-any.whl
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
python src/tests/test_detectors.py
```
For GPU timing, install the CUDA build of torch (see https://pytorch.org/get-started/locally), for example:
```
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available())"
```

## Reproducing the paper
```
python src/generate_prompts.py --n 60 --seed 42 --out data/prompts.jsonl
python src/generate_hard.py --n 40 --seed 7 --out data/prompts_hard.jsonl

python src/evaluate.py --data data/prompts.jsonl --out results_cpu --runs 5 --device cpu --detectors rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,ner_wikineural,hybrid_wikineural,presidio
python src/evaluate.py --data data/prompts.jsonl --out results_gpu --runs 5 --device cuda --detectors rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,ner_wikineural,hybrid_wikineural,presidio
python src/evaluate.py --data data/prompts_hard.jsonl --out results_hard --runs 5 --device cuda --detectors rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,ner_wikineural,hybrid_wikineural,presidio
python src/seed_robustness.py rule,ner,hybrid,ner_kaznerd,hybrid_kaznerd,presidio cuda

python src/make_figures.py results_cpu figures results_gpu
```
Use `--device cpu` and `cpu` if there is no GPU. Only the Hugging Face models run on the GPU; rules, spaCy and Presidio always run on the CPU.

| Detector name | Model |
|---|---|
| `rule` | regular expressions with check-digit validation, gazetteers, legal-form patterns |
| `ner`, `hybrid` | spaCy `xx_ent_wiki_sm` (WikiNER) |
| `ner_wikineural`, `hybrid_wikineural` | `Babelscape/wikineural-multilingual-ner` (mBERT; CC BY-NC-SA) |
| `ner_kaznerd`, `hybrid_kaznerd` | `yeshpanovrustem/xlm-roberta-large-ner-kazakh` (XLM-R large fine-tuned on KazNERD, about 2.2 GB) |
| `presidio` | Microsoft Presidio Analyzer, default English pipeline, score threshold 0.4 |

Models are downloaded from Hugging Face on first use. Labels outside the study taxonomy are dropped, and their counts are written to `environment.json`. Latency is the median of five runs per prompt after 20 warm-up prompts.

## Error coding
```
python src/export_error_sample.py --results results_gpu --pipeline hybrid_kaznerd --n 100 --out results_gpu/error_sample.csv
python src/kappa.py results_gpu/error_sample.csv
```
Two coders fill the `coder_A` and `coder_B` columns independently, following the codebook in `export_error_sample.py`.

## Reproducibility
Detection metrics are deterministic for a fixed seed. Latency depends on the hardware and its power settings. The reported times were measured on a Windows 11 laptop with a 12th-generation Intel Core CPU (16 threads) and an NVIDIA GeForce RTX 3050 Laptop GPU, Python 3.12.10, torch 2.14.1+cu126 and transformers 5.23.0; each results directory records its environment in `environment.json`.

## Data and privacy
All prompts are synthetic. IINs and IBANs are random numbers that only satisfy the checksum rules, and names are common first names and surnames combined at random. No real personal data is used, and no prompt is sent to an external service.

## Limitations
- Both sets are generated from a small number of templates, and the identifier rules use the same formats as the generator, so the rules' recall on identifiers is an upper bound.
- The NER models were trained on other data (WikiNER, WikiNEuRal, KazNERD); their labels are mapped to the study taxonomy.
- No prompts written by real users are included.
