# PunarLipi

*PunarLipi: Restoring Missing Characters in Classical Bengali Verse with Deep Neural Networks*.

## Files

| Path | Purpose | Paper section |
|---|---|---|
| `prepare_dataset.py`, `punarlipi/corpus.py` | Builds the benchmark from the transcription | 3.1 |
| `punarlipi/model.py` | The network | 3.2.1 to 3.2.3 |
| `punarlipi/data.py`, `train.py` | Training samples and the training loop | 3.2.4 |
| `punarlipi/decoding.py`, `predict.py` | Beam search for known and unknown gap lengths | 3.2.5 |
| `combine.py`, `punarlipi/ngram.py` | PunarLipi-C | 3.2.6 |
| `ngram_baseline.py`, `finetuning/` | Baselines | 3.3.1 |
| `punarlipi/evaluation.py`, `analysis.py` | Metrics, confidence intervals, significance tests and calibration | 3.3.2, 4 |
| `configs/` | Settings of the reported runs | 3.3.3 |

The ByT5 configuration uses the default arguments of `finetuning/train_byt5.py`. The PunarLipi-C weights selected on the validation set are specified in the commands below.

## Data

**Source.** The text is based on the 1925 edition of Kashiram Das's *Mahabharata*, edited by S. C. Chattopadhyaya. It was obtained from Bengali Wikisource and Internet Archive scans. Tesseract OCR was used to extract the text, which was then corrected manually against the original scans. Historical spellings were retained.

**Size.** The transcription contains 1,952,876 code points across 60,576 verse lines, 508 theme sections and 874 page markers. It includes 406 damage tags.

**Format.** An example is available in `data/sample_page.txt`. It includes page 330 and excerpts from pages 381 and 817, which contain damage tags. Each verse occupies a separate line. Chapter and theme headings use `[Chapter: ...]` and `[Theme: ...]`, respectively. Page endings are marked as `[page N ends here]`. Illegible text is marked with `[lu]` for a single letter, `[wu]` for part of a word and `[gap]` for a longer loss. Where known, the number of missing letters (`u`) and code points (`cp`) is included. For example, `[wu:u=2,cp=4]`. The complete transcription is not included in this repository.

**Preprocessing.** The dataset is prepared by `prepare_dataset.py` using `configs/dataset.json`. The script performs the following steps:

- Converts the text to NFC and replaces consecutive spaces with a single space.
- Splits the data by theme section using seed 1729. Each section is assigned entirely to one split.
- Excludes two lines from each section boundary (2,024 lines), duplicate lines across splits (47), lines containing damage tags (235) and lines with stray characters (22).
- Groups the remaining lines into windows of up to 765 code points. Each window belongs to a single section and page.
- Checks for near-duplicate windows using word-level 5-shingle Jaccard similarity with a threshold of 0.8. No near-duplicates were found.
- Builds the word vocabulary using only training windows and retains words that occur more than ten times. The character vocabulary includes all characters in the Bengali Unicode block and any additional characters found in the training windows.
- Samples up to three validation or test gaps of each type per window: partial letter, partial word, whole word and contiguous span.

**Splits**

| Split | Theme sections | Windows | Code points | Gaps |
|---|---:|---:|---:|---:|
| Training | 406 | 2,371 | 1,447,306 | drawn during training |
| Validation | 51 | 274 | 162,896 | 3,259 |
| Test | 51 | 338 | 199,363 | 4,019 |

The paper reports results on the 3,408 test gaps of one to four extended grapheme clusters.

## Reproducibility

All model and decoding settings were selected on the validation split. Test answers are accessed only when a script is run with `--final`. The main execution steps are outlined below. Run each script with `--help` to view its available options. Training took 8.3 h on a single Apple M5 GPU using PyTorch 2.10.

```bash
pip install -r requirements.txt
python prepare_dataset.py --source data/mahabharat.txt
python train.py --config configs/punarlipi_phase1.json --out runs/punarlipi/phase1
python train.py --config configs/punarlipi_phase2.json --init runs/punarlipi/phase1/best.pt --out runs/punarlipi/phase2
python predict.py --checkpoint runs/punarlipi/phase2/best.pt --split test --final --out results/test/punarlipi
python combine.py --checkpoint runs/punarlipi/phase2/best.pt --split test --final --weights 1 0.5 0.5 2 0.5 0 \
    --beam results/test/punarlipi/test_known_length.beam.jsonl --out results/test/combined
python analysis.py --results results/test
```

For unknown-length gaps, set `--regime unknown_length` in both `predict.py` and `combine.py`. Provide the corresponding beam file and use the weights `0.5 0.5 0 2 0 0.5`.

## License
The code is released under the MIT License (see `LICENSE`).
