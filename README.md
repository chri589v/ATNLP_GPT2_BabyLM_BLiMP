# Advanced Topics in Natural Language Processing (2026/27)

## Assignment 2: Group Reimplementation Project

Building an autoregressive language model in the GPT-style. The model is pretrained on the BabyLM-Strict-Small dataset and evaluated using training/validation loss - as well as on the BLiMP benchmark.

## Group 2

| Member | Academic background |
| --- | --- |
| Carl-Emil Krarup Jensen | Mathematics-Economics (UCPH) |
| Christian Stausholm Nielsen | Social Data Science (UCPH) |
| Jianing Liu | IT and Cognition (UCPH) |

## Repository Structure

```text
task1/
├── transformer.py

FINISH THIS PART AFTER JIANING HAS RUN THE CODE
WE NEED TO LINK TO THE RESULTS

```

## Requirements

- Python 3
- PyTorch
- Hugging Face `datasets`
- Hugging Face `tokenizers`

```bash
pip install -r requirements.txt
```

## Task 1: Transformer

`task1/transformer.py` contains our GPT-2-style Transformer implementation, including:

- Multi-head causal self-attention
- Transformer blocks with residual connections
- GPT-2 weight initialization
- Learned token and positional embeddings
- Weight tying between embeddings and output layer

[PRHASE IT HOW YOU WANT, JIANING]

## Task 2: Tokenizer and Data Loading

`task2/train_tokenizer.py` trains a byte-level BPE (Byte-Pair Encoding) tokenizer with a vocabulary size of 8000 on the BabyLM Strict-Small dataset (10M English words).

The trained tokenizer files:

- `babylm_bpe-vocab.json`
- `babylm_bpe-merges.txt`

are **included in the repository** and **must be used for all experiments** for reproducibility.

`task2/data_loader.py` prepares the BabyLM data stream, creates input/target chunks, and returns PyTorch DataLoaders for training and validation.

[PHRASE IT HOW YOU WANT, CHRISTIAN]

## Task 3: Experiments

[PHRASE IT HOW YOU WANT, CARL-EMIL]

### Experiment 1

Training and validation of the GPT-2 model:

- `train.py` – model training and checkpointing
- `plot_results.py` – loss visualizations

[IMG OF LOSS AND VALIDATION]

[COMPARE WITH DESMOND'S]

[THEY ARE SIMILAR]

### Experiment 2

BLiMP evaluation:

- `download_blimp.py` – downloads the BLiMP benchmark
- `evaluate_blimp.py` – evaluates trained checkpoints on BLiMP

[BLIMP IMG RESULTS]

[COMPARE WITH DESMOND'S]

[THEY ARE SIMILAR, DIFFERENCES ARE DUE TO HOW THE DATA WAS SHUFFLED, BUT ALSO THE NEW-LINE CONDITION]

## How to Run the Code

Run these commands from the repository’s root directory:

```bash
python3 -m venv .venv                       # Create a virtual environment
source .venv/bin/activate                   # Activate the environment
python -m pip install -r requirements.txt   # Install dependencies
python run.py                              # Train, evaluate and generate plots
```

The pipeline downloads the required datasets and evaluates the model after epochs 1 and 10. Settings are defined in `task3/experiment1/settings.py`.

Generated files are stored automically in:

```text
data/
└── blimp/

outputs/
├── baseline/
│   ├── checkpoints/
│   ├── figures/
│   ├── train_steps.csv
│   ├── validation.csv
│   └── epochs.csv
```

## Notes

A full run may take several hours to run depending on computational power. However, one can test that the code functions by opening:

```text
task3/experiment1/settings.py
```

and setting:

```python
SMOKE_TEST = True
```

before:
```bash
python run.py
```

This should only take a few minutes.

Also, the `.ipynb` files in `workbooks/` contain development work and sanity checks. They merely offer insights and are not required to run the experiments.
