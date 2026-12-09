# ATNLP Reproduction Project: GPT-2 on BabyLM

Group project for *Advanced Topics in Natural Language Processing (2026/27)*.

We implement a GPT-2-style language model from scratch, pretrain it on the BabyLM Strict-Small dataset (10M words), and evaluate it using training/validation loss and the BLiMP benchmark.

## Repository Structure

```text
task1/
├── transformer.py

task2/
├── train_tokenizer.py
├── data_loader.py
├── babylm_bpe-vocab.json
└── babylm_bpe-merges.txt

task3/
├── experiment1/
│   ├── train.py
│   ├── run.py
│   ├── data.py
│   ├── settings.py
│   ├── utils.py
│   └── plot_results.py
│
└── experiment2/
    ├── download_blimp.py
    └── evaluate_blimp.py

workbooks/
├── chris.ipynb
└── jianing.ipynb
```

## Requirements

- Python 3
- PyTorch
- Hugging Face `datasets`
- Hugging Face `tokenizers`

Install dependencies with:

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

## Task 2: Tokenizer and Data Loading

`task2/train_tokenizer.py` trains a byte-level BPE tokenizer with a vocabulary size of 8000 on the BabyLM Strict-Small dataset.

The trained tokenizer files:

- `babylm_bpe-vocab.json`
- `babylm_bpe-merges.txt`

are included in the repository and should be used for all experiments.

`task2/data_loader.py` prepares the BabyLM data stream, creates input/target chunks, and returns PyTorch DataLoaders for training and validation.

### Quick Check

From the repository root:

```bash
python task2/data_loader.py
```

This verifies that:

- Batch shapes are correct
- Targets are shifted versions of the inputs
- Token IDs fit within the vocabulary

## Task 3: Experiments

### Experiment 1

Training and validation of the GPT-2 model:

- `train.py` – model training and checkpointing
- `run.py` – pipeline entry point
- `plot_results.py` – loss visualizations

### Experiment 2

BLiMP evaluation:

- `download_blimp.py` – downloads the BLiMP benchmark
- `evaluate_blimp.py` – evaluates trained checkpoints on BLiMP

## Notes

- Run all scripts from the repository root.
- The tokenizer files in `task2/` must remain unchanged to reproduce the reported results.
- The notebooks in `workbooks/` contain development work and sanity checks and are not required to run the final experiments.
