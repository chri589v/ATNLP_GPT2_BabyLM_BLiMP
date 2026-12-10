# Advanced Topics in Natural Language Processing (2026/27)

## Assignment 2: Group Reimplementation Project

Building an autoregressive language model in the GPT-style, pretrained on the BabyLM-Strict-Small dataset, and evaluated using training/validtion loss, as well as on the BLiMP benchmark.

## Group 2

| Member | Background |
| --- | --- |
| Carl-Emil Krarup Jensen | Mathematics-Economics (UCPH) |
| Jianing Liu | IT and Cognition (UCPH) |
| Christian Stausholm Nielsen | Social Data Science (UCPH) |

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

[IT MUST BE CLEAR HAVE TO RUN THE CODE!]
[DESCRIBE HOW THE CODE IS STRUCTURED IS SECONDARY]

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

## Task 3: Experiments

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


## Run the full pipeline

Run these commands from the repository’s root directory (macOS/Linux):

```bash
python3 -m venv .venv                       # Create a virtual environment
source .venv/bin/activate                   # Activate the environment
python -m pip install -r requirements.txt   # Install dependencies
python run.py                              # Train, evaluate and generate plots
```

The pipeline downloads the required datasets and evaluates the model after epochs 1 and 10. Settings are defined in `task3/experiment1/settings.py`; results are saved in `outputs/baseline/`.

## Notes

- The tokenizer files in `task2/` must remain unchanged to reproduce the reported results.
- The notebooks in `workbooks/` contain development work and sanity checks and are not required to run the final experiments.
