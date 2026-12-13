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
run.py                          # Runs the full pipeline (Experiments 1 and 2)
requirements.txt

task1/
└── transformer.py              # GPT-2 model: attention, Transformer blocks, GPT2 class

task2/
├── train_tokenizer.py          # Trains the byte-level BPE tokenizer
├── data_loader.py              # Token stream, chunks, train/validation DataLoaders
├── babylm_bpe-vocab.json       # Trained tokenizer (use these files for all experiments)
└── babylm_bpe-merges.txt

task3/
├── experiment1/
│   ├── settings.py             # All hyperparameters and settings
│   ├── train.py                # Training and checkpointing
│   ├── data.py
│   ├── utils.py
│   └── plot_results.py         # Loss and BLiMP figures
└── experiment2/
    ├── download_blimp.py       # Downloads the BLiMP benchmark
    └── evaluate_blimp.py       # Scores checkpoints on BLiMP

outputs/baseline/               # Results of our full run (see below)
├── figures/                    # All figures shown in this README
├── epochs.csv                  # Training and validation loss per epoch
├── validation.csv              # Validation loss every 200 steps
├── train_steps.csv             # Training loss at every step
└── blimp/
    ├── epoch_01/summary.json   # BLiMP results after epoch 1
    └── epoch_10/summary.json   # BLiMP results after epoch 10

workbooks/                      # Development notebooks (not needed to run the code)
```

**Results:** the numbers and figures reported below come from the files in [`outputs/baseline/`](outputs/baseline/).

## Requirements

- Python 3
- PyTorch
- Hugging Face `datasets`
- Hugging Face `tokenizers`

```bash
pip install -r requirements.txt
```

## Task 1: Transformer

`task1/transformer.py` implements a GPT-2-style decoder-only Transformer from scratch, following the course boilerplate notebook. It has three parts:

- **`MultiHeadAttention`**: masked (causal) multi-head self-attention. A single linear layer produces the queries, keys and values, which are split into 8 heads of 64 dimensions. Each head computes scaled dot-product attention, softmax(QKᵀ/√d_k + M)·V, where the causal mask M stops every position from attending to future tokens. An optional padding mask of shape (B, 1, 1, T) is applied in the same way.
- **`TransformerBlock`**: a pre-LayerNorm block as in GPT-2, with a residual connection around each sub-layer:
  `x = x + MHA(LN(x))`, then `x = x + FFN(LN(x))`. The feed-forward network maps 512 → 2048 → 512 with a GELU (tanh approximation).
- **`GPT2`**: learned token and position embeddings (added together, then dropout), a stack of 4 Transformer blocks, a final LayerNorm and a linear output layer (512 → 8000, no bias). The output layer's weights are tied to the token embedding, and weights are initialised as in GPT-2 (N(0, 0.02), with residual projections scaled by 1/√(2·layers)). `forward()` returns raw logits of shape (B, T, 8000); the softmax is applied inside the cross-entropy loss.

With the assignment's hyperparameters (vocabulary 8,000, embedding size 512, 4 layers, 8 heads, context length 256, dropout 0.1) the model has **16,837,632 parameters**. Before training on BabyLM, we checked the model with the notebook's tests: the output shape is correct, changing a future token never changes the predictions at earlier positions, and the model learns the synthetic copy task.

## Task 2

### Tokenizer

`task2/train_tokenizer.py` trains a byte-level BPE (Byte-Pair Encoding) tokenizer with a vocabulary size of 8000 on the BabyLM Strict-Small dataset (10M English words). It uses two special tokens (`<pad>` and `<|endoftext|>`) and byte pairs must occur at least twice before they can be merged.

The trained tokenizer files:

- `babylm_bpe-vocab.json`
- `babylm_bpe-merges.txt`

are **included in the repository** (`task2/`) and **must be used in all experiments** for reproducibility.

### Data loader

`task2/data_loader.py` is mainly comprised of functions. It loads the texts from the BabyLM-Strict-Small dataset and fetches the tokenizer. Then, it gets the token stream. In this step, the separator must be either 1) 'eos' or 2) 'newline'. The "newline" separator inserts an encoded newline (\n) between consecutive texts instead of an <|endoftext|> token. Although `data_loader.py` supports newline separation, **all reported experiments use 'eos' separation**. Then, it makes "chunks" using `ids`, `block_size` and `pad_id` as inputs. This function returns `x_all` (input token sequences) and `y_all` (corresponding next token targets that are shifted by one position). A chunk is made up of 256 token positions. If the last chunk is less than 256, it will be padded using the `<pad>` token. Importantly, padded targets are ignored when calculating loss. Then the `make_collate_fn` function stacks input and target sequences into batches and builds a padding mask. The mask is used to distinguish real tokens from padding tokens. The data loader randomly assigns 5% of the chunks for validation and the rest for training, with 42 as a seed (reproducibility). Lastly, it creates data loaders with a batch size of 32, that is, the model processes up to 32 chunks per training step.

## Task 3: Experiments

All results below come from one full run of `python run.py` with the assignment's hyperparameters (Adam, learning rate 3e-4, batch size 32, gradient clipping 1.0, seed 42, 5% validation split). The run used an Apple M4 Pro (MPS) and took about 10 minutes per epoch, or **1 h 42 min** for all 10 epochs.

### Experiment 1

Training and validation of the GPT-2 model:

- `train.py` – model training and checkpointing
- `plot_results.py` – loss visualizations

**First epoch**

![Training and validation loss in the first epoch](outputs/baseline/figures/loss_epoch_01.png)

**All 10 epochs**

![Training and validation loss over 10 epochs](outputs/baseline/figures/loss_all_epochs.png)

| | Our run | Reference (course) |
| --- | --- | --- |
| Validation loss after epoch 1 | 3.523 | ≈ 3.598 |
| Validation loss after epoch 10 | 2.866 | 2.857 |
| Lowest validation loss | 2.866 (step 20,000) | – |
| Validation perplexity after epoch 10 | 17.6 | – |

The validation loss starts at 9.05, close to ln(8000) ≈ 8.99, the loss of a uniform guess over the vocabulary. It drops quickly in the first few hundred steps and then decreases steadily in every epoch. After 10 epochs it reaches **2.866**, within 0.01 of the reference value of 2.857. The training loss per epoch falls from 4.07 to 2.80 and stays close to the validation loss, so the model does not overfit noticeably within 10 epochs.

Our epoch-1 validation loss is slightly lower than the reference. Small differences like this are expected: the order in which the data is shuffled, the random train/validation split and the hardware (Apple MPS rather than a CUDA GPU) all change the exact numbers, even with the same seed and hyperparameters.

### Experiment 2

BLiMP evaluation:

- `download_blimp.py` – downloads the BLiMP benchmark
- `evaluate_blimp.py` – evaluates trained checkpoints on BLiMP

For each of the 67,000 minimal pairs, the model scores both sentences by the sum of their token log-probabilities (each sentence is preceded by `<|endoftext|>`). A pair counts as correct when the grammatical sentence gets the higher score; ties count as incorrect.

**After epoch 1**

![BLiMP accuracy per category after epoch 1](outputs/baseline/figures/blimp_epoch_01.png)

**After epoch 10**

![BLiMP accuracy per category after epoch 10](outputs/baseline/figures/blimp_epoch_10.png)

**Epoch 1 vs. epoch 10**

![BLiMP accuracy per category, epoch 1 vs. epoch 10](outputs/baseline/figures/blimp_comparison.png)

| Category | Epoch 1 | Epoch 10 | Change |
| --- | ---: | ---: | ---: |
| anaphor agreement | 74.6 | 87.8 | +13.2 |
| argument structure | 60.5 | 66.4 | +5.8 |
| binding | 61.1 | 67.6 | +6.5 |
| control raising | 60.5 | 63.9 | +3.4 |
| determiner noun agreement | 68.4 | 84.2 | +15.8 |
| ellipsis | 41.8 | 61.2 | +19.4 |
| filler gap dependency | 63.7 | 66.2 | +2.5 |
| irregular forms | 89.3 | 81.0 | −8.4 |
| island effects | 40.4 | 43.1 | +2.7 |
| npi licensing | 45.7 | 50.3 | +4.6 |
| quantifiers | 53.1 | 64.2 | +11.1 |
| s-selection | 62.1 | 74.9 | +12.8 |
| subject verb agreement | 51.8 | 63.4 | +11.6 |
| **Mean over the 13 categories** | **59.5** | **67.2** | **+7.8** |
| Accuracy over all 67,000 pairs | 57.5 | 64.8 | +7.3 |

All values are accuracies in %.

The reference result from the course is **68.2%**, the mean over the 13 categories. Our model reaches **67.2%** on the same measure, about one percentage point lower. The accuracy over all 67,000 pairs (64.8%) is lower than the category mean because the categories have different numbers of pairs (2,000 to 8,000), and some of the largest categories, such as island effects and NPI licensing, are among the hardest. Only the category mean should be compared with the reference.

Training for 10 epochs instead of 1 improves 12 of the 13 categories. The largest gains are in agreement phenomena (determiner–noun agreement +15.8, anaphor agreement +13.2, subject–verb agreement +11.6) and in ellipsis (+19.4). The model stays at or below chance (50%) on island effects (43.1%) and NPI licensing (50.3%). These phenomena depend on long-distance structure, which a small model trained on 10M words learns poorly. Irregular forms is the only category that gets worse (89.3% → 81.0%). The run-to-run differences discussed under Experiment 1 also explain why our category mean is not exactly the reference value.

## How to Run the Code

Run these commands from the repository’s root directory:

```bash
python3 -m venv .venv                       # Create a virtual environment
source .venv/bin/activate                   # Activate the environment
python -m pip install -r requirements.txt   # Install dependencies
python run.py                               # Train, evaluate and generate plots
```

The pipeline downloads the required datasets and evaluates the model after epochs 1 and 10. Settings are defined in `task3/experiment1/settings.py`.

Generated files are stored automatically in root folder.

Model checkpoints (`*.pt`) and the downloaded data in `data/` are not uploaded to the repository.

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
