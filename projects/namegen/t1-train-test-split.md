# T1 — Train/Test Split

**Depends on:** D1 (done) — tokenizer must be built from train names only.

## Problem

`Trainer` evaluates loss on the current training batch. All reported losses are train losses — meaningless for comparing generalization.

## Design

Split the raw name list before building the tokenizer or tensors. Tokenizer is fit on train names only.

### Split

- Shuffle `list[str]` with a fixed seed, slice 90% train / 10% test.
- Split at the name level so no name appears in both sets.
- `train_frac=0.9`, `seed=None` as defaults. `None` draws a random seed at call time.

## Interface changes

**`dataset.py`**

```python
Dataset = namedtuple("Dataset", "train test tokenizer")
# train: Batch, test: Batch, tokenizer: CharTokenizer

def split_names(
    names: list[str],
    train_frac: float = 0.9,
    seed: int | None = None,
) -> tuple[list[str], list[str]]:
    ...

def uk_towns_and_counties_split(
    data_path: str,
    train_frac: float = 0.9,
    seed: int | None = None,
) -> Dataset:
    names = uk_towns_and_counties_list(data_path)
    train_names, test_names = split_names(names, train_frac, seed)
    tokenizer = CharTokenizer(train_names)
    return Dataset(make_batch(train_names, tokenizer), make_batch(test_names, tokenizer), tokenizer)
```

`uk_towns_and_counties` (no-split version) stays for notebooks that don't need split yet.

**`train.py`**

`Trainer.__init__` takes `dataset: Dataset` instead of `data: Batch` + `test_data: Batch | None`. After the final training step, `run_scenario` evaluates `dataset.test`.

`Result` gains `test_loss: float | None` (None when no test data passed).

**Notebooks**

Switch from `uk_towns_and_counties` to `uk_towns_and_counties_split`. Pass `Dataset` to `Trainer`. Print `r.test_loss` alongside train loss.

## What does not change

- `InfiniteDataLoader` samples only from the train `Batch`.
- `calculate_loss` unchanged.
- No val split yet (T2).

## Acceptance criteria

- Test loss reported at end of every training run.
- Test set never touched during training.
- `test_loss > train_loss` for all models (basic leakage sanity check).
- Test set size ≈ 10% of total names.

## Verification

```python
from namegen.dataset import split_names, uk_towns_and_counties_list

names = uk_towns_and_counties_list('../data')
train_names, test_names = split_names(names, train_frac=0.9, seed=0)
assert len(set(train_names) & set(test_names)) == 0
assert abs(len(test_names) / len(names) - 0.1) < 0.01
```

## Implementation steps

1. Add `split_names` and `uk_towns_and_counties_split` to `dataset.py`; export from `__all__`.
2. Add unit tests: no-overlap, correct sizes.
3. Update `Trainer.__init__` to accept `test_data: Batch | None = None`; compute `test_loss` in `run_scenario`.
4. Add `test_loss: float | None` to `Result`.
5. Update notebooks to use `uk_towns_and_counties_split` and log test loss.
6. Retrain all models; update README with test losses.

## Estimate

2h
