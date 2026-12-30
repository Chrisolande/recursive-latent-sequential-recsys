<h1 align="center">RefineRec</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://lightning.ai/"><img src="https://img.shields.io/badge/Lightning-2.0%2B-792ee5?logo=lightning&logoColor=white" alt="Lightning"></a>
  <a href="https://wandb.ai/olandechris-/refinerec/reports/RefineRec-Bayesian-Optimization-and-Five-Seed-Validation--VmlldzoxNzc5NjQwNA?accessToken=egmmekquwgr4ygitbfcg578evciwogl5q9br61ooksbnaenypd4qznvduncqizzh"><img src="https://img.shields.io/badge/W%26B-Report-ffbe00?logo=weightsandbiases&logoColor=black" alt="W&B Report"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e" alt="License"></a>
</p>

**RefineRec** is a sequential recommender system that predicts the next item a user will interact with from their past history. Instead of relying on item IDs alone (which fail on new products), it encodes product titles and descriptions into 384-dimensional embeddings (`all-MiniLM-L6-v2`) and refines a user preference vector over multiple gated recurrent steps before scoring candidate items.

Built in **PyTorch Lightning** with Weights & Biases Bayesian sweeps, it is benchmarked on Amazon **Luxury Beauty** across 5 independent random seeds.

## 5-Seed Results (100-Candidate Ranking)

| Metric | Mean ± Std | Range [Min, Max] |
| --- | :---: | :---: |
| **Best NDCG@10** | **`0.5859 ± 0.0076`** | `0.5711 - 0.5919` |
| **Terminal NDCG@10** | **`0.5840 ± 0.0068`** | `0.5711 - 0.5906` |
| Best-to-Terminal Drop | `0.0019 ± 0.0014` | `0.0000 - 0.0043` |
| Best Epoch | `21.4 ± 10.9` | `12 - 39` |

| Seed | W&B Run | Best NDCG@10 | Terminal NDCG@10 | Best Epoch | Epochs |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `42` | `wulq23cc` | `0.57114` | `0.57114` | `39` | `40` |
| `43` | `66ozl5pr` | `0.58612` | `0.58421` | `24` | `30` |
| `44` | `25s48rlx` | `0.59091` | `0.58660` | `17` | `23` |
| `45` | `rovxc1wb` | **`0.59188`** | **`0.59064`** | `12` | `18` |
| `46` | `04051a7l` | `0.58926` | `0.58736` | `15` | `21` |

Protocol: 1 ground-truth target + 99 sampled negatives across seeds `42-46` with the best Bayesian config (`outer_steps=3`, `inner_steps=4`, `core_depth=6`, `preference_scale=0.1036`, `temperature=0.5695`, `lr=2.33e-4`).

## Install

```bash
uv sync --all-extras
```

Or with `pip`:

```bash
pip install -e ".[automation,dev]"
```

## Use

### Python

```python
import pytorch_lightning as pl
import torch
from refinerec import (
    EMACallback,
    RefineRecConfig,
    RefineRecDataModule,
    RefineRecLightning,
    generate_causal_interaction_pairs,
    load_user_sequences,
)

config = RefineRecConfig(outer_steps=3, inner_steps=4, core_depth=6, preference_scale=0.1036, temperature=0.5695, learning_rate=2.33e-4, batch_size=128, max_epochs=40)
item_embeddings = torch.load("data/sbert_item_embeddings.pt")
train_pairs, val_pairs = generate_causal_interaction_pairs(load_user_sequences("data/Luxury_Beauty_5.txt"))
dm = RefineRecDataModule(train_pairs=train_pairs, val_pairs=val_pairs, num_items=item_embeddings.size(0), config=config)
pl.Trainer(max_epochs=config.max_epochs, callbacks=[EMACallback(decay=config.ema_decay)], accelerator="auto").fit(RefineRecLightning(item_embeddings, config), datamodule=dm)
```

### CLI

```bash
refinerec-train
refinerec-final-automation
```

## Reproducing

```bash
# 1. Extract SBERT item embeddings
python -c 'from refinerec.embeddings import extract_sbert_item_embeddings; extract_sbert_item_embeddings("data/Luxury_Beauty_5.txt", "data/Luxury_Beauty_5_text_name_dict.pkl", "data/sbert_item_embeddings.pt", "sentence-transformers/all-MiniLM-L6-v2")'

# 2. Train & evaluate
python -m refinerec.training.trainer

# 3. Tests & lint
pytest tests/ -v && ruff check refinerec automation tests
```

## License

Released under the [MIT License](LICENSE).
