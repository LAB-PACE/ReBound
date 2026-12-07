# ReBound: Continual Generalized Intent Discovery

Code for **ReBound**, a method for continual generalized intent discovery. ReBound
combines **Semantic Pseudo-Label Refinement (SPR)** with **Condition-Aware Boundary
Synthesis (CABS)** on top of a dual-view contrastive backbone, and is evaluated on
Banking77, CLINC150 and MASSIVE.

![Overview of ReBound](figures/overview.png)

*ReBound with a dual-view backbone. Both modules operate only on stage-wise
embeddings, predictions and memory samples. The thermometer marks where CABS is
activated; the snowflake denotes frozen parameters.*

## Installation

Python 3.8 is required (the experiments used 3.8.13).

```bash
pip install -r requirements.txt
```

The default BERT path is `../bert-base-uncased`; point `--bert_model` elsewhere if
your checkpoint lives in a different location.

## Data Preparation

Download Banking77, CLINC150 and MASSIVE from their official sources, then place
each one under `dataset/<name>/` (for example `dataset/banking/`). Raw data is not
redistributed here. Expected file names are controlled by `--train_file`,
`--eval_file` and `--test_file`, which default to `train.tsv` and `test.tsv` with a
validation fallback. See [`DATASET_FORMAT.md`](DATASET_FORMAT.md) for the TSV
column conventions and the class-count files used by the count-based splits.

## Quick Start

Pretrain the IND model:

```bash
python main.py --pretrain --dataset banking --n_ind_class 27 --divide_seed 0 \
  --bert_model ../bert-base-uncased --gpu_id 0
```

Run the full ReBound training branch:

```bash
python main.py --train --trainer vae_fpb --dataset banking --n_ind_class 27 \
  --divide_seed 0 --bert_model ../bert-base-uncased --use_memory \
  --proto_boundary_condition_source condproto \
  --proto_boundary_replay_mode old_ind_ood \
  --fsgcd_retrieval_strategy graph_diffusion --gpu_id 0
```

The original discovery baseline (no synthesis) is obtained with
`--trainer baseline --use_vae off`. The end-to-end Banking run used for the paper
is scripted in `run_banking_ace.sh`; that script, not the parser defaults, defines
the submitted hyperparameters.

## Reproducing the Paper

Methods run on the same code path; only the dataset argument, the number of
initial IND classes and the split differ.

| Dataset | `--dataset` | `--n_ind_class` | Continual split |
|---|---|---:|---|
| Banking77 | `banking` | `27` | 10 x 5 OOD classes |
| CLINC150 | `clinc` | `50` | 10 x 10 OOD classes |
| MASSIVE | `massive` | `19` | 10 x 4 OOD classes |

## Code Structure

```
main.py                      entry point for pretraining and continual training
data.py                      dataset loading and split handling
discovery.py                 shared discovery manager and training utilities
pretrain.py                  IND pretraining
cgid_model.py, ind_model.py  model definitions
discovery_branches/          trainer variants; discovery_vae_fpb.py is ReBound
Utils/                       losses, memory, evaluation, logging, VAE and plots
run_banking_ace.sh           reference Banking run (hyperparameter source of truth)
DATASET_FORMAT.md            dataset layout and TSV columns
figures/overview.png         framework overview (Fig. 1)
```

## Paper-to-Code Mapping

| Paper component | Implementation |
|---|---|
| SPR | `Utils/fsgcd_graph_diffusion.py`, `discovery_branches/discovery_vae_fsgcd.py` |
| CABS | `Utils/vae_proto_boundary_model.py`, `Utils/synthetic_generation.py`, `discovery_branches/discovery_vae_proto_boundary.py` |
| ReBound (SPR + CABS) | `--trainer vae_fpb` |

Several historical identifiers are kept in file names and command-line flags:
`baseline` is the original discovery branch, `vae_fpb` is the ReBound branch, and
`FSGCD`-named utilities belong to SPR. Module-level settings used in the paper:
SPR diffusion with `--fsgcd_retrieval_topk 3`, `--fsgcd_anchor_ratio 0.25`,
`--fsgcd_support_blend 0.5` and `--fsgcd_retrieval_temperature 0.2`; CABS with
`--proto_boundary_condition_source condproto` and
`--proto_boundary_replay_mode old_ind_ood`. Remaining settings (batch size,
learning rate, epochs, memory size, loss weights) are in `run_banking_ace.sh`.

## Additional Implementations

Bundled for comparison and kept in self-contained directories: `llm_implementation/`
(LLM-based continual discovery), `plpcl_multistage/` (PLPCL multistage baseline) and
`gid_implementation/` (GID and GID-FPB branches). Each directory ships its own
`requirements.txt` and a `run_banking*.sh` entry script.

## Citation

```bibtex
@inproceedings{rebound2027,
  title     = {ReBound: Continual Generalized Intent Discovery with
               Semantic Pseudo-Label Refinement and Boundary Synthesis},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2027}
}
```

The entry will be replaced with the final bibliographic record upon publication.

## License

Released under the MIT License; the `LICENSE` file will be added before the public
release.
