# SPR-CABS Submission Code

This package contains the code needed to conduct and analyze the submitted
continual generalized intent discovery experiments for the proposed method.

## Paper-to-Code Module Names

The paper names the two proposed modules as:

- **Semantic Pseudo-Label Refinement (SPR)**: implemented by graph-based
  pseudo-label refinement utilities in `Utils/fsgcd_graph_diffusion.py`.
- **Condition-Aware Boundary Synthesis (CABS)**: implemented by the
  prototype-conditioned boundary synthesis utilities in
  `Utils/vae_proto_boundary_model.py`, `Utils/synthetic_generation.py`, and
  `discovery_branches/discovery_vae_proto_boundary.py`.

For reproducibility, several historical development identifiers remain in file
names and command-line arguments. In particular, `baseline` enables the original
discovery training branch, `vae_fpb` enables the submitted SPR+CABS branch, and
`FSGCD`-named utilities correspond to the SPR component.

## Included Code

- `main.py`: main training and evaluation entry point.
- `data.py`: dataset loading and split handling.
- `discovery.py`: shared discovery manager and training utilities.
- `pretrain.py`: IND pretraining logic.
- `cgid_model.py`, `ind_model.py`: model definitions.
- `discovery_branches/discovery_vae_fpb.py`: submitted SPR+CABS training branch.
- `discovery_branches/discovery_vae_proto_boundary.py`: CABS utilities.
- `discovery_branches/discovery_vae_fsgcd.py`: SPR helper methods used by the submitted branch.
- `Utils/fsgcd_graph_diffusion.py`: default SPR graph-diffusion refinement code.
- `Utils/vae_proto_boundary_model.py`, `Utils/synthetic_generation.py`: CABS generation code.
- `Utils/stage_loss_diagnostics.py`: stage-level OOD confusion and class-metric diagnostics.
- `Utils/proto_boundary_evidence.py`: CABS condition-source evidence export.
- `Utils/plt.py`: plotting utilities required by the included evidence exports.
- `Utils/`: shared loss, memory, evaluation, logging, and utility modules.
- `run_banking_ace.sh`: example Banking command script.
- `DATASET_FORMAT.md`: expected dataset directory layout and TSV columns.
- `llm_implementation/`: minimal LLM continual intent discovery implementation
  used as the LLM experiment code for this task. It keeps the multi-dataset
  training code, with `llm_implementation/run_banking_ace.sh` provided as the
  shell entry example.
- `plpcl_multistage/`: minimal PLCPL/PLPCL multistage implementation used as
  another comparison code path. It keeps multi-dataset training code, with
  `plpcl_multistage/run_banking_multistage.sh` provided as the shell entry
  reference.
- `gid_implementation/`: root GID branch implementation, packaged separately
  because it has overlapping file names with the submitted SPR+CABS code. It
  includes `gid_implementation/run_banking_gid.sh` as a Banking shell entry
  reference.
- `log/`: anonymized reference training logs for the submitted runs.
- `requirements.txt`: Python package requirements.

## Excluded Artifacts

Large generated artifacts are intentionally excluded from the submission code
package, including pretrained model weights, raw dataset TSV files, result
folders, checkpoints, stage images, and historical exploratory branches not
used by the submitted analysis. The included `log/` files are anonymized
reference logs; they contain experiment arguments and metrics only, without
local paths, user names, contact information, or affiliation text. Running
`run_banking_ace.sh` can regenerate logs and result artifacts.

The `log/` directory is intentionally included in this code package as
anonymized reference output. This keeps the reproducibility evidence inside the
submitted archive instead of relying on external web links.

Data preprocessing is implemented in `data.py`; raw datasets are not included in
this code package.
Place the Banking dataset under `dataset/banking/` before running experiments.
The expected split file names are controlled by `--train_file`, `--eval_file`,
and `--test_file`; by default the code uses `train.tsv`, validation fallback,
and `test.tsv`.
See `DATASET_FORMAT.md` for the exact TSV column conventions and class-count
files used by the count-based splits.

## Public Release

The source code is intended to be made publicly available upon publication.
The final public-release license file is not included in this anonymous
submission package.

## Environment

The experiments were run in the following environment:

- OS: Ubuntu 18.04.6 LTS, Linux kernel 4.15.0-213-generic.
- CPU: Intel Xeon Gold 6130 @ 2.10GHz, 4 sockets, 16 cores per socket, 128
  logical CPUs.
- Memory: 125 GB system RAM.
- GPU: NVIDIA RTX A6000 48 GB GPUs and Tesla P100 16 GB GPUs.
- NVIDIA driver / CUDA: driver 470.86, CUDA 11.4 reported by `nvidia-smi`.
- Python: 3.8.13.
- Key packages: PyTorch 1.12.1+cu113, Transformers 4.46.3,
  pytorch-pretrained-bert 0.6.2, NumPy 1.23.5, Pandas 2.0.3, SciPy 1.10.1,
  scikit-learn 1.3.2, Matplotlib 3.7.5, Seaborn 0.13.2,
  umap-learn 0.5.7, tqdm 4.67.1.

Install dependencies with:

```bash
pip install -r requirements.txt
```

The default BERT path is `../bert-base-uncased`. Change it with `--bert_model`
if your local checkpoint is elsewhere.

## LLM Implementation

The LLM implementation from `cgid_-llm` is included under
`llm_implementation/`. The training code keeps support for Banking, CLINC, and
MASSIVE dataset configuration, while `run_banking_ace.sh` is included as the
entry reference script inside that directory. Raw datasets, extra launch scripts,
analysis-only documents, logs, result directories, cached Python bytecode, and
local model weights are excluded from the submission package.

Install its additional dependencies with:

```bash
pip install -r llm_implementation/requirements.txt
```

Before running an LLM script, provide credentials through environment variables;
API keys are not stored in the package:

```bash
cd llm_implementation
export LLM_BACKEND=deepseek
export DEEPSEEK_API_KEY="..."
bash run_banking_ace.sh
```

The included LLM reference script expects Banking dataset files under
`llm_implementation/dataset/banking/` and writes generated outputs to local
directories such as `logs/`, `results/`, `stage_result_logs/`, and
`test_results/`.

## PLPCL Implementation

The PLCPL/PLPCL multistage implementation is included under
`plpcl_multistage/`. The code keeps support for Banking, CLINC, and MASSIVE
dataset configuration, while `run_banking_multistage.sh` is included as the
entry reference script inside that directory. Raw datasets, dataset-preprocessing helpers, logs,
result directories, repeat-seed experiment folders, pretrained model weights,
cached Python bytecode, and local machine paths are excluded from the submission
package.

Install its additional dependencies with:

```bash
pip install -r plpcl_multistage/requirements.txt
```

The included reference script expects Banking dataset files under
`plpcl_multistage/dataset/banking/`:

```bash
bash plpcl_multistage/run_banking_multistage.sh
```

## GID Branch Implementation

The root GID branch is included under `gid_implementation/`. It keeps the GID
and GID-FPB training code in its own directory so it does not overwrite the
submitted SPR+CABS files. Raw datasets, logs, generated results, checkpoints,
local pretrained weights, seed-experiment folders, and cached Python bytecode
are excluded.

The included Banking reference script is:

```bash
cd gid_implementation
bash run_banking_gid.sh
```

For the GID-FPB branch:

```bash
TRAINER=gid_fpb bash run_banking_gid.sh
```

## Example Commands

Pretrain the IND model:

```bash
python main.py \
  --pretrain \
  --dataset banking \
  --n_ind_class 27 \
  --divide_seed 0 \
  --bert_model ../bert-base-uncased \
  --gpu_id 0
```

Run the submitted SPR+CABS discovery branch:

```bash
python main.py \
  --train \
  --trainer vae_fpb \
  --dataset banking \
  --n_ind_class 27 \
  --divide_seed 0 \
  --bert_model ../bert-base-uncased \
  --use_memory \
  --proto_boundary_condition_source condproto \
  --proto_boundary_replay_mode old_ind_ood \
  --fsgcd_retrieval_strategy graph_diffusion \
  --gpu_id 0
```

Run the original baseline discovery branch:

```bash
python main.py \
  --train \
  --trainer baseline \
  --dataset banking \
  --n_ind_class 27 \
  --divide_seed 0 \
  --bert_model ../bert-base-uncased \
  --use_vae off \
  --gpu_id 0
```

Run the same submitted branch on CLINC150:

```bash
python main.py \
  --train \
  --trainer vae_fpb \
  --dataset clinc \
  --n_ind_class 50 \
  --divide_seed 0 \
  --bert_model ../bert-base-uncased \
  --use_memory \
  --proto_boundary_condition_source condproto \
  --proto_boundary_replay_mode old_ind_ood \
  --fsgcd_retrieval_strategy graph_diffusion \
  --gpu_id 0
```

Run the same submitted branch on MASSIVE:

```bash
python main.py \
  --train \
  --trainer vae_fpb \
  --dataset massive \
  --n_ind_class 19 \
  --divide_seed 0 \
  --bert_model ../bert-base-uncased \
  --use_memory \
  --proto_boundary_condition_source condproto \
  --proto_boundary_replay_mode old_ind_ood \
  --fsgcd_retrieval_strategy graph_diffusion \
  --gpu_id 0
```

## Key Parameters

- `--trainer baseline`: enables the original discovery training branch.
- `--trainer vae_fpb`: enables the submitted SPR+CABS branch.
- `--fsgcd_retrieval_strategy`: SPR retrieval/refinement strategy; this
  submission package keeps the default `graph_diffusion` method.
- `--fsgcd_retrieval_topk`: SPR retrieval neighbor count.
- `--fsgcd_anchor_ratio`: anchor-sample ratio for graph diffusion.
- `--fsgcd_support_blend`: interpolation weight between base and graph-refined targets.
- `--fsgcd_retrieval_temperature`: retrieval-weight temperature.
- `--proto_boundary_condition_source`: CABS condition source.
- `--proto_boundary_replay_mode`: CABS replay source.
- `--proto_boundary_replay_ratio`: replay interpolation strength.
- `--num_vae_samples_per_batch`: number of generated CABS samples per batch.

## Final Hyperparameters

The complete executable training configuration is provided in
`run_banking_ace.sh`. Treat that script as the source of truth for the submitted
runs. Some parser defaults in `Utils/main_helpers.py` are conservative runtime
defaults; when a value differs, the final submitted setting is the value passed
by `run_banking_ace.sh`. Non-module training settings such as batch size,
learning rate, epochs, memory size, loss weights, and replay options should be
read from that script. The final module-specific settings are:

| Module | Parameter | Final value |
|---|---:|---:|
| SPR | `--fsgcd_retrieval_strategy` | `graph_diffusion` |
| SPR | `--fsgcd_retrieval_topk` | `3` |
| SPR | `--fsgcd_anchor_ratio` | `0.25` |
| SPR | `--fsgcd_support_blend` | `0.5` |
| SPR | `--fsgcd_retrieval_temperature` | `0.2` |
| CABS | `--num_vae_samples_per_batch` | `50` |
| CABS | `--num_synthetic_samples_per_view` | `30` |
| CABS | `--vae_latent_dim` | `256` |
| CABS | `--vae_hidden_dim` | `512` |
| CABS | `--vae_beta` | `0.1` |
| CABS | `--vae_noise_scale` | `1.5` |
| CABS | `--vae_lr` | `1e-4` |
| CABS | `--proto_vae_inner_radius_min/max` | `0.35 / 1.0` |
| CABS | `--proto_vae_outer_radius_min/max` | `1.25 / 2.0` |
| CABS | `--proto_boundary_condition_source` | `condproto` |
| CABS | `--proto_boundary_replay_mode` | `old_ind_ood` |
| CABS | `--proto_boundary_replay_ratio` | `0.1` |

Dataset-specific differences are limited to the dataset argument, the number of
initial IND classes, and the continual split:

| Dataset | `--dataset` | `--n_ind_class` | Continual split |
|---|---|---:|---|
| Banking77 | `banking` | `27` | `10 x 5` OOD classes |
| CLINC150 | `clinc` | `50` | `10 x 10` OOD classes |
| MASSIVE | `massive` | `19` | `10 x 4` OOD classes |

## Analysis Exports

The package only keeps the analysis code needed for scatter/evidence plotting
and the two module-evidence exports:

- `Utils/stage_loss_diagnostics.py` exports stage-level OOD confusion matrices
  and per-class metrics for SPR evidence.
- `Utils/proto_boundary_evidence.py` exports CABS condition-source quality
  evidence.
- `Utils/plt.py` provides the scatter/evidence plotting utilities used by those
  exports.
