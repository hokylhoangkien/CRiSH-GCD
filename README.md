# CRiSH-GCD

CRiSH studies whether a change to hierarchical pseudo-supervision should be
accepted based on its effect on learning. Reciprocal cross-view neighbors
propose boundaries; Keep, Abstain and Move define candidate edits; a cloned
projector step and separate legal-label probes decide which edits enter training.
The implementation uses corrected **Euclidean SelEx** with DINOv2.

[Read the paper](coursework/report/report.pdf) · [Report sources and Overleaf build](coursework/report/README.md) · [Kaggle checkpoint](https://www.kaggle.com/datasets/phanhoangkien/crish-gcd-cars-population-checkpoint) · [Model instructions](checkpoints/README.md) · [Submission checklist](coursework/SUBMISSION.md)

## Setup

Use Python 3.9–3.11. Training runs on Linux with an NVIDIA CUDA GPU; a Mac or
CPU host can run synthetic tests and build the report.

```sh
git clone https://github.com/hokylhoangkien/CRiSH-GCD.git
cd CRiSH-GCD
GCD_PYTHON=python3 bash scripts/bootstrap.sh cuda
# For CPU development, use `local` instead of `cuda`.
```

Bootstrap creates `.venv` when absent, installs pinned dependencies, verifies
SelEx and runs bounded CPU tests. It does not download image datasets or
pretrained weights. `SELEX_PYTHON` can select a separately prepared interpreter.

## Data

Place the datasets and pretrained backbone as follows:

```text
datasets/
  cars/
    cars_train/
    cars_test/
    devkit/cars_train_annos.mat
    devkit/cars_test_annos_withlabels.mat
  cub/CUB_200_2011/
    images/
    images.txt
    image_class_labels.txt
    train_test_split.txt
    attributes/image_attribute_labels.txt
  aircraft/fgvc-aircraft-2013b/
    data/images/
    data/images_variant_trainval.txt
    data/images_variant_test.txt
weights/dinov2_vitb14_reg4_pretrain.pth
```

Dataset sources: [Stanford Cars mirror](https://huggingface.co/zhengli97/prompt_learning_dataset/tree/ceb3112337fb6e1bf71534e355ca5569b63f19a6),
[CUB-200-2011](https://data.caltech.edu/records/65de6-vp158), and
[FGVC-Aircraft](https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/).
Use the original dataset partitions, not a mirror's custom split. The class
splits are the hash-checked SSB files in SelEx. Known/novel class counts are
98/98, 100/100 and 50/50; half of the known-class training images are labeled.
CUB attributes are required by the loader but are not model inputs.

The [DINOv2 register backbone](https://huggingface.co/cubert-gmbh/dinov2/tree/e2c8060a74112f7537484ed50097b1497d5f032c)
uses SHA-256 `73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71`.
Respect each provider's usage conditions; datasets and weights are not in Git.

```sh
export GCD_DATA_ROOT="$PWD/datasets"
export GCD_WEIGHTS_ROOT="$PWD/weights"
export GCD_RUNS_ROOT="$PWD/runs"
.venv/bin/python scripts/check_integrity.py --dataset scars
```

Without an image manifest, this command checks the split only. Training
preflight checks actual files, membership and a real-image CUDA backward.

## Experiments

For a new matched Cars comparison, use the paired configurations below.
They differ only in the method and whether local intervention is enabled.
Both disable intermediate evaluation and test-based model selection. These
runs are prepared, not completed measurements.

```sh
bash scripts/train_selex.sh check --config configs/submission/scars_local_seed1.json
bash scripts/train_selex.sh train --config configs/submission/scars_local_seed1.json
bash scripts/train_selex.sh check --baseline --config configs/submission/scars_baseline_seed1.json
bash scripts/train_selex.sh train --baseline --config configs/submission/scars_baseline_seed1.json
```

Fresh training performs a bounded intervention smoke before the finite full
schedule. Each run records its config, seed, environment, source hashes, PID,
logs, metrics and checkpoints under `runs/<run-id>/`. Do not launch a full run
until preflight and smoke pass. The prepared configs freeze reporting for a
new comparison; they do not undo prior exposure to historical evaluation data.

Exact historical local configs are in `configs/requested_run5/`. Set
`crish_ablation` to `full`, `no_abstain`, `no_move`, `evidence_only`,
`no_confirmation` or `random_proposal`. Random proposal shuffles supported
boundaries; reciprocal evidence still constrains Move eligibility. CUB and
Aircraft profiles use the same controller and dataset-specific source settings.

```sh
bash scripts/train_selex.sh evaluate --config /path/to/config.json --checkpoint /path/to/backbone.pt
bash scripts/train_selex.sh train --config /path/to/original/config.json --resume /path/to/resume.pt
```

Resume requires the original source, configuration and complete run artifacts.
A backbone file supports feature evaluation but cannot restore optimizer or
controller state. All/Old/New use one global Hungarian-v2 mapping.

## Released model and results

[Checkpoint instructions](checkpoints/README.md) describe the available Cars
population-policy model and its original source. It has passed hash verification,
strict DINOv2 loading and a CPU forward. It is not the model behind the local
CRiSH, CUB or Aircraft result rows. Download it from the
[public Kaggle dataset](https://www.kaggle.com/datasets/phanhoangkien/crish-gcd-cars-population-checkpoint)
or the original GitHub Release. Kaggle version 2 was downloaded back and all
10 payload files matched their SHA-256 checksums; the verification record is
[results/kaggle_checkpoint.json](results/kaggle_checkpoint.json). Model binaries
and generated submission archives are kept outside Git.

The paper reports recorded local-method summaries and component comparisons.
It distinguishes source-reported baselines from observed runs and retains
training-completion results. The group-run Cars SelEx baseline reports
80.71/92.60/74.97% All/Old/New, compared with 82.80/94.40/77.19% for local
CRiSH under the same reported conditions. These All-based summaries retain
all three metrics from each evaluation. The baseline log/configuration and
source revision still need archiving and verification. Direct image-level
error/duplicate/noise analysis and an independent final-test assessment remain
open. Only CUB has two recorded seeds; no statistical significance is claimed.

## Tests and report

```sh
.venv/bin/python scripts/run_smoke.py --code-only
.venv/bin/python scripts/check_protocol.py
.venv/bin/python scripts/build_release.py --output dist
```

CPU tests cover source-loss parity, gradients, protected labels, optimizer/RNG
isolation, neighborhood edge cases, ablations, loaders, metrics and packaging.
Each test batch has a 60-second bound. [Report build instructions](coursework/report/README.md)
regenerate tables, figures, the official LNCS PDF and Overleaf bundle from small evidence files.

The source is organized as `crish/` (controller), `selex_runtime/` (SelEx adapter),
`gcd_runtime/` (data/checkpoint/evaluation), `configs/`, `scripts/` and `tests/`.
`coursework/` contains the assignment, submission checklist and report;
`coursework/report/evidence/` contains the small experiment records.
`checkpoints/README.md` documents the externally hosted model.
SelEx is pinned to `d8107b5458f3337b2d5342f79345a976037a1265`.
Reused components and their licenses are identified in [NOTICE](NOTICE),
[SelEx MIT](upstream/SelEx/LICENSE), [third-party notices](LICENSES/THIRD_PARTY_NOTICES.txt)
and [Meta's Apache-2.0 terms](LICENSES/Apache-2.0.txt).
