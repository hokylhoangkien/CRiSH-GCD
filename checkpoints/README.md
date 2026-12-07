# Trained model

Download the checkpoint from the [coursework release](https://github.com/hokylhoangkien/CRiSH-GCD/releases/tag/coursework-2026-12-03):

- `cars-population-checkpoint.tar.gz`: backbone, original run configuration, evaluation configuration and verification record.
- `model-source-119d073.tar.gz`: original training source for this model, matching all 58 recorded module hashes.
- `SHA256SUMS`: archive checksums.

The backbone SHA-256 is `8c7a8752b3445e7f65249201ba1c39490937254f6253a3dba510660e210e378a`.
It is a Cars population-policy model with local repair disabled. It is separate
from the local CRiSH results in the main paper. The saved All/Old/New is
82.60/92.25/77.94%; these are recorded results, not a new evaluation.

```sh
mkdir -p .cache/downloads
curl -fL https://github.com/hokylhoangkien/CRiSH-GCD/releases/download/coursework-2026-12-03/cars-population-checkpoint.tar.gz \
  -o .cache/downloads/cars-population-checkpoint.tar.gz
.venv/bin/python scripts/inspect_checkpoint.py \
  --archive .cache/downloads/cars-population-checkpoint.tar.gz --forward
```

The script verifies the model hash, loads it with `weights_only=True` and runs
a small CPU forward. It writes `checkpoints/shared-population-cars/evaluation_config.json`.
This configuration disables training controllers while preserving the feature
and clustering settings. On Linux CUDA with the required datasets/weights:

```sh
bash scripts/train_selex.sh evaluate --baseline \
  --config checkpoints/shared-population-cars/evaluation_config.json \
  --checkpoint checkpoints/shared-population-cars/backbone_best_ss_all.pt
```

Here `--baseline` selects the controller-free evaluation runtime; it does not
change which method produced the model. The original training schema is kept
in `config.json`. Use the separate model source to inspect or reproduce that
policy. The backbone alone cannot resume an optimizer/controller state.

## Kaggle mirror

Download from the [public Kaggle dataset](https://www.kaggle.com/datasets/phanhoangkien/crish-gcd-cars-population-checkpoint).
Version 2 was downloaded back from Kaggle; all 10 payload files matched their
SHA-256 checksums (see `results/kaggle_checkpoint.json` in the repository). It is the same population-policy model, with local repair
disabled, not the local CRiSH/CUB/Aircraft result checkpoints.

```sh
kaggle datasets download phanhoangkien/crish-gcd-cars-population-checkpoint \
  -p .cache/kaggle-crish --unzip
(cd .cache/kaggle-crish && shasum -a 256 -c SHA256SUMS)
cp .cache/kaggle-crish/model-source.tar.gz.bin .cache/kaggle-crish/model-source.tar.gz
```

The `.bin` suffix prevents Kaggle from expanding the original source archive;
copy it to the original filename only after checking its hash. Version 1 expanded the source into
`model-source/`; use the latest version for the intact archive and complete
checksum list. `dataset-metadata.json` is Kaggle metadata, not a payload file.
Install the Kaggle CLI and configure credentials as described in the
[upload guide](../coursework/SUBMISSION.md), or use the dataset page's Download button.
From the repository root, evaluate the Kaggle download on prepared Linux CUDA:

```sh
bash scripts/train_selex.sh evaluate --baseline \
  --config .cache/kaggle-crish/evaluation_config.json \
  --checkpoint .cache/kaggle-crish/backbone_best_ss_all.pt
```

To prepare a future upload, run
`python3 scripts/prepare_kaggle.py --owner phanhoangkien --output dist/kaggle-next`.
See [submission and upload details](../coursework/SUBMISSION.md).
