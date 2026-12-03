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
