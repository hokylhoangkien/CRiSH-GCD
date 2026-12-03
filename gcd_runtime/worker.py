"""Internal SelEx worker, launched only after the bounded CUDA/data gate."""
import sys
from .config import ROOT, load_config


def configure_environment(run_dir, cfg=None):
    from selex_runtime.reference import configure_environment as configure_selex
    cfg = cfg or dict(baseline_family='selex', dino='v2')
    if cfg.get('baseline_family', 'selex') != 'selex':
        raise ValueError('Historical Hyp-SelEx is not distributed in this release')
    return configure_selex(run_dir, cfg)


def main():
    config_path, run_dir, mode, checkpoint, *extra = sys.argv[1:]
    cfg = load_config(config_path)
    if cfg.get('baseline_family') != 'selex':
        raise ValueError('Select a supported SelEx configuration')
    if mode not in ('train', 'evaluate', 'monitor', 'select'):
        raise ValueError('Unsupported worker mode')
    epoch_mode = mode in ('monitor', 'select')
    epoch = int(extra[0]) if epoch_mode and len(extra) == 1 else None
    if (epoch_mode and (epoch is None or not 0 <= epoch < cfg['epochs'])) or (not epoch_mode and extra):
        raise ValueError('Monitor requires exactly one valid zero-based epoch')
    configure_environment(run_dir, cfg)
    from selex_runtime.trainer import run
    return run(cfg, run_dir, mode, checkpoint, epoch)


if __name__ == '__main__':
    main()
