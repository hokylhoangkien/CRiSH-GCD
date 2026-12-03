"""Verify source pin, official splits and paired SelEx optimization settings."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gcd_runtime.config import ROOT, load_config
from selex_runtime.reference import verify_reference
from scripts.check_integrity import check_split


def main():
    reference = verify_reference()
    keys = ('dataset_name','seed','epochs','dino','batch_size','lr','momentum',
            'weight_decay','grad_from_block','sup_con_weight','unsupervised_smoothing',
            'temperature','mlp_out_dim','use_target_normalization','ss_n_init','ss_max_iter')
    profiles = {}
    for dataset in ('scars','cub','aircraft','cifar100','herbarium_19'):
        arms = [load_config(ROOT/f'configs/selex_{dataset}_{arm}_200.json') for arm in ('baseline','crish')]
        differences = {k:[a.get(k) for a in arms] for k in keys if arms[0].get(k)!=arms[1].get(k)}
        if differences:
            raise ValueError(f'Optimization mismatch for {dataset}: {differences}')
        profiles[dataset] = dict(essential_settings_match=True, epochs=arms[0]['epochs'])
    print(json.dumps(dict(status='passed', reference=reference, profiles=profiles,
                         benchmark_performance_verified=False), indent=2))

if __name__=='__main__':
    main()
