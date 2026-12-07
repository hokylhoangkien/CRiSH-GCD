"""Regression guard for the one-pipeline handoff and its readable runbook."""
import ast
import json
from pathlib import Path
import re
import unittest

from gcd_runtime.config import ROOT, load_config


class LayoutTests(unittest.TestCase):
    def test_source_and_research_documents_have_one_canonical_location(self):
        for path in ('docs', 'legacy', 'gcd_runtime/reliability.py',
                     'gcd_runtime/method_config.py', 'gcd_runtime/compat.py',
                     'scripts/train_proposed_linux.sh', 'scripts/start_dinov2_linux.sh',
                     'configs/revision2', 'configs/final_only', 'configs/train'):
            self.assertFalse((ROOT/path).exists(), path)
        root_documents = {p.name for p in ROOT.glob('*.md')}
        self.assertEqual(root_documents, {'README.md'})
        self.assertFalse((ROOT/'presentation').exists())
        self.assertTrue((ROOT/'upstream/SelEx.SNAPSHOT.json').is_file())
        self.assertFalse((ROOT/'upstream/HypCD').exists())
        self.assertTrue((ROOT/'coursework/report/report.tex').is_file())
        profiles = set()
        for path in (ROOT/'configs').glob('*.json'):
            cfg = json.loads(path.read_text())
            if 'method' in cfg:
                profiles.add(load_config(path)['method'])
        self.assertEqual(profiles, {'crish', 'baseline'})

    def test_readme_local_links_and_single_train_command_exist(self):
        text = (ROOT/'README.md').read_text()
        for target in re.findall(r'\]\(([^)]+)\)', text):
            if '://' not in target:
                self.assertTrue((ROOT/target.split('#')[0]).is_file(), target)
        self.assertIn('bash scripts/train_selex.sh', text)
        self.assertIn('GCD_PYTHON=python3 bash scripts/bootstrap.sh cuda', text)
        self.assertIn('devkit/', text)

    def test_public_trainer_routes_only_to_the_shared_crish_loop(self):
        tree = ast.parse((ROOT/'selex_runtime/trainer.py').read_text())
        train = next(node for node in tree.body if getattr(node, 'name', None) == 'run')
        self.assertTrue(any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                            and node.func.id == 'train_strict' for node in ast.walk(train)))


def test_submission_profiles_match_and_disable_test_selection():
    full=load_config(ROOT/'configs/submission/scars_local_seed1.json')
    base=load_config(ROOT/'configs/submission/scars_baseline_seed1.json')
    assert full['method']=='crish' and base['method']=='baseline'
    assert full['crish']['enabled'] and not base['crish']['enabled']
    assert {k:v for k,v in full.items() if k not in ('method','crish')} == {k:v for k,v in base.items() if k not in ('method','crish')}
    assert {k:v for k,v in full['crish'].items() if k!='enabled'} == {k:v for k,v in base['crish'].items() if k!='enabled'}
    assert not full['report_best_old_test'] and full['ss_eval_every_epochs']==full['test_every_epochs']==0
    assert full['evaluation_rng']=='isolated'
