"""Exercise the actual SelEx-only release outside Git, without data or weights."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from unittest import TestCase
from gcd_runtime.config import ROOT

class ReleaseTests(TestCase):
    def test_clean_archive_is_complete_and_runs_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            result=subprocess.run([sys.executable,'scripts/build_release.py','--output',tmp],cwd=ROOT,capture_output=True,text=True,check=True,timeout=20)
            path=Path(json.loads(result.stdout)['archive'])
            with tarfile.open(path) as archive:
                members=archive.getmembers();prefix=Path(members[0].name).parts[0]
                for member in members:
                    target=Path(tmp)/member.name
                    self.assertTrue(target.resolve().is_relative_to(Path(tmp).resolve()))
                    self.assertTrue(member.isfile())
                    self.assertNotIn('HypCD',Path(member.name).parts)
                    self.assertNotIn(target.suffix,('.pt','.pth','.ckpt'))
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(archive.extractfile(member).read())
            root=Path(tmp)/prefix
            manifest=json.loads((root/'release_manifest.json').read_text())
            self.assertEqual(manifest['baseline_families'],['selex'])
            for name,expected in manifest['files'].items():self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),expected)
            result=subprocess.run([sys.executable,'scripts/bootstrap_upstream.py'],cwd=root,capture_output=True,text=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            for dataset in manifest['datasets']:
                for arm in ([],['--baseline']):
                    result=subprocess.run(['bash','scripts/train_selex.sh','--dataset',dataset,'--dry-run',*arm],cwd=root,
                        env=dict(os.environ,SELEX_PYTHON=sys.executable),capture_output=True,text=True,timeout=10)
                    self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                    self.assertIn('"dataset_name": "'+dataset+'"',result.stdout)
