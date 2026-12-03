"""The distributed SelEx snapshot must reject source or manifest tampering."""
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
from selex_runtime.reference import verify_reference
from gcd_runtime.readiness import verify_upstream

class UpstreamPinTests(TestCase):
    def test_current_reference_is_verified_selex(self):
        self.assertEqual(verify_upstream(), verify_reference())
        self.assertEqual(verify_reference()['kind'], 'verified_selex_snapshot')

    def test_source_and_pin_tampering_are_rejected(self):
        import hashlib
        from selex_runtime.reference import COMMIT
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'upstream/SelEx';source.mkdir(parents=True)
            file=source/'source.py';file.write_text('value=1\n')
            manifest=root/'upstream/SelEx.SNAPSHOT.json'
            manifest.write_text(json.dumps(dict(commit=COMMIT,files={'source.py':hashlib.sha256(file.read_bytes()).hexdigest()})))
            with patch('selex_runtime.reference.ROOT',root),patch('selex_runtime.reference.SOURCE_ROOT',source):
                self.assertEqual(verify_reference()['sha'], COMMIT)
                file.write_text('value=2\n')
                with self.assertRaisesRegex(ValueError,'snapshot mismatch'):verify_reference()
                manifest.write_text(json.dumps(dict(commit='0'*40,files={})))
                with self.assertRaisesRegex(ValueError,'commit mismatch'):verify_reference()
