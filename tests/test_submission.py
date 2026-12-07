"""Reject hand-in packages whose report artifacts describe different revisions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import package_submission


class SubmissionReportTests(unittest.TestCase):
    def check_rejected(self, source_changed):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'coursework/report'
            (report / 'build').mkdir(parents=True)
            pdf = b'%PDF-test'
            original = b'original report'
            (report / 'report.pdf').write_bytes(pdf)
            (report / 'report.tex').write_bytes(b'edited report' if source_changed else original)
            receipt = dict(status='passed', pdf_sha256=hashlib.sha256(pdf).hexdigest(),
                           source_sha256={'report.tex': hashlib.sha256(original).hexdigest()})
            (report / 'build/build_receipt.json').write_text(json.dumps(receipt))
            with zipfile.ZipFile(report / 'report-source.zip', 'w') as bundle:
                bundle.writestr('report.tex', original if source_changed else b'outdated bundle')
                bundle.writestr('report.pdf', pdf)
            output = root / 'submission'
            message = 'Report source changed' if source_changed else 'Overleaf bundle is stale'
            with patch.object(package_submission, 'ROOT', root), patch(
                    'sys.argv', ['package_submission.py', '--output', str(output)]):
                with self.assertRaisesRegex(ValueError, message):
                    package_submission.main()
            self.assertFalse(output.exists())

    def test_edited_source_requires_pdf_rebuild(self):
        self.check_rejected(source_changed=True)

    def test_old_overleaf_bundle_requires_repackaging(self):
        self.check_rejected(source_changed=False)
