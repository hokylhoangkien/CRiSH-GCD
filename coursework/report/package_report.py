"""Create the self-contained Overleaf bundle after a verified PDF build."""
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent


def main():
    receipt=json.loads((HERE/'build/build_receipt.json').read_text())
    assert receipt['status']=='passed'
    assert hashlib.sha256((HERE/'report.pdf').read_bytes()).hexdigest()==receipt['pdf_sha256']
    for name,expected in receipt['source_sha256'].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected, name
    target=HERE/'report-source.zip'
    files=[]
    for p in HERE.rglob('*'):
        if not p.is_file() or p==target or any(part.startswith('.') for part in p.relative_to(HERE).parts):
            continue
        relative=p.relative_to(HERE)
        if '__pycache__' in relative.parts or p.name=='official_samplepaper.tex':
            continue
        if relative.parts[0]=='build' and p.name not in ('build_receipt.json',):
            continue
        files.append(p)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p,p.relative_to(HERE))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for required in ('report.tex','report.pdf','llncs.cls','references.bib','splncs04.bst','figures/pipeline.tex',
                         'generated/comparison.tex','evidence/supplement/endpoints.csv',
                         'figures/selex_overview.png','figures/SelEx-MIT.txt'):
            assert required in z.namelist(),required
    print(json.dumps(dict(status='passed',bundle=str(target),files=len(files),bytes=target.stat().st_size,
        sha256=hashlib.sha256(target.read_bytes()).hexdigest())))


if __name__=='__main__':
    main()
