"""Bounded LaTeX compilation and PDF/source validation for the CO3133 report."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', default='tectonic')
    args = parser.parse_args()
    compiler = shutil.which(args.compiler)
    if not compiler:
        raise SystemExit('Provide an existing tectonic or pdflatex via --compiler.')
    compiler = str(Path(compiler).resolve())
    kind = Path(compiler).name
    if kind not in ('tectonic', 'pdflatex', 'xelatex'):
        raise SystemExit('Supported compiler names: tectonic, pdflatex, xelatex.')
    provenance = json.loads((HERE/'template_provenance.json').read_text())
    assert sha(HERE/'llncs.cls') == provenance['class_sha256'], 'Official class changed'
    source = (HERE/'report.tex').read_text()
    assert r'\documentclass[runningheads]{llncs}' in source
    assert not re.search(r'\\(?:geometry|fontsize)\b', source)
    assert not re.search(r'\\(?:setlength|addtolength)\s*\{\\(?:textwidth|textheight|oddsidemargin|evensidemargin)\}', source)
    bibliography = (HERE/'references.bib').read_text()
    bibkeys = re.findall(r'@\w+\s*\{\s*([^,\s]+)\s*,', bibliography)
    assert r'\bibliographystyle{splncs04}' in source
    cited = {key.strip() for group in re.findall(r'\\cite\{([^}]+)\}', source)
             for key in group.split(',')}
    assert len(bibkeys) == len(set(bibkeys)), 'Duplicate bibliography key'
    assert cited == set(bibkeys), f'Unresolved or unused references: {cited ^ set(bibkeys)}'
    source_hashes = {str(p.relative_to(HERE)):sha(p)
        for pattern in ('*.tex','*.cls','*.bib','*.bst','generated/*.tex','figures/*.pdf','figures/*.png','figures/*.tex','figures/*.txt',
                        'evidence/**/*.json','evidence/**/*.csv','evidence/**/*.txt','*.py','requirements.txt')
        for p in HERE.glob(pattern) if p.name != 'official_samplepaper.tex'}
    version = subprocess.run([compiler,'--version'],capture_output=True,text=True,
                             check=True,timeout=10).stdout.splitlines()[0]
    (HERE/'build').mkdir(exist_ok=True)
    env = dict(os.environ)
    env.setdefault('XDG_CACHE_HOME', '/private/tmp/co3133-tex/cache')
    with tempfile.TemporaryDirectory(prefix='co3133-build-') as tmp:
        target = Path(tmp)
        if kind == 'tectonic':
            command = [compiler,'--untrusted','--keep-logs','--outdir',str(target),'report.tex']
            commands = [command]
        else:
            command = [compiler,'-interaction=nonstopmode','-halt-on-error',
                       '-no-shell-escape','-output-directory='+str(target),'report.tex']
            bibtex = shutil.which('bibtex')
            if not bibtex:
                raise SystemExit('BibTeX is required with pdflatex/xelatex; alternatively use tectonic.')
            env['BIBINPUTS'] = str(HERE) + os.pathsep + env.get('BIBINPUTS', '')
            env['BSTINPUTS'] = str(HERE) + os.pathsep + env.get('BSTINPUTS', '')
            commands = [command, [bibtex, str(target/'report')], command, command]
        with (HERE/'build/compile.log').open('w') as log:
            for command in commands:
                proc = subprocess.run(command,cwd=HERE,env=env,stdout=log,
                                      stderr=subprocess.STDOUT,timeout=240)
                proc.check_returncode()
        pdf = target/'report.pdf'
        assert pdf.read_bytes().startswith(b'%PDF-')
        texlog = target/'report.log'
        if texlog.exists():
            shutil.copyfile(texlog,HERE/'build/report.log')
            text = texlog.read_text(errors='replace')
            assert not re.search(r'(?:LaTeX Warning: (?:Citation|Reference).*undefined|There were undefined)',text)
            bad_boxes = re.findall(r'Overfull \\[hv]box[^\n]*',text)
        else:
            bad_boxes = []
        from pypdf import PdfReader
        reader=PdfReader(pdf)
        pages=[p.extract_text() for p in reader.pages]
        body='\n'.join(pages)
        for phrase in ('84.0','82.8','79.3',
                       'Limitations','References','Use of AI assistance','Meta-Weight-Net',
                       'Tran Huynh Ha Lam','Nguyen Huy Luong','Nguyen Tuan Khoi',
                       'This Paper'):
            assert phrase in body, f'Missing expected text: {phrase}'
        assert all(p.strip() for p in pages), 'Blank PDF page'
        for relative,value in source_hashes.items():
            assert sha(HERE/relative)==value, f'Source changed during build: {relative}'
        shutil.copyfile(pdf,HERE/'report.pdf')
        (HERE/'build/pdf_text.txt').write_text(body)
        record=dict(status='passed',built_utc=datetime.now(timezone.utc).isoformat(),
            compiler=version,source_sha256=source_hashes,pdf_sha256=sha(HERE/'report.pdf'),
            page_count=len(pages),overfull_boxes=bad_boxes,
            reference_count=len(bibkeys),
            checks=['official class hash','no margin/body-size overrides',
                    'all bibliography entries cited','no undefined references','expected results in PDF',
                    'no blank pages','source unchanged during build'])
        (HERE/'build/build_receipt.json').write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps({k:record[k] for k in ('status','compiler','page_count','overfull_boxes','pdf_sha256')}))


if __name__=='__main__':
    main()
