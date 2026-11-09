"""Package existing evidence and render the revised manuscript; never run models."""
from pathlib import Path
import hashlib, json, re, shutil, zipfile
import pymupdf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PAPER = ROOT/'docs/budget_tracking_v1/english_draft_v1'
BASE = ROOT/'snn_cuda/runs/budget_tracking_v1'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    qa = PAPER/'qa_claim_revision'
    qa.mkdir(exist_ok=True)
    doc = pymupdf.open(PAPER/'main_en.pdf')
    texts = [p.get_text() for p in doc]
    (qa/'extracted.txt').write_text('\n\n'.join(texts), encoding='utf8')
    for i,p in enumerate(doc):
        p.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5), alpha=False).save(qa/f'page-{i+1:02}.png')
    for start in range(0,len(doc),6):
        sheet = Image.new('RGB',(1350,1320),'#dddddd')
        draw = ImageDraw.Draw(sheet)
        for k in range(start,min(start+6,len(doc))):
            im = Image.open(qa/f'page-{k+1:02}.png'); im.thumbnail((430,620))
            x=(k-start)%3*450+10; y=(k-start)//3*660+25
            sheet.paste(im,(x,y)); draw.text((x,y-18),f'Page {k+1}',fill='black')
        sheet.save(qa/f'contact-{start//6+1}.png')
    log=(PAPER/'main_en.log').read_text(errors='replace')
    template=json.loads((PAPER/'template_provenance.json').read_text())['files']
    checks=json.loads((OUT/'evidence_checks.json').read_text())['input_sha256']
    facts={'pages':len(doc),'body_last_page':next(i+1 for i,t in enumerate(texts) if '\nReferences\n' in t),
      'overfull':log.count('Overfull'), 'undefined':len(re.findall(r'(?:undefined references|Citation .* undefined|Reference .* undefined)',log)),
      'missing_characters':log.count('Missing character'), 'unresolved_pdf_markers':sum(t.count('??') for t in texts),
      'template_hashes_match':all(sha(PAPER/p)==h for p,h in template.items()),
      'ten_evidence_hashes_match':all(sha(BASE/p)==h for p,h in checks.items()),
      'bibitems':(PAPER/'main_en.bbl').read_text().count('\\bibitem'),
      'pdf_sha256':sha(PAPER/'main_en.pdf'), 'source_sha256':sha(PAPER/'main_en.tex'),
      'new_training':0,'new_model_evaluation':0,'gpu_seconds':0}
    assert facts['body_last_page']<=9 and facts['overfull']==facts['undefined']==facts['missing_characters']==facts['unresolved_pdf_markers']==0
    assert facts['template_hashes_match'] and facts['ten_evidence_hashes_match']
    shutil.copy2(PAPER/'main_en.pdf', PAPER/'output/pdf/tc_crp_iclr2027_en.pdf')
    release=PAPER/'anonymous_code_claim_revision'
    pkg=release/'tc_crp_evidence'
    if not pkg.exists():
        shutil.copytree(PAPER/'anonymous_code/tc_crp_route_b_code',pkg)
    corrections='''# Scientific corrections for the claim revision

The archived protocols and results are historical records. Where their prose conflicts
with this notice and the revised manuscript, do not use it as the current claim.

- E1 TAU uses accumulated memory. Its small-temperature endpoint is CUM-like, not A.
- RAND is one specified random policy. A beating it does not prove that ranking is universally necessary.
- E3 all 18 endpoint rows are retained in the revised paper. MNIST H2 minus CUM at bounds 16/64/256 is -0.047/-0.963/+0.760 percentage points; Fashion-MNIST is -1.133/+0.467/+0.043. Bound 256 did not drop pairs.
- H1 retains integer weights and zero row sums. Its nonpaired comparison cannot estimate a causal price of the constraints.
- E5 budgets changed after reachability observations. The 144 final cells and 2882 seconds exclude at least eight early attempts; one earlier window is 31.179 seconds, another cannot be reconstructed. Historical protocol/ledger replacements prevent a blanket untouched-record claim.
- Calibrated S-CUM/S-H2 are separate extensions. Better tracking is not better classification; the negative fresh-seed confirmation is retained.

## Release scope

This is an evidence and synthetic-check supplement, not a turnkey training reproduction.
Run `python tools/run_route_b_synthetic_checks.py` from this package root with Python and PyTorch.
The expected result is 10/10 synthetic checks. The historical training driver retains
its source-identity and authorization gates. The portable data loader differs from its
historical hash, so the frozen training command intentionally refuses that copy.
Do not bypass that gate or restore author-specific paths. A portable, newly frozen
training protocol would be separate work. Datasets, checkpoints, predictions and caches
are not included: summary records can check reported arithmetic, but cannot independently
recompute accuracy or reproduce the saved-state analyses without those inputs.

The original package README is superseded by this file. Supplemental JSON paths are
anonymized where necessary; original and released hashes are in SUPPLEMENT_PROVENANCE.json.
No scientific numeric measurements are changed by packaging.
'''
    (pkg/'README.md').write_text(corrections,encoding='utf8')
    (pkg/'SCIENTIFIC_CORRECTIONS.md').write_text(corrections,encoding='utf8')
    provenance=[]
    for rel,h in checks.items():
        src=BASE/rel; dest=pkg/'calibration_records'/rel; dest.parent.mkdir(parents=True,exist_ok=True)
        raw=src.read_text(encoding='utf-8-sig')
        # Identifying path components only; numerical fields are unchanged.
        clean=raw.replace('D:\\\\works\\\\tc_crp','<PROJECT>').replace('D:/works/tc_crp','<PROJECT>').replace('/mnt/d/works/tc_crp','<PROJECT>').replace('/home/fail','<HOME>').replace('C:\\\\Users\\\\25390','<HOME>').replace('C:/Users/25390','<HOME>')
        dest.write_text(clean,encoding='utf8')
        provenance.append({'path':rel,'original_sha256':h,'released_sha256':sha(dest),'path_sanitized':raw!=clean})
    for name in ['math_checks.json','evidence_checks.json','calibration_appendix.tex']:
        shutil.copy2(OUT/name,pkg/name)
    shutil.copy2(BASE/'route_b_experiments_20260923/analysis/e3_tight_bound.csv',pkg/'e3_tight_bound.csv')
    (pkg/'SUPPLEMENT_PROVENANCE.json').write_text(json.dumps(provenance,indent=2),encoding='utf8')
    files=sorted(p for p in pkg.rglob('*') if p.is_file() and p.name!='MANIFEST.sha256' and '__pycache__' not in p.parts)
    (pkg/'MANIFEST.sha256').write_text(''.join(f'{sha(p)}  {p.relative_to(pkg).as_posix()}\n' for p in files),encoding='utf8')
    zip_path=release/'tc_crp_evidence.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[pkg/'MANIFEST.sha256']:
            info=zipfile.ZipInfo('tc_crp_evidence/'+p.relative_to(pkg).as_posix(),date_time=(2026,9,23,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,p.read_bytes())
    with zipfile.ZipFile(zip_path) as z:
        mismatches=[p.relative_to(pkg).as_posix() for p in files if hashlib.sha256(z.read('tc_crp_evidence/'+p.relative_to(pkg).as_posix())).hexdigest()!=sha(p)]
    identity=[]
    for p in files:
        if p.suffix in {'.py','.json','.md','.tex','.csv','.txt'}:
            s=p.read_text(encoding='utf8',errors='replace')
            for token in ['25390','/home/fail','D:\\works','D:/works','/mnt/d/works']:
                if (re.search(r'(?<![0-9.])25390(?![0-9])',s) if token=='25390' else token in s): identity.append({'file':p.relative_to(pkg).as_posix(),'token':token})
    facts.update(package_sha256=sha(zip_path),package_files=len(files)+1,package_manifest_mismatches=mismatches,package_identity_findings=identity)
    assert not mismatches and not identity, facts
    (OUT/'revision_validation.json').write_text(json.dumps(facts,indent=2),encoding='utf8')
    print(json.dumps(facts,indent=2))

if __name__=='__main__':main()
