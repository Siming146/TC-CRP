from pathlib import Path
import re,json,hashlib
root=Path(__file__).resolve().parents[3]
source=root/'draft.en2027/main_en.tex'
s=source.read_text(encoding='utf8')
a=s.index(r'\bibliographystyle');b=s.index(r'\appendix')
terms=['ledger','audit','commit','executor','supplement','gate','stopping','historical','existing','diagnostic']
result={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'scope':'Current delivery source: abstract, main text, statements and all appendices. Targeted narrative review, not a new novelty or submission audit.','counts':{}}
for t in terms:
    result['counts'][t]={'abstract_and_main':len(re.findall(r'\b'+t+r'\w*',s[:a],re.I)),'statements':len(re.findall(r'\b'+t+r'\w*',s[a:b],re.I)),'appendix':len(re.findall(r'\b'+t+r'\w*',s[b:],re.I)),'source_lines':[i for i,x in enumerate(s.splitlines(),1) if re.search(r'\b'+t+r'\w*',x,re.I)]}
terms2=['innovative','pioneering','revolutionary paradigm','transformative framework','superior','surpass','excel','remarkable','unprecedented','breakthrough performance','general-purpose','is capable of','notably','yet','yielding','at its essence','encompass','differentiate','reveal','underscore','pave the way for','highlight the potential of','profound challenges','stems from','rigid','impede','exceed']
result['style_scan']={t:[i for i,x in enumerate(s.splitlines(),1) if re.search(r'\b'+re.escape(t)+r'\w*',x,re.I)] for t in terms2}
result['em_dash_lines']=[i for i,x in enumerate(s.splitlines(),1) if '—' in x]
result['note']='Counts identify locations, not automatic writing defects: commit/gate are algorithm terms; exceed can state an exact numerical comparison.'
(Path(__file__).parent/'narrative_scan.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in result['style_scan'].items() if v},indent=2))
