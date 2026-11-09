"""Build the requested matrix and verbatim source-sentence index from audit data."""
from pathlib import Path
import csv, re, json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PAPER=ROOT/'docs/budget_tracking_v1/english_draft_v1/main_en.tex'
rows=list(csv.DictReader((HERE/'claim_matrix.tsv').open(encoding='utf-8'),delimiter='\t'))
allowed={'KEEP','REPHRASE','ADD PROOF','ADD ANALYSIS','MUST RUN EXPERIMENT BEFORE SUBMISSION','CAN DEFER TO REBUTTAL','NICE-TO-HAVE','REMOVE CLAIM'}
assert len(rows)==118 and len({r['ID'] for r in rows})==118
assert all(r['Action'] in allowed for r in rows)
def cell(x): return x.replace('|','\\|').replace('\n',' ')
table=['| Claim | Claim Type | Evidence | What Evidence Actually Shows | Risk | Action |','|---|---|---|---|---|---|']
for r in rows:
    loc=r['Location']
    nums=[s for s in loc.split(',') if s.isdigit()]
    location=f"[L{loc}]({PAPER.as_posix()}:{nums[0]})" if nums else loc
    claim=f"{r['ID']} · {location} · {r['Claim']}"
    table.append('| '+' | '.join(cell(s) for s in [claim,r['Claim Type'],r['Evidence'],r['What Evidence Actually Shows'],r['Risk'],r['Action']])+' |')
report=(HERE/'REPORT.md').read_text(encoding='utf-8')
matrix='\n'.join(table)+'\n\n可检索表：[claim_matrix.tsv](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/claim_matrix.tsv)。逐句原文索引：[sentence_inventory.md](D:/works/tc_crp/docs/budget_tracking_v1/independent_claim_audit_20260923/sentence_inventory.md)。C112–C118是用户特别要求审计的历史/潜在/未来主张，不冒充当前稿原文；C01–C111为当前稿已出现的去重主张。'
if '<!-- MATRIX -->' in report:
    report=report.replace('<!-- MATRIX -->',matrix)
else:
    start=report.index('| Claim | Claim Type |')
    end=report.index('\n## 9.',start)
    report=report[:start]+matrix+'\n'+report[end:]
(HERE/'REPORT.md').write_text(report,encoding='utf-8')
index=['# 稿件逐句原文索引','',f'对象：[{PAPER.name}]({PAPER.as_posix()})。保留英文原文（含LaTeX命令），按源码行及句号拆分；同一行包含多个claim时列出该行对应的矩阵条目。数值表格与独立公式按其命题/表格的claim行审计，不将每个LaTeX语法行伪作英文句子。正文全部叙述句纳入，不按高风险关键词抽样。','']
section='Front matter';entry_count=0
byline={}
for r in rows:
    for token in r['Location'].split(','):
        if token.strip().isdigit(): byline.setdefault(int(token),[]).append(r['ID'])
# Explicit block inheritance for equation/proof/table explanatory lines whose
# major assertion is anchored in a previous sentence or table caption.
spans=[(18,20,['C01','C02','C03','C04','C05','C06','C07','C08','C09','C10','C11','C12','C13','C14','C15','C16','C17','C18','C19']),
 (188,203,['C45','C47','C48','C49']),(220,246,['C51','C53','C54','C55','C88']),
 (247,265,['C22','C87']),(266,286,['C64','C110']),(287,307,['C65','C66']),
 (308,323,['C67','C68']),(324,341,['C69']),(342,365,['C60']),
 (386,396,['C97']),(400,420,['C71','C72','C73','C100']),
 (424,439,['C15','C102']),(443,456,['C19','C103']),(462,477,['C65','C27']),
 (482,516,['C64','C110'])]
abstract_map=[['C01','C02','C03','C04','C05'],['C06','C07'],['C08','C09'],['C10','C11','C12','C13','C14'],['C15','C16','C17'],['C18'],['C19']]
for number,line in enumerate(PAPER.read_text(encoding='utf-8').splitlines(),1):
    line=line.strip()
    if line.startswith('\\section') or line.startswith('\\subsection'):
        section=line
        index.extend(['',f'## {section}',''])
        continue
    if number<19 or not line or line.startswith(('%','\\begin','\\end','\\label','\\include','\\centering','\\toprule','\\bottomrule','\\midrule','\\setlength','\\bibliograph','\\[','\\]')): continue
    if '&' in line and line.endswith('\\\\'): continue
    if not re.search(r'[A-Za-z]{3}',line): continue
    # Narrative, theorem/proof paragraphs, captions. Exclude standalone math.
    if line.startswith(('s_{','r_i=','a_i=','V_{','U_{','(p_{','\\delta_','W_t=','M_t=','\\quad','P_k(','M_{','F(m)=','\\bar d')): continue
    parts=re.split(r'(?<=[.!?])\s+(?=[A-Z\\"“])',line)
    anchors=byline.get(number,[])
    if not anchors:
        anchors=[c for lo,hi,cs in spans if lo<=number<=hi for c in cs]
    if not anchors:
        # Context/definition continuation: attach nearest scientific-claim line
        # within the same paragraph neighbourhood, while keeping source exact.
        candidates=[i for i in byline if abs(i-number)<=4]
        anchors=byline[min(candidates,key=lambda i:abs(i-number))] if candidates else ['Context / reporting statement; see section-level audit']
    for j,sentence in enumerate(parts,1):
        entry_count+=1
        ids=abstract_map[j-1] if number==19 and j<=len(abstract_map) else list(dict.fromkeys(anchors))
        index.extend([f'### L{number}.S{j}',f'位置：[原文]({PAPER.as_posix()}:{number})；矩阵：{", ".join(ids)}','',f'> {sentence}',''])
(HERE/'sentence_inventory.md').write_text('\n'.join(index),encoding='utf-8')
print(json.dumps({'claims':len(rows),'current_manuscript_claims':111,'source_sentence_entries':entry_count,'report_chars':len(report),'sections':len(re.findall(r'^## \d+\.',report,re.M))},ensure_ascii=False))
