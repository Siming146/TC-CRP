"""Synchronize Chinese prose to a hash-identified English source, without model calls."""
from pathlib import Path
from collections import Counter
import hashlib,json,re,shutil
HERE=Path(__file__).resolve().parent
ZH=HERE.parent
ROOT=HERE.parents[3]
EN=ROOT/'docs/budget_tracking_v1/english_draft_v1'
BUILD=ZH/'pdf_build'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    source=EN/'main_en.tex'
    assert sha(source)=='4d4b5e27e5690d3e38185bba27900f566f7f2ca2bcc3a3a68f5b0ba58ca02c1d'
    archive=ZH/'pre_english_sync_20260923'
    names=['draft_zh.md','sources.md','self_check.md','verification.json','pdf_build/main_zh.tex','pdf_build/main_zh.pdf','pdf_build/references.bib','pdf_build/abstract_zh.txt','pdf_build/README.md','pdf_build/build_pdf.py','pdf_build/pdf_verification.json','pdf_build/output/pdf/tc_crp_iclr2027_zh.pdf','pdf_build/output/pdf/tc_crp_iclr2027_zh_fixed.pdf','pdf_build/output/pdf/tc_crp_iclr2027_zh_view.pdf']
    if not archive.exists():
        manifest={}
        for name in names:
            p=ZH/name
            if p.exists():
                q=archive/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);manifest[name]=sha(p)
        (archive/'manifest.json').write_text(json.dumps(manifest,indent=2))
    rows={}
    for line in (HERE/'paragraphs.tsv').read_text(encoding='utf8').splitlines():
        n,text=line.split('\t',1);assert int(n) not in rows;rows[int(n)]=text
    struct=json.loads((HERE/'structure.json').read_text(encoding='utf8'))
    original=source.read_text().splitlines();out=[];coverage=[]
    cell_words={
      'Bonferroni simultaneous interval (pp)':'Bonferroni 同时区间（pp）',
      'Descriptive 95\\% interval (pp)':'描述性 95\\% 区间（pp）',
      'Descriptive 95\\% interval':'描述性 95\\% 区间',
      'Terminal $L_1$ difference':'终态 $L_1$ 差', 'Differing steps':'不同步数','First step':'首步','Batches':'批数',
      'Mean diff. (pp)':'均值差（pp）','Simultaneous (pp)':'同时区间（pp）','Mean (pp)':'均值（pp）','SD (pp)':'SD（pp）',
      'Sample traversals':'样本遍历数','Vote batches':'投票批数','Recorded time (s)':'记录时间（s）',
      'Correct/total':'正确/总数','Accuracy (\\%)':'准确率（\\%）','Samples':'样本数',
      'Zero-sum float linear':'零和浮点线性','Zero-sum floating-point linear':'零和浮点线性','Multiclass perceptron':'多类感知机','Perceptron':'感知机',
      'Max batches':'最大批数','At bound':'触界','States':'状态数','Difference (pp)':'差值（pp）',
      'Test accuracy (\\%)':'测试准确率（\\%）','Test (\\%)':'测试（\\%）','Sample SD':'样本 SD',
      'H1 (relaxed)':'H1（放宽）','A (fixed budget)':'A（固定预算）',
      'Real-valued row-zero-sum ridge':'实值零行和岭回归','three order seeds; equal $J$':'三个次序种子；等 $J$',
      'single $\\lambda=1$ fit; not equal $J$':'单次 $\\lambda=1$ 拟合；非等 $J$',
      'Fit or run identity':'拟合/运行身份','S-CUM error':'S-CUM 误差','S-H2 error':'S-H2 误差',
      'Method':'方法','Contrast':'对比','Task':'任务','Seeds':'种子数','Seed':'种子','Mean':'均值','Drop':'删对率','Arm':'方法','Ratio':'比值','identical':'相同'
    }
    preamble=r'''\documentclass[10pt]{article}
\usepackage{iclr2027_conference}
\usepackage{fontspec}
\setmainfont{TeX Gyre Termes}
\setsansfont{TeX Gyre Heros}
\setmonofont{TeX Gyre Cursor}
\usepackage{xeCJK}
\setCJKmainfont{simsun.ttc}[Path=/mnt/c/Windows/Fonts/,FontIndex=0,AutoFakeBold=2,SmallCapsFont=simsun.ttc]
\setCJKsansfont{simhei.ttf}[Path=/mnt/c/Windows/Fonts/,AutoFakeBold=2]
\setCJKmonofont{simsun.ttc}[Path=/mnt/c/Windows/Fonts/,FontIndex=0]
\usepackage{amsmath,amssymb,graphicx,booktabs,tabularx,array,etoolbox}
\AtBeginEnvironment{tabular}{\small}
\usepackage[unicode,hidelinks]{hyperref}
\usepackage{xurl}
\renewcommand{\refname}{参考文献}
\renewcommand{\abstractname}{摘要}
\renewcommand{\tablename}{表}
\renewcommand{\figurename}{图}
\hypersetup{pdftitle={TC-CRP：通过零和权重转移进行预算受限的整数学习},pdfauthor={},pdfsubject={与英文修订版同步的中文阅读稿}}
\title{TC-CRP：通过零和权重转移进行预算受限的整数学习}
\author{Anonymous authors}'''
    out.append(preamble)
    for n,line in enumerate(original,1):
        if n<16:continue
        zh=line;kind='unchanged'
        if n in rows:zh=rows[n];kind='paragraph'
        elif str(n) in struct['headings']:
            zh=re.sub(r'^(\\(?:sub)?section\*?)\{[^}]*\}',lambda m:m.group(1)+'{'+struct['headings'][str(n)]+'}',line);kind='heading'
        elif str(n) in struct['captions']:
            # Labels following captions are retained; nested braces in captions stay intact.
            suffix=line[line.rfind('\\label'):] if '\\label' in line else ''
            zh='\\caption{'+struct['captions'][str(n)]+'}'+suffix;kind='caption'
        elif '&' in line and line.endswith('\\\\'):
            for a,b in sorted(cell_words.items(),key=lambda z:-len(z[0])):zh=zh.replace(a,b)
            kind='table'
        # Do not leave an untranslated prose paragraph hidden in the appendix.
        if kind=='unchanged' and re.match(r'(?:[A-Z][a-z]{2,}\s|\\textbf\{)',line):
            raise AssertionError(('Untranslated',n,line))
        out.append(zh)
        coverage.append({'english_line':n,'kind':kind,'english_sha256':hashlib.sha256(line.encode()).hexdigest(),'chinese_sha256':hashlib.sha256(zh.encode()).hexdigest()})
    tex='\n'.join(out)+'\n'
    # Structural scientific checks, without claiming semantic equivalence by regex.
    en='\n'.join(original)
    assert re.findall(r'\\label\{([^}]+)\}',en)==re.findall(r'\\label\{([^}]+)\}',tex)
    assert Counter(re.findall(r'\\ref\{([^}]+)\}',en))==Counter(re.findall(r'\\ref\{([^}]+)\}',tex))
    assert re.findall(r'\\citep\{([^}]+)\}',en)==re.findall(r'\\citep\{([^}]+)\}',tex)
    for env in ['equation','tabular']:
        a=re.findall(r'\\begin\{'+env+r'\}(.*?)\\end\{'+env+r'\}',en,re.S)
        b=re.findall(r'\\begin\{'+env+r'\}(.*?)\\end\{'+env+r'\}',tex,re.S)
        assert len(a)==len(b)
        for x,y in zip(a,b):
            if env=='equation':assert x==y
            else:assert re.findall(r'[-+]?\d+(?:\.\d+)?',x)==re.findall(r'[-+]?\d+(?:\.\d+)?',y)
    (BUILD/'main_zh.tex').write_text(tex,encoding='utf8')
    (BUILD/'abstract_zh.txt').write_text(rows[19]+'\n',encoding='utf8')
    for name in ['references.bib','fig_primary.pdf','fig_event.pdf','fig_pipeline.pdf']:shutil.copy2(EN/name,BUILD/name)
    (HERE/'source_alignment.json').write_text(json.dumps({'english_source_sha256':sha(source),'english_pdf_sha256':sha(EN/'main_en.pdf'),'english_bib_sha256':sha(EN/'references.bib'),'chinese_source_sha256':sha(BUILD/'main_zh.tex'),'coverage':coverage,'checks':{'same_labels':True,'same_citations':True,'same_reference_targets':True,'display_equations_identical':True,'all_21_tables_numeric_tokens_identical':True},'new_training':0,'new_evaluation':0},ensure_ascii=False,indent=2),encoding='utf8')
    print('Synchronized',len(rows),'prose lines;',len(struct['headings']),'headings;',len(struct['captions']),'captions.')

if __name__=='__main__':main()
