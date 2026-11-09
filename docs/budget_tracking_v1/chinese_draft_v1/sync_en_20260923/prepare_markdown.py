from pathlib import Path
import re
H=Path(__file__).resolve().parent;B=H.parent/'pdf_build'
s=(B/'main_zh.tex').read_text(encoding='utf8')
aux=(B/'main_zh.aux').read_text()
refs=dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([^}]+)\}',aux))
body=s.split('\\begin{document}',1)[1].split('\\end{document}',1)[0]
body=body.replace('\\maketitle','')
body=body.replace('\\begin{abstract}','\\section*{摘要}').replace('\\end{abstract}','')
body=re.sub(r'\\ref\{([^}]+)\}',lambda m:refs[m[1]],body)
body=body.replace('\\bibliographystyle{iclr2027_conference}','').replace('\\bibliography{references}','')
body=body.replace('{fig_primary.pdf}','{pdf_build/fig_primary.pdf}').replace('{fig_event.pdf}','{pdf_build/fig_event.pdf}').replace('{fig_pipeline.pdf}','{pdf_build/fig_pipeline.pdf}')
body=body.replace('\\setlength{\\tabcolsep}{4pt}','')
(H/'markdown_source.tex').write_text('\\section*{TC-CRP：通过零和权重转移进行预算受限的整数学习}\n'+body,encoding='utf8')
print('Prepared body-only source with resolved reference numbers.')
