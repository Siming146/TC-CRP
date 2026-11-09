"""Generate Figure 2 (the TC-CRP execution pipeline) as an editable .drawio file.

Native draw.io shapes only: no crops and no bitmaps, so the export is pure vector and
every label stays editable. Colours use a colour-blind-safe pair (dark blue main line,
orange failure branches, grey optional extension); the failure branches also carry a
dashed stroke and explicit labels, so colour is never the only encoding.

Run: python make_fig_pipeline.py
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / 'fig_pipeline.drawio'

BLUE = '#1f4e79'
BLUE_FILL = '#dae8fc'
ORANGE = '#b45309'
ORANGE_FILL = '#fdebd3'
GREY = '#6b6b6b'
GREY_FILL = '#f2f2f2'

cells = []


def esc(value):
    """Escape the markup HTML labels use, leaving numeric entities intact."""
    return value.replace('<', '&lt;').replace('>', '&gt;')


def box(cid, value, x, y, w, h, fill, stroke, size=24, bold=False, dashed=False,
        rounded=False, border=True):
    style = (f'rounded={"1" if rounded else "0"};whiteSpace=wrap;html=1;'
             f'fillColor={fill if border else "none"};strokeColor={stroke if border else "none"};'
             f'fontSize={size};fontStyle={"1" if bold else "0"};align=center;verticalAlign=middle;'
             f'strokeWidth=2;')
    if dashed:
        style += 'dashed=1;'
    cells.append(
        f'        <mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" parent="1">\n'
        f'          <mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry" />\n'
        f'        </mxCell>'
    )


def edge(cid, value, source=None, target=None, extra='', points=None, source_point=None,
         target_point=None, color=BLUE, width=3, dashed=False, size=22):
    style = (f'edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor={color};strokeWidth={width};'
             f'endArrow=block;endFill=1;fontSize={size};fontColor={color};')
    if dashed:
        style += 'dashed=1;'
    style += extra
    src = f' source="{source}"' if source else ''
    tgt = f' target="{target}"' if target else ''
    geom = '          <mxGeometry relative="1" as="geometry">\n'
    if source_point:
        geom += f'            <mxPoint x="{source_point[0]}" y="{source_point[1]}" as="sourcePoint" />\n'
    if target_point:
        geom += f'            <mxPoint x="{target_point[0]}" y="{target_point[1]}" as="targetPoint" />\n'
    if points:
        geom += '            <Array as="points">\n'
        for px, py in points:
            geom += f'              <mxPoint x="{px}" y="{py}" />\n'
        geom += '            </Array>\n'
    geom += '          </mxGeometry>\n'
    cells.append(
        f'        <mxCell id="{cid}" value="{esc(value)}" style="{style}" edge="1" parent="1"{src}{tgt}>\n'
        f'{geom}        </mxCell>'
    )


# ---- stage 1: a batch of samples ----------------------------------------------
box('s1_bg', '', 30, 210, 150, 180, BLUE_FILL, BLUE)
box('s1_t', 'Batch of <i>b</i> samples', 36, 216, 138, 56, 'none', BLUE, 26, bold=True, border=False)
box('s1_b', 'integer first-spike<br>features <i>x</i><sub>i</sub><br>labels <i>y</i><sub>i</sub>',
    36, 278, 138, 100, 'none', BLUE, 22, border=False)

# ---- stage 2: discriminative signal and centred demand -------------------------
box('s2_bg', '', 200, 140, 300, 290, BLUE_FILL, BLUE)
box('s2_t', 'Discriminative<br>signal', 206, 146, 288, 60, 'none', BLUE, 26, bold=True, border=False)
box('s2_l1', 'active when <i>s</i><sub>iy</sub> &#8804; <i>s</i><sub>ir</sub>',
    206, 210, 288, 28, 'none', BLUE, 22, border=False)
box('s2_l2', '<i>V</i><sub>t</sub> = &#931;<sub>i</sub> <i>a</i><sub>i</sub>'
             '(1[<i>y</i><sub>i</sub>=c] &#8722; 1[<i>r</i><sub>i</sub>=c]) <i>x</i><sub>i</sub>',
    206, 240, 288, 52, 'none', BLUE, 22, border=False)
box('s2_l3', 'Centred demand', 206, 300, 288, 30, 'none', BLUE, 24, bold=True, border=False)
box('s2_l4', '<i>U</i><sub>t</sub> = <i>d</i> <i>V</i><sub>t</sub> &#8722; '
             '(1<sup>&#8868;</sup><i>V</i><sub>t</sub>) 1',
    206, 334, 288, 44, 'none', BLUE, 22, border=False)
box('s2_l5', 'A ranks <i>V</i> and <i>U</i> identically', 206, 384, 288, 40, 'none', BLUE, 21,
    border=False)

# ---- stage 3: ranked selection over legal unit actions -------------------------
box('s3_bg', '', 520, 140, 330, 290, BLUE_FILL, BLUE)
box('s3_t', 'Ranked selection over<br>legal unit actions', 526, 146, 318, 56, 'none', BLUE, 24,
    bold=True, border=False)
for i, val in enumerate([10, 9, 8, 3, 2, 1]):
    box(f'cell{i+1}', str(val), 536 + i * 50, 208, 46, 44, '#ffffff', BLUE, 26)
box('sign_p1', '+1', 536, 256, 46, 28, 'none', BLUE, 24, bold=True, border=False)
box('sign_p2', '+1', 586, 256, 46, 28, 'none', BLUE, 24, bold=True, border=False)
box('sign_n1', '&#8722;1', 736, 256, 46, 28, 'none', BLUE, 24, bold=True, border=False)
box('sign_n2', '&#8722;1', 786, 256, 46, 28, 'none', BLUE, 24, bold=True, border=False)
box('s3_c', 'pairs (&#960;<sub>1</sub>,&#960;<sub>5</sub>) and (&#960;<sub>2</sub>,&#960;<sub>6</sub>)',
    526, 292, 318, 32, 'none', BLUE, 22, border=False)
box('s3_d', 'only rows with <i>V</i> &#8800; 0 act;<br><i>k</i> pairs per row',
    526, 330, 318, 56, 'none', BLUE, 22, border=False)

# ---- stage 4: execution contract and commit -----------------------------------
box('s4_bg', '', 880, 130, 260, 310, BLUE_FILL, BLUE)
box('s4_t', 'Execution contract', 886, 136, 248, 40, 'none', BLUE, 24, bold=True, border=False)
box('s4_a', '1) Bound check:<br>drop the whole pair', 890, 182, 240, 58, '#ffffff', BLUE, 22)
box('s4_b', '2) Budget prefix:<br>commit only if <i>J</i>+2 &#8804; <i>B</i>', 890, 246, 240, 58,
    '#ffffff', BLUE, 22)
box('s4_c', 'Pair commit:<br><i>W</i> &#8592; <i>W</i> + &#916;<i>W</i><br>'
            '<i>J</i> &#8592; <i>J</i> + 2<i>n</i>', 890, 310, 240, 70, '#ffffff', BLUE, 22)
box('s4_d', 'complete pairs only', 890, 386, 240, 26, 'none', BLUE, 21, border=False)

# ---- stage 5: prediction ------------------------------------------------------
box('s5_bg', '', 1180, 200, 140, 170, BLUE_FILL, BLUE)
box('s5_t', 'Prediction', 1186, 206, 128, 40, 'none', BLUE, 24, bold=True, border=False)
box('s5_b', 'arg max<sub>c</sub><br><i>W</i><sub>c</sub><sup>&#8868;</sup><i>x</i>',
    1186, 252, 128, 100, 'none', BLUE, 22, border=False)

# ---- optional memory extension (grey, dashed) ---------------------------------
box('mem_bg', '', 200, 460, 520, 74, GREY_FILL, GREY, 22, dashed=True, rounded=True)
box('mem_t', 'optional memory variants (extension)', 210, 466, 500, 28, 'none', GREY, 22,
    bold=True, border=False)
box('mem_b', 'CUM accumulates <i>U</i><sub>t</sub>; H2 subtracts &#916;<i>W</i><sub>t</sub>',
    210, 494, 500, 30, 'none', GREY, 21, border=False)

# ---- the two failure branches (orange, dashed) --------------------------------
box('fail1', '1) bound dropping', 830, 470, 180, 42, ORANGE_FILL, ORANGE, 22, dashed=True)
box('fail2', '2) budget-prefix truncation', 1030, 470, 200, 42, ORANGE_FILL, ORANGE, 22, dashed=True)
box('fail_note', 'the two execution conditions under which the ranked choice is no longer optimal',
    830, 526, 400, 70, 'none', ORANGE, 21, border=False)

# ---- main flow -----------------------------------------------------------------
edge('e1', '', 's1_bg', 's2_bg', 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
edge('e2', '', 's2_bg', 's3_bg', 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
edge('e3', '', 's3_bg', 's4_bg', 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')
edge('e4', '', 's4_bg', 's5_bg', 'exitX=1;exitY=0.5;entryX=0;entryY=0.5;')

# ---- failure branches, routed to the left so the two arrows never overlap -----
edge('e5', '', None, None, '', source_point=(920, 440), target_point=(920, 470),
     color=ORANGE, width=2, dashed=True)
edge('e6', '', None, None, '', source_point=(1130, 440), target_point=(1130, 470),
     color=ORANGE, width=2, dashed=True)

# ---- optional memory feed -----------------------------------------------------
edge('e7', '', None, None, 'exitX=0.5;exitY=1;entryX=0.5;entryY=0;',
     source_point=(350, 430), target_point=(350, 460), color=GREY, width=2, dashed=True)

# ---- closed-loop feedback above the pipeline ----------------------------------
edge('e8', 'committed updates change the next batch&#8217;s votes (closed loop)',
     None, None, '', source_point=(1010, 130), target_point=(350, 140),
     points=[(1010, 62), (350, 62)], color=BLUE, width=3, dashed=True, size=22)

xml = (
    '<mxfile host="app.diagrams.net" type="device">\n'
    '  <diagram id="fig-pipeline" name="Figure 2">\n'
    '    <mxGraphModel dx="1600" dy="900" grid="0" gridSize="10" guides="1" tooltips="1" '
    'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1360" pageHeight="720" '
    'math="0" shadow="0">\n'
    '      <root>\n'
    '        <mxCell id="0" />\n'
    '        <mxCell id="1" parent="0" />\n'
    + '\n'.join(cells) + '\n'
    '      </root>\n'
    '    </mxGraphModel>\n'
    '  </diagram>\n'
    '</mxfile>\n'
)

OUT.write_text(xml, encoding='utf8')
print('wrote', OUT, len(xml), 'bytes,', len(cells), 'cells')
