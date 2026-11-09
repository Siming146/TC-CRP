"""Build the editable and vector versions of the TC-CRP overview figure.

Run from any directory: python make_fig_pipeline_v2.py
The PDF, PNG preview, and draw.io file share the geometry defined below.
"""

from pathlib import Path
import re
from xml.etree import ElementTree as ET

import pymupdf
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


OUT = Path(__file__).resolve().parents[1]
W, H = 1000, 390
NAVY = '#244A68'
PALE = '#EFF5F9'
TEAL = '#08786F'
TEAL_PALE = '#EAF6F2'
ORANGE = '#AC5A09'
ORANGE_PALE = '#FFF4E8'
GREY = '#4A5259'
GREY_PALE = '#F5F6F7'
WHITE = '#FFFFFF'
INK = '#172B3A'

# Every label is enlarged so that its printed size survives the ~0.40x scale
# applied by \includegraphics[width=\linewidth].  SUB_RATIO widens the subscript
# and superscript glyphs, which were the smallest text in the previous version.
TEXT_SCALE = 1.12
SUB_RATIO = 0.88
MIN_LABEL = 21.0
pdfmetrics.registerFont(TTFont('Paper', r'C:\Windows\Fonts\times.ttf'))
pdfmetrics.registerFont(TTFont('PaperBold', r'C:\Windows\Fonts\timesbd.ttf'))

pdf_path = OUT / 'fig_pipeline.pdf'
drawio_path = OUT / 'fig_pipeline.drawio'
png_path = OUT / 'fig_pipeline.png'
pdf = canvas.Canvas(str(pdf_path), pagesize=(W, H), pageCompression=1)
pdf.setTitle('TC-CRP execution pipeline')
pdf.setAuthor('Anonymous')

mxfile = ET.Element('mxfile', {'host': 'app.diagrams.net', 'type': 'device'})
diagram = ET.SubElement(mxfile, 'diagram', {'id': 'tc-crp-pipeline-v2', 'name': 'Figure 1'})
model = ET.SubElement(diagram, 'mxGraphModel', {
    'dx': '1200', 'dy': '650', 'grid': '0', 'guides': '1', 'page': '1',
    'pageScale': '1', 'pageWidth': str(W), 'pageHeight': str(H),
    'math': '0', 'shadow': '0'})
root = ET.SubElement(model, 'root')
ET.SubElement(root, 'mxCell', {'id': '0'})
ET.SubElement(root, 'mxCell', {'id': '1', 'parent': '0'})
count = 0


def ident(prefix):
    global count
    count += 1
    return f'{prefix}{count}'


def colour(hexcode):
    return tuple(int(hexcode[i:i + 2], 16) / 255 for i in (1, 3, 5))


def rect(x, y, width, height, fill, stroke, radius=0, dashed=False, stroke_width=1.8):
    pdf.setFillColorRGB(*colour(fill))
    pdf.setStrokeColorRGB(*colour(stroke))
    pdf.setLineWidth(stroke_width)
    pdf.setDash(5, 4 if dashed else 0)
    if radius:
        pdf.roundRect(x, H - y - height, width, height, radius, fill=1, stroke=1)
    else:
        pdf.rect(x, H - y - height, width, height, fill=1, stroke=1)
    pdf.setDash()
    cell = ET.SubElement(root, 'mxCell', {
        'id': ident('box'), 'value': '', 'vertex': '1', 'parent': '1',
        'style': f'rounded={1 if radius else 0};arcSize=9;whiteSpace=wrap;html=1;'
                 f'fillColor={fill};strokeColor={stroke};strokeWidth={stroke_width};'
                 f'dashed={1 if dashed else 0};'})
    ET.SubElement(cell, 'mxGeometry', {
        'x': str(x), 'y': str(y), 'width': str(width), 'height': str(height),
        'as': 'geometry'})


def label(value, x, y, width, height, size=20, bold=False, color=INK, align='center'):
    size = size * TEXT_SCALE
    font = 'PaperBold' if bold else 'Paper'
    tokens = []
    cursor = 0
    for match in re.finditer(r'([_^])([A-Za-z0-9])', value):
        if match.start() > cursor:
            tokens.append((value[cursor:match.start()], 'normal'))
        tokens.append((match.group(2), 'sub' if match.group(1) == '_' else 'sup'))
        cursor = match.end()
    if cursor < len(value):
        tokens.append((value[cursor:], 'normal'))
    def text_width(font_size):
        return sum(pdfmetrics.stringWidth(part, font,
                   font_size if kind == 'normal' else font_size * SUB_RATIO)
                   for part, kind in tokens)
    while text_width(size) > width - 5 and size > MIN_LABEL:
        size -= 0.5
    assert text_width(size) <= width - 5, (value, size, width)
    pdf.setFillColorRGB(*colour(color))
    baseline = H - y - height / 2 - size * 0.33
    current_x = x + (width - text_width(size)) / 2 if align == 'center' else x
    for part, kind in tokens:
        part_size = size if kind == 'normal' else size * SUB_RATIO
        offset = 0 if kind == 'normal' else (-0.39 * part_size if kind == 'sub' else 0.51 * part_size)
        pdf.setFont(font, part_size)
        pdf.drawString(current_x, baseline + offset, part)
        current_x += pdfmetrics.stringWidth(part, font, part_size)
    html_value = ''.join(part if kind == 'normal' else f'<{kind}>{part}</{kind}>'
                         for part, kind in tokens)
    cell = ET.SubElement(root, 'mxCell', {
        'id': ident('text'), 'value': html_value, 'vertex': '1', 'parent': '1',
        'style': f'rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor=none;'
                 f'fontFamily=Times New Roman;fontSize={size};fontStyle={1 if bold else 0};'
                 f'fontColor={color};align={align};verticalAlign=middle;'})
    ET.SubElement(cell, 'mxGeometry', {
        'x': str(x), 'y': str(y), 'width': str(width), 'height': str(height),
        'as': 'geometry'})


def line(points, color=NAVY, width=2.4, dashed=False, arrow=True):
    pdf.setStrokeColorRGB(*colour(color))
    pdf.setFillColorRGB(*colour(color))
    pdf.setLineWidth(width)
    pdf.setDash(6, 4 if dashed else 0)
    path = pdf.beginPath()
    path.moveTo(points[0][0], H - points[0][1])
    for x, y in points[1:]:
        path.lineTo(x, H - y)
    pdf.drawPath(path)
    pdf.setDash()
    if arrow:
        x, y = points[-1]
        px, py = points[-2]
        if abs(x - px) >= abs(y - py):
            sign = 1 if x > px else -1
            tip = [(x, y), (x - sign * 10, y - 5), (x - sign * 10, y + 5)]
        else:
            sign = 1 if y > py else -1
            tip = [(x, y), (x - 5, y - sign * 10), (x + 5, y - sign * 10)]
        triangle = pdf.beginPath()
        triangle.moveTo(tip[0][0], H - tip[0][1])
        for tx, ty in tip[1:]:
            triangle.lineTo(tx, H - ty)
        triangle.close()
        pdf.drawPath(triangle, fill=1, stroke=0)
    cell = ET.SubElement(root, 'mxCell', {
        'id': ident('edge'), 'value': '', 'edge': '1', 'parent': '1',
        'style': f'edgeStyle=none;rounded=0;html=1;strokeColor={color};strokeWidth={width};'
                 f'dashed={1 if dashed else 0};endArrow={"block" if arrow else "none"};endFill=1;'})
    geometry = ET.SubElement(cell, 'mxGeometry', {'relative': '1', 'as': 'geometry'})
    ET.SubElement(geometry, 'mxPoint', {
        'x': str(points[0][0]), 'y': str(points[0][1]), 'as': 'sourcePoint'})
    ET.SubElement(geometry, 'mxPoint', {
        'x': str(points[-1][0]), 'y': str(points[-1][1]), 'as': 'targetPoint'})
    if len(points) > 2:
        intermediate = ET.SubElement(geometry, 'Array', {'as': 'points'})
        for x, y in points[1:-1]:
            ET.SubElement(intermediate, 'mxPoint', {'x': str(x), 'y': str(y)})


# The upper feedback loop is intentionally separate from the main row.
line([(752, 72), (752, 34), (266, 34), (266, 72)], dashed=True)
label('Committed W changes next-batch votes', 276, 6, 470, 26,
      size=21, color=NAVY)

stages = [
    (20, 72, 125, 230, WHITE, NAVY),
    (165, 72, 200, 230, PALE, NAVY),
    (385, 72, 245, 230, PALE, NAVY),
    (650, 72, 205, 230, TEAL_PALE, TEAL),
    (875, 72, 105, 230, WHITE, NAVY),
]
for stage in stages:
    rect(*stage, radius=7)
for x1, x2 in [(145, 165), (365, 385), (630, 650), (855, 875)]:
    line([(x1 + 2, 187), (x2 - 2, 187)], arrow=True)

label('Batch t', 27, 91, 111, 34, 23, bold=True, color=NAVY)
label('b samples', 26, 151, 113, 27, 21)
label('TTFS x_i', 26, 181, 113, 27, 21)
label('labels y_i', 26, 211, 113, 27, 21)

label('1  Build demand', 176, 88, 178, 36, 23, bold=True, color=NAVY)
label('error votes V_t', 178, 145, 174, 27, 21)
label('centred demand U_t', 168, 181, 194, 27, 21)
label('A ranks by V_t', 178, 231, 174, 27, 21, color=NAVY)

label('2  Rank and pair', 396, 88, 223, 36, 23, bold=True, color=NAVY)
label('rank active row by g_t', 397, 130, 221, 27, 21)
values = [10, 9, 8, 3, 2, 1]
for i, value in enumerate(values):
    bx = 401 + i * 36
    selected = i in (0, 1, 4, 5)
    rect(bx, 171, 31, 37, WHITE, NAVY if selected else GREY, radius=2,
         stroke_width=1.6 if selected else 0.8)
    label(str(value), bx, 174, 31, 31, 21, color=INK)
for i, sign in [(0, '+1'), (1, '+1'), (4, '-1'), (5, '-1')]:
    label(sign, 401 + i * 36, 211, 31, 27, 21, bold=True, color=NAVY)
label('k = 2 shown', 396, 244, 223, 25, 21)
label('active if V_t ≠ 0', 396, 269, 223, 25, 21)

label('3  Execute', 661, 88, 183, 36, 23, bold=True, color=TEAL)
label('ends within B_w', 661, 139, 183, 27, 21)
label('J + 2 ≤ B', 661, 174, 183, 27, 21, bold=True)
label('commit whole pairs', 648, 213, 209, 27, 21)
label('update W and J', 661, 249, 183, 27, 21, bold=True, color=TEAL)

label('4  Predict', 881, 91, 93, 34, 21, bold=True, color=NAVY)
label('argmax_c', 882, 171, 91, 27, 21)
label('W_c^T x', 882, 202, 91, 27, 21)

# Memory changes the ranking priority; it does not change the execution rules.
rect(165, 326, 465, 50, GREY_PALE, GREY, radius=7, dashed=True, stroke_width=1.5)
label('Optional memory changes priority g_t', 177, 329, 442, 22, 21, color=GREY)
label('CUM: sum U_t; H2: sum U_t minus writes',
      177, 349, 442, 22, 21, color=GREY)
line([(504, 326), (504, 307)], color=GREY, dashed=True, width=1.8)

rect(650, 326, 96, 50, ORANGE_PALE, ORANGE, radius=6, dashed=True, stroke_width=1.5)
rect(759, 326, 96, 50, ORANGE_PALE, ORANGE, radius=6, dashed=True, stroke_width=1.5)
label('Bound', 656, 330, 84, 23, 21, bold=True, color=ORANGE)
label('drop pair', 651, 351, 94, 20, 21, color=ORANGE)
label('Budget', 765, 330, 84, 23, 21, bold=True, color=ORANGE)
label('truncate', 765, 351, 84, 20, 21, color=ORANGE)
line([(698, 302), (698, 326)], color=ORANGE, dashed=True, width=1.7)
line([(807, 302), (807, 326)], color=ORANGE, dashed=True, width=1.7)

pdf.showPage()
pdf.save()
ET.indent(mxfile, space='  ')
ET.ElementTree(mxfile).write(drawio_path, encoding='utf-8', xml_declaration=True)
page = pymupdf.open(pdf_path)[0]
page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(png_path)
print(f'Wrote {pdf_path.name}, {drawio_path.name}, {png_path.name}')
