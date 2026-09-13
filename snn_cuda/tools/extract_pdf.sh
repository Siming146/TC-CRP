#!/bin/bash
# 把参考论文（PDF）提取成纯文本，便于检索它的神经元模型（LIF）定义与参数。
# 用法：bash snn_cuda/tools/extract_pdf.sh <pdf 路径> <输出 txt 路径>
set -e
SRC="$1"
OUT="$2"
mkdir -p "$(dirname "$OUT")"

if command -v pdftotext >/dev/null 2>&1; then
  pdftotext -layout "$SRC" "$OUT"
  echo "pdftotext 完成：$OUT"
else
  python - "$SRC" "$OUT" <<'PY'
import sys
src, out = sys.argv[1], sys.argv[2]
reader = None
try:
    from pypdf import PdfReader as R
    reader = R
except Exception:
    try:
        from PyPDF2 import PdfReader as R
        reader = R
    except Exception as exc:
        raise SystemExit(f"没有可用的 PDF 解析库（pdftotext / pypdf / PyPDF2 都不可用）：{exc}")
doc = reader(src)
text = "\n".join((page.extract_text() or "") for page in doc.pages)
with open(out, "w", encoding="utf-8") as fh:
    fh.write(text)
print(f"python-pdf 完成，共 {len(doc.pages)} 页：{out}")
PY
fi
wc -l "$OUT"
