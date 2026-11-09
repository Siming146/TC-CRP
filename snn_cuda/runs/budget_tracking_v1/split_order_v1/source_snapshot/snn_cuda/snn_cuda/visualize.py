"""把一次前向的脉冲磁带导出成一个自包含的 HTML 播放页面。

页面行为（与需求一致）：
    * 背景全黑；
    * 某个神经元在当前时间步**不发放**时画成灰色，**发放**时画成白色；
    * 可以播放 / 暂停 / 单步 / 拖动时间轴，并显示当前时间步与该步的发放总数。

实现方式：脉冲磁带以 ``uint8`` 展平后做 base64 编码直接内嵌到 HTML，页面里用
``requestAnimationFrame`` 逐帧重绘（canvas），因此不需要任何外部依赖或网络访问。
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

_TEMPLATE = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin: 0; padding: 18px 22px 40px; background: #000; color: #ddd;
         font-family: ui-sans-serif, system-ui, "Segoe UI", "Microsoft YaHei", sans-serif; }}
  h1 {{ font-size: 17px; font-weight: 600; margin: 0 0 6px; }}
  .sub {{ font-size: 12.5px; color: #8b8b8b; margin-bottom: 14px; line-height: 1.7; }}
  .bar {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
          margin-bottom: 16px; font-size: 13px; }}
  button {{ background: #1b1b1b; color: #e8e8e8; border: 1px solid #333; border-radius: 6px;
            padding: 5px 12px; cursor: pointer; font-size: 13px; }}
  button:hover {{ background: #262626; }}
  input[type=range] {{ width: 340px; accent-color: #fff; }}
  .panel {{ display: flex; gap: 22px; flex-wrap: wrap; align-items: flex-start; }}
  .card {{ background: #060606; border: 1px solid #1e1e1e; border-radius: 10px; padding: 12px 14px; }}
  .card h2 {{ font-size: 13px; font-weight: 600; margin: 0 0 8px; color: #cfcfcf; }}
  .card .meta {{ font-size: 11.5px; color: #7a7a7a; margin-top: 8px; }}
  canvas {{ display: block; image-rendering: pixelated; }}
  code {{ color: #b9b9b9; }}
</style>
</head>
<body>
<h1>{title}</h1>
<div class="sub">{subtitle}</div>
<div class="bar">
  <button id="play">▶ 播放</button>
  <button id="prev">◀ 上一步</button>
  <button id="next">下一步 ▶</button>
  <label>速度 <input id="speed" type="range" min="1" max="40" value="8"></label>
  <label>时间步 <input id="slider" type="range" min="0" max="{t_max_minus1}" value="0"></label>
  <span id="readout"></span>
</div>
<div class="panel" id="panel"></div>
<script>
const DATA = {payload};

function b64ToU8(b64) {{
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

const layers = DATA.layers.map(function (spec) {{
  const card = document.createElement('div');
  card.className = 'card';
  const h = document.createElement('h2');
  h.textContent = spec.name;
  card.appendChild(h);
  const cols = spec.cols;
  const rows = Math.ceil(spec.n / cols);
  const cell = spec.cell;
  const canvas = document.createElement('canvas');
  canvas.width = cols * cell;
  canvas.height = rows * cell;
  card.appendChild(canvas);
  const meta = document.createElement('div');
  meta.className = 'meta';
  meta.textContent = spec.n + ' 个神经元 · 网格 ' + rows + '×' + cols;
  card.appendChild(meta);
  document.getElementById('panel').appendChild(card);
  return {{
    name: spec.name, n: spec.n, cols: cols, rows: rows, cell: cell,
    data: b64ToU8(spec.data), ctx: canvas.getContext('2d'), last: -1,
  }};
}});

function draw(t) {{
  let total = 0;
  for (const L of layers) {{
    const ctx = L.ctx, cell = L.cell;
    // 只在时间步变化时重绘，避免重复开销
    const base = t * L.n;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, L.cols * cell, L.rows * cell);
    for (let i = 0; i < L.n; i++) {{
      const v = L.data[base + i];
      total += v;
      ctx.fillStyle = v ? '#ffffff' : '#565656';   // 发放=白，不发放=灰
      ctx.fillRect((i % L.cols) * cell, Math.floor(i / L.cols) * cell, cell - 1, cell - 1);
    }}
  }}
  document.getElementById('readout').textContent =
      't = ' + t + ' / ' + ({t_max_minus1}) + ' · 本步发放 ' + total + ' 个';
  document.getElementById('slider').value = t;
}}

let current = 0, playing = false, raf = null;
const slider = document.getElementById('slider');
const speed = document.getElementById('speed');

function tick() {{
  if (!playing) return;
  const step = Math.max(1, parseInt(speed.value, 10));
  current = Math.min({t_max_minus1}, current + step);
  draw(current);
  if (current >= {t_max_minus1}) {{ playing = false; document.getElementById('play').textContent = '▶ 播放'; return; }}
  raf = requestAnimationFrame(tick);
}}

document.getElementById('play').onclick = function () {{
  playing = !playing;
  this.textContent = playing ? '⏸ 暂停' : '▶ 播放';
  if (playing) {{ if (current >= {t_max_minus1}) current = 0; raf = requestAnimationFrame(tick); }}
  else if (raf) cancelAnimationFrame(raf);
}};
document.getElementById('prev').onclick = function () {{ current = Math.max(0, current - 1); draw(current); }};
document.getElementById('next').onclick = function () {{ current = Math.min({t_max_minus1}, current + 1); draw(current); }};
slider.oninput = function () {{ current = parseInt(this.value, 10); draw(current); }};
speed.oninput = function () {{}};

draw(0);
</script>
</body>
</html>
"""


def encode_layer(tape: np.ndarray) -> str:
    """``(T, N)`` 的 0/1 数组 -> base64 字符串。"""
    array = np.ascontiguousarray((tape > 0).astype(np.uint8))
    return base64.b64encode(array.tobytes()).decode("ascii")


def choose_grid(n: int) -> tuple[int, int, int]:
    """按神经元数量选择一个近似方形的网格与单元格边长。"""
    if n <= 10:
        return 1, n, 22
    if n <= 64:
        return 8, 8, 14
    if n <= 784:
        return 28, 28, 8
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    return rows, cols, max(2, min(8, 400 // cols))


def build_html(
    path: str | Path,
    layer_tapes: list[tuple[str, np.ndarray]],
    *,
    title: str = "脉冲活动可视化",
    subtitle: str = "",
    layer_grids: list[tuple[int, int]] | None = None,
) -> Path:
    """把若干层的 ``(T, N)`` 脉冲磁带写成自包含 HTML。

    ``layer_tapes`` 是 ``[(层名, 磁带), ...]``；``layer_grids`` 可选地指定每层的
    ``(行, 列)`` 网格（例如把 784 个输入神经元排成 28×28 的图像网格）。
    """
    layers = []
    t_ref = None
    for index, (name, tape) in enumerate(layer_tapes):
        array = np.asarray(tape)
        if array.ndim != 2:
            raise ValueError("每层磁带必须是 (T, N)")
        if t_ref is None:
            t_ref = array.shape[0]
        elif array.shape[0] != t_ref:
            raise ValueError("各层时间步数必须一致")
        n = int(array.shape[1])
        spec = None
        if layer_grids is not None and index < len(layer_grids):
            spec = layer_grids[index]
        if spec is not None:
            rows, cols = spec
        else:
            rows, _, _ = choose_grid(n)
            cols = int(np.ceil(n / rows))
        cell = 8 if cols <= 28 else max(2, min(8, 420 // cols))
        layers.append({
            "name": name,
            "n": n,
            "cols": cols,
            "cell": cell,
            "data": encode_layer(array),
        })

    payload = json.dumps({"layers": layers})
    html = _TEMPLATE.format(
        title=title,
        subtitle=subtitle,
        t_max_minus1=max(0, (t_ref or 1) - 1),
        payload=payload,
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


def tapes_from_traces(traces, sample: int = 0, max_input_features: int | None = None):
    """从训练器的 ``LayerTrace`` 列表生成 ``[(层名, (T,N) 数组)]``（CPU numpy）。

    ``max_input_features`` 用于把输入层的 784 条线还原成 28×28 视觉网格时截断。
    """
    import torch

    out = []
    for index, trace in enumerate(traces):
        tape = trace.tape[:, sample].detach().to(torch.uint8).cpu().numpy()
        name = f"输入层 ({tape.shape[1]} 条输入线)" if index == 0 else f"第 {index} 隐层/输出层 ({tape.shape[1]} 个神经元)"
        out.append((name, tape))
    return out
