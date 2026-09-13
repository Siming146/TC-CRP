"""把 runs/compare 下的 json 收成两张表，供重写 results.md 使用。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "runs" / "compare"


def _load(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if data.get("acc") is None and data.get("acc_after") is None:
        return None
    return data


def collect() -> list[dict]:
    rows = []
    if not COMPARE.exists():
        return rows
    for path in sorted(COMPARE.rglob("seed_*.json")):
        if "_tccrp_raw" in path.parts or "_pcn_" in path.parts:
            continue
        data = _load(path)
        if data is None:
            continue
        data["_path"] = str(path.relative_to(COMPARE))
        rows.append(data)
    return rows


def main() -> None:
    rows = collect()
    print(f"loaded {len(rows)} finished runs")
    for r in rows:
        acc = r.get("acc", r.get("acc_after"))
        print(f"{r.get('method'):20s} {r.get('dataset'):8s} "
              f"{r.get('metric_kind', '?'):10s} acc={acc}  {r.get('_path')}")


if __name__ == "__main__":
    main()
