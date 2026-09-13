"""一次性修复脚本：把 tccrp.py 里因锚点碰撞造成的重复 / 错位行复原。

损坏区域（锚点哈希碰撞导致 `"ok"` 那行被插了两次，随后一次范围编辑又误删了
`"output_div"` 行、留下了重复的续行）：

    "hidden_div": ...,
    "ok": (h[...] == 0 and h[...] == 0
           and o[...] == 0 and o[...] == 0),
           and o[...] == 0 and o[...] == 0),

修好后应是：

    "hidden_div": ...,
    "output_div": ...,
    "ok": (h[...] == 0 and h[...] == 0
           and o[...] == 0 and o[...] == 0),

用法：python3 tools/fix_tccrp.py
"""

import io
import sys

P = "/mnt/e/Works/hebbevent/snn_cuda/snn_cuda/tccrp.py"
s = io.open(P, encoding="utf-8").read()

BAD = '''            "hidden_div": self._diversity(self.hidden.mu),
            "ok": (h["violating_rows"] == 0 and h["out_of_range"] == 0
                   and o["violating_rows"] == 0 and o["out_of_range"] == 0),
                   and o["violating_rows"] == 0 and o["out_of_range"] == 0),
'''

GOOD = '''            "hidden_div": self._diversity(self.hidden.mu),
            "output_div": self._diversity(self.output.mu),
            "ok": (h["violating_rows"] == 0 and h["out_of_range"] == 0
                   and o["violating_rows"] == 0 and o["out_of_range"] == 0),
'''

if BAD in s:
    io.open(P, "w", encoding="utf-8").write(s.replace(BAD, GOOD, 1))
    print("已修复：恢复 output_div 行并删除重复续行")
else:
    i = s.find('"hidden_div"')
    print("未匹配到预期模式，下面是实际内容：")
    print(s[i - 20:i + 420])
    sys.exit(2)
