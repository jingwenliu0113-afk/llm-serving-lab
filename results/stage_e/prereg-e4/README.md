# Stage E4 prereg（053 的揭露，descriptive_only）

053 寫成之前，設計者已用 Advanced 已 commit 的 derived（`results/advanced/formal-20261011-adv/derived/`）重算下列描述統計。
這裡保存可以重跑的腳本與輸出，讓「已知」與「揭露」可以稽核。這些不是 Stage E4 的數據，也不是檢定。

| 腳本 | 內容 |
|---|---|
| `workahead.py` | B0 / K3 / T 的 2K、C 25 與 B0 的 8K、C 8：短類 P95（含與不含開頭 C 個）、尾端的 Q / P / F、Q 中位數、prompt 處理量、長類 token 份額；mixed 的工作量模型（排在前面的 prompt token ÷ prefill 速率）與 Q 的相關、斜率、尾端平均，以及長類工作的份額 |

- 從 repo 根目錄執行：`python3 results/stage_e/prereg-e4/workahead.py`；`output.txt` 是 2026-12-13 的輸出。
