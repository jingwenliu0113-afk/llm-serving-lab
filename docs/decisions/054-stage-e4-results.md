# 054 — Stage E4 的結果（formal-20261214-e4b）

- 狀態：**結果**。依 053 凍結的規則執行（`freeze.e4 = true`，凍結 commit `f7873a6`，smoke `smoke-e4-20261213c`）。凍結之後沒有改過任何規則、門檻或讀法。執行上的事件（一次使用者要求的中止、Windows 重開機後的暖機 smoke）都記在 053 §9，沒有偏離 053 §7 的程序。
- 日期：2026-12-14
- 對應：053（§2–§7、§9）、024（A5、A10 與尾端分解）、041 v3 §2.2（量與 noise）、025（2K 為 R6）、050（2K、C 25 為 R4）、PREREGISTRATION §13。
- 輸出：`results/stage_e/e4-analysis-20261214/analysis.json`（sha256 `64a885b6…`），由 `benchmarks/stage_e4_analysis.py` 在 Mac 上產生。session 在 `results/stage_e/formal-20261214-e4b/`（raw/ 留在 WSL，只 commit `raw_manifest.json`）。
- **讀法（053 §6，依序取第一個符合的列）**：**R1**，不是 incomplete。
  - 053 的文字：「**主因：短 request 在 FCFS 佇列中排在等待中的長 request 後面**。只改變順序就移除 ≥ 一半的 log 懲罰。」
  - 範圍（053 §6）：只限 Qwen3.5-9B W4A16、vLLM 0.30.0、RTX 5070 Ti、2K、C 25、KV 4 GiB、這個 dataset 與量法；是「在其他條件不變下改變排隊順序的效果」，不是對所有 C 或 L 的推廣。
- 本文的 JSON 路徑：沒有前綴的是 analysis.json；`session.`、`plan.`、`rows[i].` 是 session 目錄中的檔。

## 名詞（053 §2、§4）

- **格**（全部 L 2048、C 25、KV 4 GiB、`max_num_batched_tokens` 2048、prefix caching 關）：
  - **B0**：預設的 FCFS 排程（024 的觀測版基準）；
  - **T**：FCFS 加 `--long-prefill-token-threshold 512`（T512，長類每個 step 最多 prefill 512 token）；
  - **P**：vLLM 內建的 priority 排程（`--scheduling-policy priority`）；mixed 中長類（prompt ≥ 2,049 token）的 request 帶 priority 1，短類用預設的 0，所以短類排在等待中的長類前面；
  - **PT**：P 加 T512。
- **workload**：uniform 只有短類（1,920 + 128 token）；mixed 是 pinned dataset 的短類加 10% 長類（32,640 + 128 token）。
- **量**：U、M 是 uniform、mixed 的短類 P95 TTFT（3 次 restart 平均，ms；括號為 SE）；ρ = ln(M/U)。和 B0 比：f = 1 − ρ_c/ρ_0（懲罰被移除的比例）、m = ln(M_0/M_c)、u = ln(U_c/U_0)。
  類別（024 A5）：M（f ≥ 0.5）與 P（0.2 ≤ f < 0.5）都要求 ρ 與 M 的下降超出 noise（2√(SE₁² + SE₂²)）。**E（有效）**：類別 ∈ {M, P} 且 m ≥ 0.20。

## 執行

1. **前置**（053 §9 第 1–9 項）：smoke c 通過後凍結；第一次正式 `formal-20261213-e4` 在 12 / 24 次 boot 時因使用者要求中止（無效嘗試，數據不分析，沒有看延遲，session 目錄已 commit 作紀錄）。2026-12-14 Windows 重開機後，第一次暖機 smoke 因 Windows 端程式多占顯存而 spill（1 / 8 有效）；使用者關掉這些程式後，第二次暖機 smoke 8 / 8 有效。
2. **正式 `formal-20261214-e4b`**（GPU lock，部署凍結的 `f7873a6`）：
   - `session.started_at` 02:06:58Z，`finished_at` 04:07:54Z（2.02 h；`plan.cap_s` 14,400 s = 4 h，沒有到上限）。
   - 24 / 24 次 boot 有效（`session.outcomes`），`env_valid` true，`env_flags` []，沒有 `stopped`；每列 `valid` 都是 true，`reasons` 都是空的。
   - 49 個 env 檔的 `repo.commit` 都是 `f7873a6`、`dirty` 都是 false。
   - boot 順序等於 plan 的種子洗牌（053 §2，`random.Random(sha256("20261008:stage_e:E4:block:<r>"))`）。
   - 操弄檢查每列都通過：
     - non-default args：四格都有 `max_num_batched_tokens` 2048、`kv_cache_memory_bytes` 4 GiB、prefix caching 關；P、PT 另有 `scheduling_policy` "priority"，T、PT 另有 `long_prefill_token_threshold` 512（`session.runs.*.nondefault`、`rows[i].manip.scheduling_policy`）；
     - block 數都是 248、block size 528；T、PT 的 chunk 檢查（`manip.chunk_ok`）都通過；
     - priority record：6 次 P / PT mixed 都是 n 250、恰好 25 個長類標 priority 1、`short_with_priority` 0；其他 18 次沒有 record（`manip.priority_ok`）。
   - A10（024 的分解檢查，只影響描述量）：22 / 24 次有效。兩次無效是 (d)「iteration indices not consecutive」（`b2-PT-c25-uniform-r2`、`b3-T-c25-mixed-r3`），所以 T@25 mixed 與 PT@25 uniform 的尾端份額沒有值。T、PT 的 mixed 有 preemption，依 A10 (c) 豁免。
   - session 期間對 WSL 的存取（執行者的陳述）：02:07Z 一次唯讀確認 runner 已啟動；同一分鐘內用 `fetch_session.sh` 取回暖機 smoke b（tar 讀取；在 commit `36d3a7a` 的 02:07:10Z 之前）；監看用的 ssh 每 60 s 執行一次 `pgrep`。沒有部署、沒有其他 GPU 工作。
3. **取回**：runner 結束（04:08:52Z，log）之後，`tools/rtx/fetch_session.sh stage_e formal-20261214-e4b`。E4 的正式嘗試只有 `formal-20261213-e4`（中止，無效）與這次，所以這是 053 §7 允許的唯一一次重跑，也是第一個有效的正式 session。
4. **分析**：`stage_e4_analysis.py --session results/stage_e/formal-20261214-e4b --out results/stage_e/e4-analysis-20261214/analysis.json`。
   - 凍結後 harness 沒有改：`git diff f7873a6..HEAD` 在 benchmarks/、configs/、tools/、scripts/、service/ 為空；`harness_sha256` 等於 session 的 `45b5ed36…`。
   - 在另一個新目錄重跑一次，輸出逐位元相同。

## 結果

### 每格（每格 uniform 與 mixed 各 3 次有效 restart）

| 格 | U | M | M ÷ U | ρ（SE） | f | 類別 | m | u | E / I | preemption（mixed 3 次） |
|---|---|---|---|---|---|---|---|---|---|---|
| B0@25 | 4,400.2（13.3） | 23,856.1（105.7） | 5.42 | 1.6904（0.0054） | 參照 | | | | | 0 |
| T@25 | 4,712.9（10.9） | 22,464.9（101.3） | 4.77 | 1.5616（0.0051） | 0.076 | N | 0.060 | 0.069 | **I** | 270（106 / 94 / 70） |
| P@25 | 4,423.0（12.2） | 7,762.7（20.9） | 1.76 | 0.5625（0.0038） | 0.667 | M | 1.123 | 0.005 | **E** | 0 |
| PT@25 | 4,708.7（29.7） | 8,525.9（453.6） | 1.81 | 0.5937（0.0536） | 0.649 | M | 1.029 | 0.068 | **E** | 148（46 / 51 / 51） |

- 來源：`cells.<格>.{U, U_se, M, M_se, rho, rho_se, preemptions_total}`、`versus.<格>.{f, category, m, u, verdict}`。
- **H-C0 閘門**（`gate`）：B0@25 的 M 比 U 高 442.2%，差 19,456 ms 對 noise 門檻 213 ms，通過。這和 Core（+444%）、025（+445%）、050（+442.2%）一致，session 內重現了 H-B4。
- P、PT 的判定都不在門檻邊緣：f（0.667、0.649）高於 M 的 0.5，m（1.123、1.029）遠高於 0.20。T 的 f 0.076 低於 P 的 0.20。

### Hypotheses（053 §5）

| id | 結果 | 事先預測 | 預測對不對 |
|---|---|---|---|
| H-E4-0：B0@25 通過閘門 | supported | supported（已知） | 對 |
| H-E4-R：T@25 為 I | supported（N） | supported（已知） | 對 |
| H-E4a：P@25 為 E | supported（M） | supported，中 | 對；M_P 7.76 s 落在預估的 5–12 s，f 0.667 落在 0.4–0.75 |
| H-E4b：PT@25 為 E 且類別 M | supported | supported，中偏低 | 對；但 PT 沒有比 P 好（見下） |

### 描述量（沒有門檻，不決定任何列）

- **uniform 特異性**：|ln(U_P/U_B0)| = 0.005 ≤ 0.10，預測成立。uniform 中所有 request 的 priority 相同，P 沒有改變 uniform。
- **2 × 2 交互作用**（ρ_B0 − ρ_P）−（ρ_T − ρ_PT）= 0.160（SE 0.054）：priority 在 FCFS 下的效果比在 T512 下大。ρ_PT 與 ρ_P 的差（0.031）在 noise 內，T512 加在 priority 上沒有再改善。
- **去掉開頭 25 個 request**（`burst_free`）：U 主要由開頭同時送出的 25 個 request 決定，穩態的 U′ 小很多：

  | 格 | U′ | M′ | M′ ÷ U′ | f′ |
  |---|---|---|---|---|
  | B0@25 | 1,032.5 | 23,943.9 | 23.2 | 參照 |
  | T@25 | 2,129.6 | 22,883.7 | 10.7 | 0.245 |
  | P@25 | 1,029.4 | 7,795.2 | 7.6 | 0.356 |
  | PT@25 | 2,124.1 | 8,359.4 | 3.9 | 0.564 |

  - **類別 M 依賴凍結的量法**：在穩態量法下，P 的 f′ 是 0.356，相當於 P 的範圍，不是過半。M′ 本身從 23.9 s 降到 7.8 s（−67%）。
  - PT 的 f′ 較大，主要來自 T 讓 U′ 變成兩倍，不是 M′ 改善（M′ 8.4 s 對 P 的 7.8 s）。
- **順序**（mixed，3 次平均）：

  | 格 | 等待配對 | 越過 | 尾端 Q（ms） | 尾端 P（ms） | 尾端等待期間長類工作的份額 |
  |---|---|---|---|---|---|
  | B0@25 | 228.7 | 49.3 | 23,008 | 1,015 | 0.788 |
  | T@25 | 246.7 | 63.3 | 20,511 | 3,574 | 0.770 |
  | P@25 | 1,196.7 | 1,194.7 | 6,594 | 952 | 0.835 |
  | PT@25 | 1,059.0 | 1,056.3 | 6,513 | 1,870 | 0.558 |

  - 預測「P、PT 的越過數 > 0」成立（P 1,195 / 1,197 對）。「B0、T 約為 0」**不成立**：FCFS 下也有 21–26% 的配對是短類先被准入，原因沒有查。
  - 預測「P、PT 的尾端長類工作份額下降」：PT 成立（0.558），**P 不成立**（0.835，比 B0 高）。P 下尾端短類仍等約 6.6 s，等待期間大多是長類的 prefill。
- **代價**（mixed）：

  | 格 | 長類 P95 TTFT（ms） | total token throughput（tok/s） | KV 峰值 | recompute token（每次） |
  |---|---|---|---|---|
  | B0@25 | 23,993 | 4,698.0 | 0.989 | 0 |
  | T@25 | 40,481 | 3,953.1 | 1.000 | 129,738 |
  | P@25 | 75,793 | 4,707.7 | 0.984 | 0 |
  | PT@25 | 165,181 | 2,854.5 | 1.000 | 882,344 |

  - 預測「長類 P95 大幅上升」成立：P 是 B0 的 3.2 倍，PT 是 6.9 倍。priority 把等待轉給長類，throughput 不變。
  - PT 在 KV 用滿後有 preemption 與大量 recompute，throughput 降 39%。
- **尾端分解**（024 的份額，mixed）：等待時 step budget 被長類占用的份額 B0 0.823、P 0.916、PT 0.781；KV 不足的份額 B0 0.061、P 與 PT 0。
- 其他：`gate_zone`（mixed）B0 0.454、T 0.714、P 0.560、PT 0.739；β B0 0.915、P 0.917；allocator 未操弄、未檢驗（waste 上界 0.031，024 A13）。

## 解讀（限 053 §6 的範圍）

- **R1**：在其他條件不變下，只把短 request 排到等待中的長 request 前面，2K、C 25 的短類 P95 TTFT 從 23.9 s 降到 7.8 s，mixed 對 uniform 的比從 5.42 倍降到 1.76 倍（依凍結量法移除 2/3 的 log 懲罰）；uniform 不受影響。
  所以 2K 懲罰的主因是 **FCFS 排隊順序**：短 request 進入佇列時，前面排著等待中的 32K request，要等它們的 prefill 做完。
  這和設計前的事後描述一致（053 §1：排在前面的 prompt token 數與排隊時間的相關係數 0.98，尾端前面的工作 78% 是長類）。
- 同一 session 內，T512 單獨仍然無效（f 0.076，和 025、050 一致）：切小 chunk 只重新分配 step，不改變誰先被服務。
- **剩下的約 1/3 沒有確立**（描述，沒有檢驗）：
  - P 下尾端短類仍等約 6.6 s，等待期間 84% 是長類的 prefill，等待時 step budget 被長類占用的份額 0.916。
  - 這符合 053 §5 H-E4a 的依據（§1 第 4 項的工作量模型）：priority 不會搶占執行中的 request（053 §2 的原始碼核對：每個 step 先排執行中的 request），短類仍要等已經開始的 32K prefill（最多約 6.8 s）。
  - T512 加在 priority 上沒有消掉這部分（PT 與 P 在 noise 內），還帶來 KV 用滿、preemption 與 throughput −39%。
- **「過半」依賴量法**：穩態量法（去掉開頭 25 個）下 P 只移除 36% 的 log 懲罰，穩態比值從 23.2 倍降到 7.6 倍。在任何量法下 P 都是最大的單一改善，但「過半」這個門檻只在凍結量法下成立。
- **代價**：priority 讓長類的 P95 TTFT 變成 3.2 倍（24.0 → 75.8 s）。E4 是成因實驗，不是產品建議，產品設定不變。

## 對既有判定與文件的影響

- H-B4、025（2K 為 R6）、050（2K、C 25 為 R4）的判定都不變；E4 是另外的結果。
- README 中「2K 的成因沒有確立」改為「Stage E4（054）在 2K、C 25 確立主因是 FCFS 排隊順序（R1），剩下約 1/3 未確立」，並附上上面的範圍與量法限定。
- PREREGISTRATION §13 加凍結後註記；053 §9 補上完成紀錄。
- 只有一個 session，SE 只含同 session 內 3 次 restart 的雜訊；和 025、050 的並列是跨 session 的描述。
