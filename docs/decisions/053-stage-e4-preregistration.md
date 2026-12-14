# 053 — Stage E4 事先登記：2K、C 25 的 H-B4 懲罰，是不是短 request 在 FCFS 佇列中排在長 request 的 prefill 工作後面？

- 狀態：**FROZEN**（2026-12-13，smoke `smoke-e4-20261213c`；`freeze.e4 = true`）。凍結前沒有任何 E4 數據（smoke 的延遲都遮蔽、沒有看）；凍結時沒有修改任何規則、門檻或讀法，只補上 §9 的執行紀錄。
- 日期：2026-12-13
- 對應：023、024（量、A5 類別、noise、A10）、025（2K 為 R6）、041 v3 §2、050（R4：C 25 的成因沒有確立）、052（Phase 3 結案）、PREREGISTRATION §13。
- **使用者決定**（2026-12-13，對話中）：要求找出「2K 為什麼會飆到 5.4 倍的主因」，找不到就「實際去跑或是測試」；同日回報 RTX 已可使用。
  這是 052 結案之後新增的研究項目。範圍只限這個問題，屬於 SPEC Advanced 的隔離目標之一（scheduler），不是 Optional。
  vLLM 不修改，用的是 vLLM 0.30.0 內建的 `--scheduling-policy priority`。

## 1. 背景

- H-B4：在 2K、C 25（Core B 的 C_knee）加入 10% 的 32K request，短類 P95 TTFT 從 uniform 的約 4.26 s 變成約 23.2 s，比值約 5.4。
  Core 為 +444%，025 的 B0 為 +445%，050 的 B0@25 為 +442%。
- 025：2K 落在 R6。T512 為 N，關閉准入閘門（G）為 W，KV 3 GiB（K3）的 a 只有 0.123。
- 050：讀法 R4。C 25 的失效需要和 C 有關的因素，符合 S（負載），但和負載 × KV 的交互作用分不開，**成因沒有確立**。
- **設計前看過的事後描述**（揭露，descriptive_only；腳本與輸出在 `results/stage_e/prereg-e4/`，資料是 Advanced 已 commit 的 derived）：
  1. **短類的 TTFT 幾乎全是排隊**。B0 2K mixed 的尾端（短類 TTFT ≥ P90）中，Q 為 21.6–22.5 s，P 為 0.99 s，F 為 0.39 s；
     uniform 的尾端 Q 為 3.1 s，P 為 1.0 s。mixed 的短類 Q 中位數為 8.8–9.7 s，uniform 約為 0。
  2. **C 25 的 U 由開頭同時送出的 25 個 request 決定**（050 核對事實第 4 項）。去掉前 25 個，uniform 的短類 P95 是 996 ms，M 不變（23.3 s）。
     所以穩態下的比值約 23 倍；5.4 倍是被分母低估，不是被分母放大。
  3. **長 request 占 10% 的 request 數，卻占 65.4% 的 prompt token**。mixed 與 uniform 的 prompt 處理量幾乎相同（4,765 對 4,838 tok/s），
     request 速率則從 2.52 降到 0.954 req/s。
  4. **「排在前面的工作量」幾乎完全預測短類的排隊時間**。對每個短 request（去掉前 25 個），把它進佇列時
     「正在 prefill 的 request 剩下的 prompt token」加上「比它早進佇列、還沒被准入的 request 的 prompt token」，
     除以由長 request 估出的 prefill 速率（4,817 tok/s）作為預測：
     - 和實測 Q 的相關係數為 0.981–0.985，斜率 Q ≈ 0.955 × 預測；
     - 尾端 10% 的實測 Q 為 21.9–22.8 s，預測為 22.3–23.5 s；
     - 尾端短 request 前面的工作量中，有 0.77–0.78 是長 request 的 token。
     K3 也符合（相關係數 0.974–0.986）。T 下不適用（長 request 被切段後，由它估出的速率不再是 prefill 速率）。
  5. **8K、C 8 的型態不同**。短類 Q 的中位數為 0，只有尾端受影響（尾端 Q 約 5.4 s，約等於一個長 request 的 prefill）。
- 推測（待檢驗）：2K、C 25 的懲罰主要來自短 request 在 FCFS 佇列中排在長 request 的 prefill 工作後面，
  也就是等待中的長 request 排在它前面，加上執行中長 request 的 chunk 占用 budget。
  上面第 4 項只是相關。要確立因果，必須在其他條件不變的前提下改變排隊順序。

## 2. 設計

- **2 × 2**：排程政策（FCFS / priority）× long prefill threshold（無 / 512），都在 L 2048、C 25、KV 4 GiB。

  | 格 | 政策 | threshold | 伺服器 |
  |---|---|---|---|
  | B0@25 | FCFS | 無 | 024 的觀測版 B0（`stage_e2_plan.server_argv_for("B0")`） |
  | T@25 | FCFS | 512 | 024 的 T（`server_argv_for("T")`） |
  | P@25 | priority | 無 | B0 加 `--scheduling-policy priority` |
  | PT@25 | priority | 512 | T 加 `--scheduling-policy priority` |

- 每格 uniform 與 mixed 各 3 次 restart，一次 boot 一個 bench（024），共 24 次 boot。
  三個 restart block 各含 8 次 boot，block 內的順序以 `Random(sha256("20261008:stage_e:E4:block:<r>"))` 洗牌。
- **client**：Core B 的 `vllm bench serve`（E2 的 `bench_argv_for`，request-id 前綴 `e4-…`）。
  P、PT 的 mixed 改經 `benchmarks/bench_priority.py` 執行同一個 bench：
  - prompt ≥ 2,049 token 的 request（長類，32,640 token）在 body 帶 `priority: 1`；
  - 短類（1,920 token）不帶，使用 vLLM 預設的 0（數字小的先處理）；
  - wrapper 只設定 vLLM bench 自己的 `request_overrides`，不新增、刪除、重排或修改任何 request，並在第一個 request 之前寫下 record。
  uniform 的所有 request 優先權都相同，所以 P、PT 的 uniform 用原本的 bench。
- **vLLM 0.30.0 的行為**（2026-12-13 在 WSL 的 venv 原始碼核對）：
  - completions API 的 `priority` 欄位會傳進引擎；沒有啟用 priority 政策時，非 0 的值會被拒絕。
  - priority 政策下，等待佇列依 (priority, arrival_time) 排序。
  - 每個 step 先排執行中的 request，再排等待中的 request；等待中的 request 不會搶占執行中的 request。
  - 執行中的 request 拿不到 block 時，被搶占的是 (priority, arrival_time) 最大的那個，也就是長類。
  - 所以 **P 讓短類越過「等待中」的長類，但不能越過「執行中」長類的 prefill**；**PT 再把執行中長類每個 step 的用量限制在 512 token**。
    T 也會把短類切段（1,920 > 512），這是 025 已知的代價。
- timeout：`capacity_plan.bench_timeout_s(2048, mix, 25, TAU1_S)`，T、P、PT 加倍（改變 scheduler 時沿用 039 / 041 的規則）。
- mixed 用 pin 住的 `data/core_b/mixed-2048.jsonl`（`--disable-shuffle`）。前 20 列有 2 個長類，smoke 也會操弄到。
- **程式**：`configs/stage_e4.toml`，`benchmarks/stage_e4_plan.py`、`run_stage_e4.py`、`stage_e4_analysis.py`、`bench_priority.py`，`tests/test_stage_e4.py`。
  E2 的凍結檔沒有修改，E4 只 import 它們的函式。

## 3. 操弄檢查與有效性

- 每列沿用 E2 的有效性：024 A1，T、PT 的 chunk 檢查，031 的 spill；prefix caching 一律關閉（`cache_config_info`）。
- **伺服器**：non-default args 中，P、PT 恰好有 `scheduling_policy = 'priority'`，B0、T 沒有。
- **client**：P、PT mixed 的 wrapper record 必須同時符合：
  - `long_indices` 等於 bench `input_lens` 中 ≥ 2,049 的位置，且不是空的；
  - `priority` 為 1；
  - 沒有短類帶 priority；
  - n = N。
  其他 boot 不能有 record。不符合時該列無效。
  沒有 priority 政策的伺服器會拒絕非 0 的 priority，所以所有 request 都完成，就表示伺服器接受了 priority。
- 一列無效後，同一 (格, mix) 的其餘 run 跳過；單一列不補跑；有效 run 少於 3 次時該格為 NT。
- 每次 boot 前依 031 檢查閒置（閒置顯存上限 1,018 MiB）；連續三次 boot 沒有 ready 時停止 session；超過上限時間就不再開始新的 boot。

## 4. 量（沿用 024 與 041 v3 §2.2，門檻不變）

- U、M：uniform 與 mixed 的短類 P95 TTFT，3 次 restart 的平均（ms），SE = s/√3。ρ = ln(M/U)。
- 和同一 session 的 B0@25 比：
  - f = 1 − ρ_c/ρ_0；
  - 類別依 024 A5：M（f ≥ 0.5）與 P（0.2 ≤ f < 0.5）都要求 ρ 與 M 的下降超出 noise，另有 R、W、N；
  - m = ln(M_0/M_c)，u = ln(U_c/U_0)。
- **E（有效）**：類別 ∈ {M, P}，且 m ≥ 0.20；其他為 **I**。noise：兩值之差 > 2√(SE₁² + SE₂²)。
- **H-C0 閘門**：B0@25 以 `core_b_analysis.h_b4_values` 判定（M 比 U 高 ≥ 20% 且超出 noise）。
- 判定程式：`stage_e4_analysis.py`。cell、gate、versus、describe 直接使用 `stage_e2_analysis` 凍結的函式。

## 5. Hypotheses 與事先預測

| id | 內容 | 預測 | 信心 |
|---|---|---|---|
| H-E4-0 | B0@25 通過 H-C0 閘門 | supported | 已知（025、050） |
| H-E4-R | T@25 為 I | supported | 已知（025、050） |
| H-E4a | P@25 為 E | supported | 中 |
| H-E4b | PT@25 為 E，且類別為 M | supported | 中偏低 |

- H-E4a 的依據：依 §1 第 4 項的工作量模型，P 拿掉了等待中的長類，剩下的是執行中長類的剩餘 prefill（最多約 6.8 s）與排在前面的短類。
  粗估 M_P 約 5–12 s，f 約 0.4–0.75，類別落在 P 或 M。
- H-E4b 的不確定處：
  - T 也把短類切成 4 段（T 的 uniform 尾端 P 約 1.8 s，B0 約 1.0 s）；
  - 執行中的長類各占 66 個 block（共 247 個），短類可能改成等 block；
  - T@25 每次有 82–117 次 preemption。
- **描述量**（沒有門檻，不決定任何列）：
  - uniform 特異性 |ln(U_P/U_B0)| ≤ 0.10，預測成立（uniform 的優先權全相同）；
  - 2 × 2 交互作用 (ρ_B0 − ρ_P) − (ρ_T − ρ_PT)；
  - 去掉前 25 個 request 的 U′、M′、ρ′、f′；
  - 順序描述：等待配對數與越過數（預測 P、PT > 0，B0、T 約為 0）、尾端短類的 Q 與 P、尾端等待期間長類工作的份額（預測 P、PT 下降）；
  - 代價：長類 P95 TTFT（預測 P、PT 大幅上升）、throughput、preemption、R；
  - E2 的其他描述量（Λ、L̄q、β、gate-zone、尾端分解的份額、unexplained-break）。

## 6. 解讀表（依序取第一個符合的列）

| 列 | 條件 | 讀法 |
|---|---|---|
| R0 | B0@25 的 H-C0 失敗 | session 內沒有重現 H-B4，不歸因 |
| R0c | B0@25、P@25、PT@25 任一為 NT | incomplete |
| R1 | P@25 為 E，且類別 M | **主因：短 request 在 FCFS 佇列中排在等待中的長 request 後面**。只改變順序就移除 ≥ 一半的 log 懲罰 |
| R2 | PT@25 為 E，且類別 M | **主因：長 request 的 prefill 工作擋在短 request 前面**。等待中的長類（順序）與執行中長類的 budget 要一起移除；只改順序不到一半 |
| R3 | P@25 或 PT@25 為 E（類別 P） | 部分成因：移除長類的工作量只消掉 20–50% 的 log 懲罰，其餘這裡無法解釋 |
| R4 | 其他（兩者都是 I） | 等待順序與 long prefill budget 都不是主因；剩下的候選（執行中長類占住的 KV block、step 成本）沒有檢驗 |

- T@25 為 E 時加註「session 內沒有重現 025 / 050 的 N」。
- 能說的範圍：只限這個模型（Qwen3.5-9B W4A16）、vLLM 0.30.0、RTX 5070 Ti、2K、C 25、KV 4 GiB、這個 dataset 與量法。
  R1 / R2 是「在其他條件不變下改變排隊順序或 budget 的效果」，不是對所有 C 或 L 的推廣。
- 025、050、H-B4 的判定都不變。E4 的結果另外報告。

## 7. 執行與凍結

1. commit 本文（DRAFT）、harness、設定與測試，再 deploy 到 WSL（`scripts/deploy_bundle.py`）。
2. **smoke** `smoke-e4-<日期>`：在 GPU lock 下執行，8 次 boot，每格每 mix 1 次，N 20，延遲遮蔽、不看。必須全部通過：
   - 涵蓋全部 (格, mix)；每次 boot 都有效；
   - A10（(c) 只在有 preemption 時豁免）；T、PT 的 chunk 檢查；
   - P、PT mixed 的 priority record；每次 boot 的 scheduling_policy 符合條件；
   - block 數都是 248；derived 與順序描述都存在；
   - 沒有 spill，teardown 乾淨。
3. **凍結**：`freeze.e4 = true`、`smoke_e4 = <id>`，commit，再 deploy 凍結的 commit。之後不再修改任何門檻、讀法或程式。
4. **正式** `formal-<日期>-e4`：在 GPU lock 下執行 24 次 boot，上限 4 h（預估 2–2.5 h）。
   只分析第一個有效的正式 session；最多一次無效嘗試（env 無效或停止）加一次重跑。
5. 取回、在 Mac 上執行 `stage_e4_analysis.py`，結果寫入 decision 054。

## 8. 揭露與限制

- 設計者看過 Core、Advanced、Stage C–E 的全部結果，以及 §1 的事後描述；這個推測是看過數據後才提出的。門檻（0.2 / 0.5 / m 0.20 / noise）沿用 024 與 041，沒有新的門檻。
- 封閉迴路下，priority 會讓長類被延後，佔住 client slot 的長類可能變多，短類的負載也會跟著改變。這是操弄本身的一部分，用長類 P95 與 throughput 報告。
- C 25 的 U 由開頭同時送出的 request 決定。判定沿用 024 / 025 / 050 的量法，去掉開頭的版本只作描述。
- 只有一個模型、一個 runtime 版本、一張 GPU。T 只測 512。KV 不能調高（熱 boot 上限約 4.14 GiB），所以「高負載、KV 不受限」的格子仍然做不出來。
- allocator 未操弄，未檢驗。

## 9. 執行紀錄

1. **smoke `smoke-e4-20261213`（失敗，原因和 E4 無關）**：在 GPU lock 下，部署 `1b67b24`，2026-12-13 05:55:47–05:58:13Z。
   - 前三次 boot（B0 uniform、B0 mixed、T uniform）都在載入模型時失敗（`LocalEntryNotFoundError`：offline 模式下 HF cache 中沒有 pin 住的 snapshot）。依「連續三次沒有 ready 就停止」的規則停止，其餘 5 次跳過。
   - 原因：WSL 的 `~/.cache/huggingface/hub` 整個不見了（目錄 mtime 2026-12-12 13:13，WSL 時間）。Core B 的模型與 tokenizer 都不在；本專案的刪除紀錄沒有這筆。
   - 沒有任何 bench 執行，沒有延遲數據。session 目錄留在 WSL 的 `results/stage_e/smoke-e4-20261213/` 作為紀錄。
2. **重新下載模型**（使用者 2026-12-13 同意這次大型下載）：在 WSL 以 `huggingface_hub.snapshot_download` 下載 `RedHatAI/Qwen3.5-9B-quantized.w4a16@a398088c4228b0ae0c8c78df88fd1e4bf445f068` 到同一個 `HF_HOME`，再核對 pins 的大小與 sha256（結果見下一項）。
   - 2026-12-13 06:03–06:17:58Z（WSL）。snapshot 共 11,456,889,836 B（pins 的 11,456,885,740 B 加上目錄本身的 4,096 B）。
   - `model.safetensors` 10,950,193,416 B，sha256 `48e5ff6e04503c79e4e8101fc05ec4d0c4af48300c8902112f43b9d98ea2cd17`，和 pins 的 `48e5ff6e…cd17` 與大小相同；`model_mtp.safetensors` 486,582,848 B，與 pins 相同。
   - pins 沒有這個 repo 的 tokenizer 雜湊；revision 是 commit hash，而且 A10 (a) 會逐 request 核對 prompt token 數與 pin 住的 dataset 是否一致。
3. **plan 檔遺失**：第一次重跑時，WSL 在兩次連線之間重啟過，`/tmp` 被清掉，plan 檔不見，runner 在任何 boot 之前就退出（06:18:53Z）。之後 plan 改放在家目錄。
4. **smoke `smoke-e4-20261213b`（失敗：一次 spill 判定）**：同一個部署（`1b67b24`）與同一份 smoke plan，06:19:13–06:35:43Z。
   - 8 次 boot 都跑完，7 次有效。除了 `no_spill` 與 `every_boot_valid`，其他檢查都通過：
     - 涵蓋全部 (格, mix)、A10、T 與 PT 的 chunk 檢查；
     - priority record：兩個 wrapper boot 都恰好標出 idx 4、10；
     - scheduling_policy：P、PT 為 priority，B0、T 為 fcfs；
     - block 數都是 248；derived 與順序描述都存在；teardown 乾淨。
   - 無效的是第一個 boot（B0 uniform）。Windows 共享顯存在 ready 時是 142.1 MiB，bench 後是 207.1 MiB，差 65.0 MiB，達到 031 的 64 MiB 門檻（≥ 64 即判 spill）。
   - 型態（描述，沒有看延遲）：
     - 共享顯存的讀數只在約 62、約 143、約 206 MiB 三個值之間，間隔約 64 MiB；
     - 其餘 7 次 boot 在 ready 時就已經是 206 MiB，bench 後的差為 +2 或 −62 MiB；
     - 只有 WSL 重啟後的第一個伺服器在 ready 時停在低檔。
   - 處理：031 的門檻是凍結的，不修改。改為保持 WSL 開機（一個只執行 sleep、不使用 GPU 的連線），再重跑 smoke。正式 session 也在 WSL 保持開機的狀態下接著執行。
5. **smoke `smoke-e4-20261213c`（通過）**：同一個部署（`1b67b24`）與同一份 smoke plan，06:36:47–06:51:47Z，WSL 保持開機。
   - 8 / 8 次 boot 有效，§7 的 11 項檢查都通過；measured blocks 都是 248。
   - 共享顯存在每次 ready 時都是 206.2 MiB，bench 後的差為 +2.0 或 −62.0 MiB。
   - harness_sha256 `45b5ed36…`（`stage_e4_plan.harness_sha256()`）。
   - 三次 smoke 的 session 目錄（不含 raw/）都 commit 在 `results/stage_e/`。
6. **凍結**：`configs/stage_e4.toml` 的 `freeze.e4 = true`、`smoke_e4 = "smoke-e4-20261213c"`；harness 沒有修改。正式 session 用凍結的 commit，在 WSL 保持開機的狀態下接著執行。
7. **正式 `formal-20261213-e4`（中止，無效嘗試）**：部署凍結的 `f7873a6`，2026-12-13 06:52:34Z 在 GPU lock 下開始。
   - 07:52Z 左右，使用者在對話中要求「先暫停」。runner 沒有暫停功能，所以送出 SIGTERM，07:52:44Z 收尾：status `aborted`，完成 12 / 24 次 boot（12 次都有效），伺服器已關閉，lock 已釋放。
   - 依 §7，這是第一次無效嘗試，還允許重跑一次（新的 session id，24 次 boot 全部重跑）；這次的數據不分析。
   - 中止前後都沒有看這次 session 的延遲。
8. **暖機 smoke `smoke-e4-20261214`（無效；只為暖機，不是凍結證據）**：使用者在 2026-12-14 要求重跑。連線時 Windows 剛在 01:19:48Z 重新開機（adapter LUID 由 `…112ce` 變成 `…1132a`），WSL 也跟著重開。
   - 為避免第 4 項那種「WSL 重開後第一個伺服器」的 spill 讓最後一次正式嘗試無效，先在 GPU lock 下用同一份 smoke plan（部署 `f7873a6`）跑一次，01:23:12–01:33:58Z，WSL 用 keepalive 保持開機。
   - 1 / 8 次 boot 有效，其餘 7 次都被 031 的 spill 檢查判為無效：
     - B0 uniform：bench 後的共享顯存比 ready 多 66.0 MiB（≥ 64）；
     - 其餘 6 次：ready 時的共享顯存比開機前多 177.9–208.0 MiB（> 160），依規則沒有跑 bench。
   - 和 12-13 的差別（描述，沒有看延遲）：
     - 開機前的閒置專用顯存是 773–935 MiB，12-13 的 smoke c 與正式嘗試都是 729 MiB；
     - ready 時的共享顯存是 174.9–271.9 MiB，12-13 是 206.2 MiB；
     - 解讀：重開機後 Windows 端常駐的桌面程式又開了起來，多用了約 100 MiB 專用顯存。閒置量仍在 1,018 MiB 的界限內，但 vLLM 幾乎用滿專用顯存，多出來的部分被 Windows 放到共享記憶體。
   - 處理：031 的門檻不修改；在這個狀態下不開正式重跑。請使用者關掉 Windows 端使用 GPU 的程式後，再跑一次暖機 smoke，8 / 8 次 boot 有效才開正式重跑。
9. **暖機 smoke `smoke-e4-20261214b`（通過；只為暖機，凍結證據仍是 smoke c）**：使用者關掉 Windows 端使用 GPU 的程式後，閒置專用顯存回到 731 MiB。同一個部署與同一份 smoke plan，01:52:09–02:06:47Z，WSL 保持開機。
   - 8 / 8 次 boot 有效，§7 的 11 項檢查都通過。
   - 開機前閒置 609–731 MiB；ready 時共享顯存 140.5–172.6 MiB，bench 後的差都在 ±31 MiB 內。
10. **正式重跑 `formal-20261214-e4b`**：部署凍結的 `f7873a6`，2026-12-14 02:06:55Z 在 GPU lock 下開始（§7 唯一一次重跑；前一次無效嘗試是第 7 項）。
   - 04:07:54Z 結束：24 / 24 次 boot 有效，env 有效，沒有停止、沒有到上限。這是第一個有效的正式 session，依 §7 分析。結果見 decision 054（讀法 R1）。
