# Commit 編號對照（2026-11-29 倉庫整理）

2026-11-29 公開整理倉庫時改寫了 Git 歷史，移除了僅供本機使用的工作檔與提交尾註。所有 commit 的時間都沒有改變，
但 commit 編號因此改變。本檔列出舊文件引用的舊編號所對應的新 commit。

- 其他變動：
  - 同時從歷史移除了 `docs/STORAGE_PLAN.md`（現改為公開短檔）與 `docs/PUBLIC_RELEASE_AUDIT.md`。
  - 把檔案內容中引用的舊 commit 編號換成新編號（約 2,500 個檔案、2,700 行，只有編號不同；多數是 `results/**/env`
    快照的 `commit` 欄位，也包含 `freeze_commit`、`deployed_commit`、測試、設定與 decision 文件中的編號）。
    被引用的舊 commit 沒有新 commit 時，換成它之前最近一個有新 commit 的 commit（兩者的程式與資料相同）。
  - 內容因此改變的檔案（`analysis.json`、`session.json`、`plan.json`、`service/profiles/` 等），其他檔案記錄的完整
    64 碼 sha256 也一併換成新值，共 24 個。以縮寫記錄的 sha256 沒有更新，仍是整理前的值，見第二張表。
- 驗證：以 author 時間、committer 時間加標題配對 281 組 commit，沒有重複配對；舊歷史的最後一個 commit `4442f83`
  整理後只剩 README 的修改，標題因此改寫，以相同的 author 與 committer 時間對應新 `585e140`。
  除上述變動外，檔案內容逐位元相同。
- 沒有對應新 commit 的 44 個 commit，只改了被移除的檔案。

## 檔案中仍引用的舊 commit 編號

| 舊 | 新 | 標題 | 引用處 |
| --- | --- | --- | --- |
| `0ec7b92` | `706485b` | Stage Q review fixes, part 1 (040 DRAFT): Q1 / Q2 harness | decision 043 |
| `146d260` | `7d1b41a` | 028 C0 probe plan, 029 capserve architecture, 030 Stage C preregistration … | `service/tests/test_profile.py` |
| `19446d7` | （沒有新 commit） | docs: NEXT -- Mac lock held by incident-investigator … | `README.md`、`configs/pins.toml` |
| `1d952c2` | `8dff0bc` | feat: add core A harness, quality subsets and storage plan; reselect models … | `tests/test_env_capture.py` |
| `2c5fddf` | （沒有新 commit） | docs: read-only pre-public audit of HEAD and full history … | decision 041、047、048 |
| `3eafb5f` | `e84642a` | Freeze E2 (041 §2.10) … | decision 050 |
| `4cb751f` | `c182b20` | 026 + README + NEXT: wrap up … | `tests/test_frozen_untouched.py` |
| `5201760` | `0ee0d80` | Phase 2 closure review fixes … | `service/README.md` |
| `7513d62` | `5271d62` | Stage C rerun results (035) … | `service/README.md` |
| `80f233b` | `b0d7d87` | E1-P review fixes (DRAFT) … | decision 041 |
| `88936bb` | `db1ab1a` | Stage Q q2 formal formal-20261031-q2 … | `configs/stage_e2.toml`、`tests/test_stage_e2_plan.py` |
| `8b9e8fd` | `9059936` | Second-round review fixes (DRAFT) … | decision 041 |
| `91e6e73` | `1da87cb` | Stage D second review (039 DRAFT) … | `tests/test_stage_d_frozen.py` |
| `97a948c` | `02bb448` | freeze Advanced (024, PREREGISTRATION §7 FROZEN) … | `tests/test_frozen_untouched.py` |
| `99f3327` | `6a5a048` | E3 analysis e3-analysis-20261031 … | decision 047 |
| `a094f5c` | （沒有新 commit） | NEXT: Stage V frozen … | decision 051 |
| `a7ee04c` | `d08c9e4` | results: 4B -fa auto probe with -lv 4 … | decision 013 |
| `b7863a9` | （沒有新 commit） | docs: update NEXT with commits, artifacts and next steps | decision 013 |
| `b792196` | `1d4959b` | Stage E2 analysis e2-analysis-20261031 … | decision 050、`tests/test_stage_v_frozen.py` |
| `b9088a3` | `194b5d4` | Stage Q q1-metal formal attempt 2 … | decision 047 |
| `c7ad0b4` | `29d7a6e` | Freeze Stage V (044 凍結) … | decision 051 |
| `c7ecdd4` | （沒有新 commit） | NEXT: pause point … | decision 040 |
| `c9202c5` | `cce2cc4` | capserve v1 (038 §4): in-process tokenizer … | `service/README.md`、`service/deploy/rtx.toml`、`service/deploy/rtx-verified.toml`、`service/tests/test_deploy.py` |
| `c95cbf4` | `92106b2` | E1-D analysis (041 v3 §1, descriptive only) … | decision 045 |
| `eb6eef1` | `5b0af5f` | results: quality pilot for both sizes (52/52 ok) … | `configs/pins.toml` |
| `f0eee6a` | `a2768a8` | 031 amendment (user-approved): two-stage spill guard … | `tests/test_stage_c_frozen.py` |
| `fd95164` | `f9cceb9` | Stage D FROZEN (039) … | decision 043 |

沒有新 commit 的 5 個，程式與資料和它們之前最近一個有新 commit 的 commit 相同，對應如下：
`19446d7` → `5db5c4d`、`2c5fddf` → `d4022f7`、`a094f5c` → `28317ee`、`b7863a9` → `c268554`、`c7ecdd4` → `46597b3`。

## 仍是整理前數值的 sha256 縮寫

| 舊縮寫 | 新值開頭 | 是什麼 | 引用處 |
| --- | --- | --- | --- |
| `53488c6d` | `e02fc4c0` | Stage D 的 `capserve_sha256` | `README.md`、`service/README.md`、decision 042、043、051 |
| `cd2aa428` | `dd0b248b` | V-ADM 的 `analysis.json` | decision 051 |
| `0a76ae7f` | `7dd05799` | V-CLS 的 `analysis.json` | decision 051 |
| `02afafe9` | `7e6504fd` | `verified-formal-20261031-v-adm-b0.json` 的 `content_sha256` | decision 051 |
| `1863d7e1` | `51db77a0` | `verified-formal-20261017-c1b.json` 的 `content_sha256` | decision 051 |
| `99521be7` | `6b06cd7f` | `verified-formal-20261031-v-cls-b0.json` 的 `content_sha256` | decision 051 |
| `d14caf40` | `d3d8af54` | `verified-formal-20261023-d-a2-b0.json` 的 `content_sha256` | decision 051 |
| `e8d81160` | `6a5ddae0` | V-CLS 的 `plan_sha256` | decision 051 |
