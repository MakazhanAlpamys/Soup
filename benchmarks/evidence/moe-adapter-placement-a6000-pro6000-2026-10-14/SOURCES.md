# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| resident-placement-report.md | 99213 | 9eb4ab101129231b0afe5afbdd8b2152cd267dd8c26488b328d70e89c981db8f | no | Supplies tuning NLL, accuracy, gate drops, timing, CUDA memory, recipe and limits. Contains internal approval history and hosting details. |
| confirmation-tables.md | 9554 | 0f61196dca827e0e6ff8c524ea2006f3800575b50e043ad32a0062d6d2a10fd3 | no | Supplies rounded confirmation NLL, task gaps, verdicts and replication counts. Contains approval history. |
| confirmation-summary.json | 61597 | cb6203821e7fcc161ae9815ee02a52636e64c09c72c2ce0ae4e3cb0f5cc40573 | no | Supplies confirmation metrics, per-seed values and RAM-tier disposition. Contains approval history. |
| split.json | 47637 | b737ac8f40e20410c6d8ac3b9151ff594c4fd20519741a6e32f84bcff1fad51e | yes | Frozen published split. Supplies calibration, training and tuning counts, seed and token cap. |
| confirm-split.json | 3679 | 7224983fbec5802231f31fca9e28b628e08d81c74f81b2ffb6d81b3fa01b9683 | yes | Hash-pinned in the study. Supplies the confirmation count, grouping and near-duplicate filter. |
| hot-olmoe.json | 12292 | 8775fae4eec284580746da0770a0a968b2abb3bbcd186e5ae857e3f10ab6e9b2 | yes | Frozen routing profile. Supplies the 16-of-64 selection and first OLMoE host inventory. |
| hot-qwen35.json | 110668 | db3a4444fb11b76464a416c63bfd1174e931820bfa5c8fc282895ff88b474342 | yes | Frozen routing profile. Supplies the 64-of-256 selection and first Qwen host inventory. |
| runtime-freeze.txt | 1050 | 80fb88f2fad4cb8b09f656ccaefc78f4d67e529eee9f1cf0b0325f5d52f2736b | yes | Supplies the resident training library versions. |
| runtime-freeze-ramtier.txt | 1467 | 10df0b5a9fe76246084a5c99cc42a8d8a82e2438a1714a1908d9cafec5c7373c | yes | Supplies additional RAM-tier library pins. |
| parity-qwen35.json | 143683 | b02fd59b0864833aeeca660977bfd0aa3e28ffa1f153c9aa4ef78ece878cffc6 | yes | Supplies the RAM-tier host, NF4 settings, gradient and loss errors, and parity limits. |
| original-olmoe-second-host.json | 412428 | 5169308058a666febb30c081e775740ad291b739dc120e051333baff197a46d4 | no | Supplies the second original OLMoE host inventory. Includes raw generations. |
| original-qwen-second-host.json | 560185 | b4328df104abd0cf1d76826eaf56fb4db758a637b1ccae57d4709fd8416d71cf | no | Supplies the second original Qwen host inventory. Includes raw generations. |
| confirmation-olmoe-first-host.json | 678720 | ba34c27afbe5c5728c240be746d30ff05ae94d8f67aceaef7e4cc01dcba5c811 | no | Supplies the 48-CPU confirmation host inventory. Includes raw generations. |
| confirmation-olmoe-second-host.json | 678719 | 4afb419dcdb7969aaa3b2b08557a7d8fb5e58051f9497d1283d19e1c427d725a | no | Supplies the 28-CPU confirmation host inventory. Includes raw generations. |
| confirmation-qwen-workstation-host.json | 857759 | 6d1cee534ac2c37226ee38a1219eadbf4c8bb4872a062309b7745c5de1598832 | no | Supplies the Workstation Edition confirmation host inventory. Includes raw generations. |
| confirmation-qwen-server-host.json | 857754 | f9536153c38fbbd7e32b803cccfa57aa808fafcc658b5e396e8be1df25d71781 | no | Supplies the second 128-CPU confirmation host inventory. Includes raw generations. |
| qwen-base-gate-run.json | 560185 | 43f6ad3166d2d7919b8b47c6ba98d8476925c3a5214081690d27524d3fe94ad7 | no | Supplies the base tuning NLL and generations used to count unfinished answers. Includes raw generations. |
| lrcheck-qwen35-AE-lr5e-5-s0.json | 453985 | 35f7bd0a0fb5453ee4dcad642c8e8b0fb12f47ecc43ec5ed159fc8eb31807243 | no | Supplies the lower-rate Qwen NLL and safety score. Includes raw generations. |
