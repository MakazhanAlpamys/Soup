# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| summary.json | 27510 | c0feb9cbf40a977c3e9b609c76fe7ee93b453fb41f1c128d18b6b41117c82e5a | yes | Per-tensor statistics, measured and void counts, spread buckets and medians for follow-up selection. |
| selected-keys.json | 541169 | 252b27410a450e66652443c9e288e94ed118f16156924908ce8bc12d8cffa06c | yes | Frozen selection generated before collection. Supplies the checkpoint revisions, seed and selected counts. |
| deepseek-v3.box.json | 233 | 8c602c44e6ef9bf74031e2bd3b1f19a6ac494754755e3c3e5d36dda1997e264f | yes | Box stamp for the deepseek-v3 run. |
| deepseek-v3.log | 742 | 6d06b5469ac53c3608b1cdf1e9b47017853cfa8a21919e65aa9c6b4f9b6fda09 | no | Raw progress log. The measured counts are in the copied summary. |
| kimi-k2.box.json | 233 | 02163574861d30f2e73921ea32d63e4ac864baeef90514faa89bd567305c714b | yes | Box stamp for the kimi-k2 run. |
| kimi-k2.log | 602 | 654eb2f5be01043e43cbd06c06889d6e145f52549f188ea40e7caa115256dd6a | no | Raw progress log. The measured counts are in the copied summary. |
| mistral-7b.box.json | 233 | c617cf4609fa3915ad4dc90d8e1156ad9222e664a5fce3ac1c47e46479f0d854 | yes | Box stamp for the mistral-7b run. |
| mistral-7b.log | 207 | a531a6d15b52dfe3240636c0f5bf34c8b70dba90a34c2c81e7bf7e81cf9402ae | no | Raw progress log. The measured counts are in the copied summary. |
| qwen2.5-7b.box.json | 233 | af0a7a8aa646b3047f2fa232845a7652f9bf04a32673f70259cc15b93696462c | yes | Box stamp for the qwen2.5-7b run. |
| qwen2.5-7b.log | 187 | c969fb9d1fc7fede8a83cc3739d9d6aa5017dbefe2b6feb180264cdcc1b3e5c1 | no | Raw progress log. The measured counts are in the copied summary. |
| olmoe-1b-7b.box.json | 233 | 8757a7f9a660e71100fbe79397203ad7cd0a44f6b82f38c43f0542749d15b16d | yes | Box stamp for the olmoe-1b-7b run. |
| olmoe-1b-7b.log | 2888 | 334cad0a9831978e24a055b8bbbbb3fd768f89859a286d955cb4698ac9fc9f93 | no | Raw progress log. The measured counts are in the copied summary. |
| deepseek-v3.jsonl | 784549 | f62fd57e0db50b96b7345f85bbf258e9f4a850ef40bcebea2687bfcefe2a6ed0 | no | Per-tensor rows (over 1 MiB in total); summarised by summary.json. |
| kimi-k2.jsonl | 778934 | 1170b54544b264c779c926b55871b4472a59763f9fc96feadbed99e11bbe6e13 | no | Per-tensor rows (over 1 MiB in total); summarised by summary.json. |
| mistral-7b.jsonl | 205324 | 166014763ea50ab3a0527d78aa1c77f7f52049b4c1e9731f43df9a999f210c3c | no | Per-tensor rows (over 1 MiB in total); summarised by summary.json. |
| qwen2.5-7b.jsonl | 181026 | 92dfbcca39bc5a62b9a09c57d660917e53d52a67d1ff44900bb3194e9ee2592c | no | Per-tensor rows (over 1 MiB in total); summarised by summary.json. |
| olmoe-1b-7b.jsonl | 2859839 | ced911055f7501a4064d05b9c22e97007ccbf82f3fc2ea88d3f26b39d7b0796a | no | Raw tensor rows for the summary and the count of extreme error ratios. Exceeds 1 MiB on its own. |
| probe-e4-double-quant-prevalence.md | 18336 | fa7e0f5735e80828261fd12e4bd53036fb35b7114da4577425bbef1e681d8cbd | no | Hardware readback, sampling and selection rules, storage arithmetic and smoke-run context. Contains internal labels and approval history in prose. |
