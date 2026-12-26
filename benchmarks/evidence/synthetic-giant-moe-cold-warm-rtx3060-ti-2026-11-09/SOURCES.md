# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| cold/journal.jsonl | 6216 | 5662b140ffa269241cdc03805e53e4f1ac97d063b5b8ecf7fe9c9675020708b7 | yes | Frozen run journal. Keeps original command paths and records eviction, memory, gradients, timing, I/O and reload. |
| cold/acceptance-verdict.json | 850 | ecd8ac6a696a3d1d2a6f349854942f7dbf0922c729cb0f2a211055a77e8ad83d | yes | Cold acceptance and cache residency and disk-read gates. |
| cold/nvidia-smi-samples.csv | 14647 | 0edbcd9ef677c35ff8602d351081d034527594162e1df7e7d7fa1a997988adda | yes | Sampled cold-run GPU memory maximum. |
| cold/environment.txt | 494 | 974b2a4e8a49e81d512a492e4bf2c31ab0be033f22317a3e4ba1a4ff41c16fea | yes | Cold-run GPU-reported total memory and zero swap. |
| warm/journal.jsonl | 6009 | 4a42f325d77ec6b0a047bca3aaed6103ef0c41b4281a169458b0d5bb826778ec | yes | Frozen run journal. Keeps original command paths and records timing, I/O, losses and reload. |
| warm/acceptance-verdict.json | 850 | e595b246cc42efc3d8bc91f2dc7e3ccfa2ac584b005262f6a17289dcd4dfe3e9 | yes | Warm acceptance and reload gate. |
| store/store-record.json | 914 | 9dd54ce561da95537f76e5557ade04b349689e2b5fdb8516c1817591cc2f508f | yes | Generator geometry and seed, store bytes, free-space requirement and resume count. |
| store/df-0-before-write.txt | 127 | a1c810c7fcde61b24b04351223e95e27517ac71856b1abfba57389e8ee256e01 | yes | Original measured free bytes before writing. |
| store/resume.log | 4818 | 5b71e28fa8ea330723c7533e66995b0091046daec032760bdf5a138061bc4869 | no | Raw writer log recording the completed file count and final byte total. |
| store/environment.txt | 18776 | fe7841f132bb809685495f75d487096d4970815321bd6fe3be4d3292572faa74 | no | Full diagnostics with host and device identifiers. Supplies CPU and driver details. |
| store/refusal-200gb.json | 687 | 8adfc4770fcf8ed239786e4be69031546a7063cf1db2cc95e2e961e8d1bba516 | yes | Simulated free-space refusal before writing. |
| store/first-failed-start.txt | 323 | 235be574437f3c573403cc48ca143f60a7c4f8347131cc547b2517bbebed2793 | no | First superseded start. Contains private infrastructure identifiers. |
| store/second-failed-start.txt | 248 | fff57ba073eb28706ec5bc150e1a88aea16c0effe056cc1b37669f6a33fb6261 | no | Second superseded start. Contains private conversation text. |
| store/soup.yaml | 836 | c513efd031b5697911ca46bdfe6669461831b8654ae6c84caa8e68d6fda12796 | yes | Hash-pinned run configuration. Keeps the historical label and records the adapter and batching settings. |
