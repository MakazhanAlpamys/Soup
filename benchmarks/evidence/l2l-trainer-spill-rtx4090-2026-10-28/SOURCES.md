# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| verdict.json | 17180 | 05a1bafe258a12e37e9305eeeda3d3af4d1c4ae5d3e2e03d2c91a763ad8c5c9d | yes | Hash-pinned final verdict. Supplies equality, cgroup, cleanup and overhead measurements. |
| compare.json | 3444 | 02ef68a1fa8fe4ff26257a6b1e7e8116c77c83f670082f2c28537041b2bc71ba | yes | Hash-pinned comparator receipt. Supplies the BF16 GA differences and tolerance limits. |
| protocol.json | 100631 | 8c8bb300ff4d5a11a40e37c84f0b5088cc7c66d3b2dc444bd8c2f08b5f74d39d | yes | Frozen measured protocol. Supplies child commands, fixture parameters and thresholds. |
| final-report.md | 10140 | f4150ed6cbd1e33c3e000d44ec416413b3eada9659b56ab30ffeb80ec125db6e | no | Supplies final hardware and runtime metadata. Contains private references and billing details. |
| initial-verdict.json | 8878 | 41bca8d83da3a46e6c687ccbf8ba766895b4f563478674858602bff9a11f1473 | yes | Hash-pinned initial verdict. Supplies the calibration OOM and unscored outcomes. |
| second-verdict.json | 17994 | 06a6581b35610731a7ea8ef968c511e53c029d63539d96041f877c13d7e7560f | yes | Hash-pinned second verdict. Supplies the earlier equality, RAM, timing and unscored cleanup. |
| diagnostic-report.md | 16169 | f9e56567e65dc635a53de7917846b24d4ee02065478f098a2c19f24cf2950885 | no | Supplies the initial losses, tensor counts and backward discrepancies. Contains vendor and billing details. |
| confirmation-summary.json | 1778 | 401aa93dce6b5604d671f11429057cff38e304a24c33c4a9ae9c94c34f37eb1c | yes | Hash-pinned diagnostic receipt. Supplies the three-step loss and gradient comparisons. |
| compact-causal-summary.json | 3418853 | 89f40572be6ac1167a85100ce6018d0da6cc3765010caa529172744612e424bc | no | Supplies per-tensor comparisons and matched tensor counts. Exceeds the 1 MiB folder cap. |
| aligned-comparator-confirmed.json | 1793 | 9b4ece10835e581ce40718a6bc56b0e7243d69061795411458b770cb6b5bcbc4 | yes | Supplies the independent matched-input confirmation and loss tolerance decision. |
