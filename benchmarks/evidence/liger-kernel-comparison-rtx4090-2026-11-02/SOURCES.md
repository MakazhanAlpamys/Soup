# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| stage_p_series.json | 75684 | 9a5d79c09bdb75f55eae6e6de2b986dcd79a875b9c729d5a37b175a0ce64416d | yes | Hash-pinned in the timing archive manifest. Supplies throughput, intervals, CUDA peaks and run controls. |
| u2_reaudit.json | 3633 | d117b0e7f609853a7a10d835b9b2ed058516151c4d71d65892d4496cb2225864 | yes | Frozen correction receipt. Supplies the verified adapter tensor counts. |
| first-baseline-run.json | 14358 | ad1133020927f1b367e6aad553ff55b01917d532ea8687342c29b95941ffddbb | yes | Hash-pinned in the timing archive manifest. Supplies runtime and token accounting. |
| box_files_preflight.txt | 261 | 51cb282385e1adad0bf4b914bf5b8de5ee386b8693ddf7ffa15e880d90d444c9 | yes | Hash-pinned in the timing archive manifest. Supplies GPU memory and driver readback. |
| perf_workload_receipt.json | 19438 | c1f26821a6ef86e92766ede752731e8410d65cd95c4676fdfe87eb3aa82aa337 | yes | Frozen workload receipt. Supplies the row count and token length range. |
| perf_baseline.json | 1113 | 8f86c3efdf3426c42a8bd616f6d3b5010edf0f5a69b2e5c4503b96fd91fde462 | yes | Hash-pinned in the workload receipt. Supplies the baseline training settings. |
| perf_liger_ce.json | 1112 | 5acf314acea996c55843d6ba981d66705a4d28393f30ae17f934191ee0b7f48e | yes | Hash-pinned in the workload receipt. Supplies the candidate training settings. |
| model_candidate_metadata.json | 2738 | 45da61b7339b628f1d90de15600d5061eb5678de03bcba8db0f9810d719f9394 | yes | Supplies the pinned model revision. |
| runtime_candidate.lock | 213437 | 0e80dd640e7ef177841acb29b932864aa6d3a63aff54a081d6724eb9e54c0d31 | no | Package pins. Contains private local conversation paths. |
| REPORT.md | 8853 | 58d05717467389df893343f7c53ca5d2281c74746d5bdebec54f3dfec2b92f17 | no | Study date, update check and failed attempts. Contains billing details. |
