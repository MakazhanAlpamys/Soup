# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| moonlight/journal.jsonl | 5957 | 1f14ed90f2c8e51b05c0c66e5342610197dbdcab25f6a8e18dc60bbe8ce8c5c1 | yes | Frozen run journal. Keeps original command paths and records update metrics, allocator peaks, fetches, phase timings and the reload digest. |
| moonlight/acceptance-verdict.json | 640 | 6a0704462c72f41dbc0a9817bc4c95f67b36ec01460da98126965703a930bb13 | yes | Adapter judge and run acceptance, including gradient and movement thresholds. |
| moonlight/download.json | 73 | 3214a94b5923ecc5b5f6096bd777b62c90542c073955f33eaab9b30792f0e30f | yes | Download time. |
| moonlight/nvidia-smi-samples.csv | 11604 | c82f7d4eefaebce2c4f15f23fb619610250d291691e5dd45db7b252b158dd83c | yes | Sampled GPU memory maximum. |
| moonlight/du.txt | 54 | 9547925f248f970c27c9a1b207a77be6b7015e6750a7a361c72364a8c4a5be86 | no | Source and cache byte counts with internal host paths. The same counts appear in the run journal. |
| moonlight/run.log | 2914 | 1e6bc30d93efac36f172e967ac44eb5baaebb1d76e2323e06d86d20b8ddc2687 | no | Raw console log. The run journal preserves the measured preparation and training values. |
| moonlight/environment.txt | 19065 | 4f0c7030378399d374e8fb266a98ae260c7322fd182e941568bd4e105b9123f1 | no | Full diagnostics with host and device identifiers. Supplies the CPU model and driver version. |
| moonlight/soup.yaml | 764 | 1c9cd1d5fcd4c75345c57a5b1f67bbf65c298b8f08d44d5d443f9e2ebf3c845d | yes | Hash-pinned run configuration. Keeps historical labels and records the adapter and batching settings. |
| qwen/qwen35_plan.json | 3997 | 66ad00a7b7b187f66ddca6904894e5aad1e4a94b562bfb7d0e4a6964b6b39cae | yes | Pinned checkpoint and exact byte totals for both header layouts. |
| qwen/qwen35_tier.out | 1062 | d0133bce90e8ac800790070e291f7b41b577c6a7c6f7156bd8e06a5aca53ea49 | yes | Tier choices, RAM ceiling and estimates for both layouts. |
| qwen/b5-qwen35-report2-20261109.md | 11778 | 5fa7090f0fa4f9d45f688a0418e236432be2017fc8d587734266ac7d1159e71b | no | CPU-only host and software versions for the planner. Contains internal and billing prose. |
