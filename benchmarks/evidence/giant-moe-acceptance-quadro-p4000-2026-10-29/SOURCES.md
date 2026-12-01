# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| 2026-10-28/events.jsonl | 4250 | 7bf2e4215ada031c60f168d17fdde0f929fcaf78ee258dd794d5c2eee8d11e90 | yes | Completed pilot updates, allocator peaks, probe losses and exact reload. |
| 2026-10-28/failed-reload-trial-events.jsonl | 3732 | f8bcd33f4b93e3d74e55884ee53404b961ce8af792fd6a254ee044ee0fa4117f | yes | Original cache preparation time and bytes. |
| 2026-10-28/gpu.csv | 105 | 26e93a252f7ce07f0a5d8812a3b60170891f007f790a65355d097e8eb083311a | yes | GPU-reported memory and driver version. |
| 2026-10-28/lscpu.json | 5006 | 5f4cecef6d93ad4f909b19aa71019b291a727579f83c1398c8ef51141e7f4d8c | yes | CPU model. |
| 2026-10-28/cgroup-memory-max.txt | 13 | 885471d0371680d3d969c66c4e5cad3d6e2a8000354e827735469bd87e42332e | yes | Pilot container memory limit. |
| 2026-10-28/disks.txt | 277 | f199af2ebb0e5804e42d1bf3405d1a30f6a8e65650e3d57b1eb98b234432a4b2 | yes | NVMe model. |
| 2026-10-28/runtime.json | 170 | b2d6d66d76c8048fab53c59f7c8fb1e2a41bc956c02fb26c2ef6b6b485f5b92b | yes | Python and CUDA runtime versions. |
| 2026-10-28/pip-freeze.txt | 1485 | 589905e558917e30c445d360013c54a1a50d7ed92345128ab3bd2e996d85fd6e | yes | Training package versions. |
| 2026-10-28/uname.txt | 132 | 229fb89143cf7e7a82a81022d576329b61de752e5d085475a53de79af01373e9 | yes | Host kernel release. |
| 2026-10-29/events.jsonl | 12843 | c3565d1a6eea017ba8c23cde7e4ffa41ab028ffd368d356cbb43b330a72c27e5 | yes | Cache preparation, paired evaluation, updates, CUDA peaks and bitwise reload. |
| 2026-10-29/evaluation-summary.json | 604 | 576f58915b308ab6b86ed5ecbc2895cb2ce5f1dca08ea106c0fc940eb8d489ad | yes | Weighted NLL, perplexity and paired loss deltas. |
| 2026-10-29/ram-summary.json | 623 | c98195e4cc0a84fe1bb710a383ba1232ad278c92badcb016d04cf14626ba7982 | yes | Sample count, sampled maxima, cgroup limit, swap and OOM deltas. |
| 2026-10-29/ram-samples.jsonl.gz | 1106098 | 19339bb8809f924090cbcd4dec883772b9fdee0db392ee053a63ccaf8708eb6a | no | Raw RAM sampling archive exceeds 1 MiB. The RAM summary records the aggregates. |
| 2026-10-29/download.json | 152 | 81ced7520d957f29a31273197bbf2713decc4d0d398220155137adfb644f0825 | yes | Downloaded shard count and bytes. |
| 2026-10-29/disk-plan.json | 194 | f0ab2eee1b0fa065662891886f3c14cdb4c3d1e5de81234a2feb5ccf662d7293 | yes | Free bytes before download. |
| 2026-10-29/gpu.csv | 94 | 503b0a1ff4955b36c1981f4e8dde8ed8035ee5561acbb8ed89589cafbd225211 | yes | GPU-reported memory and driver version. |
| 2026-10-29/lscpu.json | 4254 | 725a4eb349dadf9f4e439bed8a8f8799b1e940448c32ec47921be5367e037e8d | yes | CPU model and reported CPU count. |
| 2026-10-29/pip-freeze.txt | 1395 | 4c641b6764e845f711863114f294f9d87b2e840a3048c450575686b80359c8d5 | yes | Training package versions. |
| 2026-10-29/evaluation-data.json | 9660 | 5bf15fd1b4296f0c89eb33ae8fb9c363816ab3d9832b0c5f17c84f9d5e800d19 | yes | Hash-pinned evaluation data. Records selected rows and dataset revision. |
| 2026-10-29/protocol.json | 3567 | 26837ce4241497f7fa6ba5c43fee2881952811bb4ebdc19ce438f470f9a0464c | no | Hash-pinned evaluation and training protocol with private billing and authorization prose. |
| b6-acceptance-20261029.md | 14576 | cbce617f2222efb2d8274e6f8b95657c7974f9419d0fcacf4306c53335525b58 | no | Historical summary for Python and kernel versions, filesystem and superseded starts. Contains private billing and internal labels in prose. |
