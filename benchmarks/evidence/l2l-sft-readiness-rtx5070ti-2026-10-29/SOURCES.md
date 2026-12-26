# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| campaign-summary.json | 35829 | 0d39dfa8ce4a36b7127e74ec9200634b279f068777999fd6f8312d8e2479f71d | yes | Supplies paired throughput, memory, load counts, loss curves and the timing interval. |
| campaign-blocks.json | 672238 | a28a7fbf22839120c19af1d1280f60d0c35e0fe2ea50a1e25f8f3ff39e0e8415 | yes | Frozen per-arm metrics with original run labels. Supplies all 52 arms and the foreign-read counters for the excluded blocks. |
| pilot-summary.json | 20938 | 9cc72208dc431ff2f1a61bd477021871bde4c45efa959f23a4df8ac3fb9435c8 | yes | Supplies the earlier seven-block campaign. |
| free.txt | 269 | 3e6444cbcfa089cd793732d0466e317310636fadc8afac6cd2695f3299a327aa | yes | Supplies the timing host and package readback. |
| lscpu.txt | 3661 | f85d5909868ef7fb4978104bed41d0a7bb6b204679c99ec7018d037979cd7ba7 | yes | Supplies the timing host and package readback. |
| nvidia-smi.txt | 1689 | 07c314ef5af49cc822b200ccd2d2255b105c01627a23e8a12f2fb4f400e457df | yes | Frozen device readback. Supplies the driver, VRAM and reported CUDA version. The PCI address is part of the captured output. |
| packages.txt | 1555 | 8bb759a28dce898634cb45c4405be46892ec29c7ffc2211219de0dfd386de77d | yes | Supplies the timing host and package readback. |
| mixed-8gb-seed5.md | 5426 | 786d23766aa7a7a6801c6df4fb6810a17b4e80ee00461169986fc0166ac6c2cc | yes | Supplies mixed-length gate results and run setup. |
| mixed-8gb-seed6.md | 5425 | 67926be15ddc719909bedd552fb61a14e1c96e9e9b747ffab685a81b8e56d8ec | yes | Supplies mixed-length gate results and run setup. |
| mixed-8gb-seed7.md | 5432 | de5f37623103a9be90c38d2752d975da6de2f3912b4b2e9dfe536492b5bd578e | yes | Supplies mixed-length gate results and run setup. |
| mixed-24gb-seed5.md | 5433 | 600cadb69a0c698592c8c7e745549d9e2298d5bdcaf9dcdaf773d501294c6c54 | yes | Supplies mixed-length gate results and run setup. |
| mixed-8gb-host.txt | 310 | 28ea3a4a3e24fcd26cb04e787dcc92f3065c2d30271b82192b6492bec52fc121 | yes | Supplies the mixed-length host and memory limit. |
| mixed-24gb-host.txt | 312 | 7926d8368c8b509014cc01f31afd262eb4e84845b615f864a143bfcfa0463c36 | yes | Supplies the mixed-length host and memory limit. |
| cpu-baseline.md | 4809 | c145a496470126a9592030e9cd383f378f054e599b1bd2956fa67099a41a8f81 | no | Supplies the earlier CPU test counts. Contains private source references and internal labels in prose. |
| readiness-study.md | 7124 | 311b7b9efb04e936e21733050f7dd9f90afa9e627309d4b565169a1869d3ce04 | no | Supplies the campaign setup, validity rules and RAM refusal context. Contains vendor and billing details. |
