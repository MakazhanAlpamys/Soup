# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| h3-acceptance-20261029.md | 7328 | 7f0bac6ed83e06098a4c9c02271dd1b5744e0f4b66353d0b6a047cdf9392de40 | yes | Supplies throughput, speedup and efficiency, sharding counts and the aggregate exact reload result. |
| fp32-summary.json | 67254 | 9e852585b83f248386ea45389d8ce7cc9b0d44828e1eb90e9b620f742a70ce1a | yes | Campaign summary with per-arm throughput and first-pair rank 0 CUDA allocation and reservation bytes. |
| fp32-host-memory.txt | 210 | dadb39e124a21f19cbcf901dc44d2ecd1e9caba970e7cc4c46a037c7509a21da | yes | Supplies the total and allocated host memory. |
| fp32-nvidia-smi.txt | 26642 | de137fda6010bdd7073ad0594dd8f3dfd6d1d0c348ade4e666e92ca8f6ac5251 | yes | Frozen hardware capture. Supplies the board, driver and CUDA environment. |
| math-bf16-summary.json | 67324 | e6feb51f52168e4c22883814f2da79145ab96742364e79ff5baa2db9f95a7834 | yes | Campaign summary with per-arm throughput and first-pair rank 0 CUDA allocation and reservation bytes. |
| math-bf16-host-memory.txt | 211 | 328d8458f83c6b3787ffc225a558a47df58b5dcea9124a2316cb991609a36e87 | yes | Supplies the total and allocated host memory. |
| math-bf16-nvidia-smi.txt | 28054 | 22b5bdc6b8ea5596595f09737ae22df713cf67cf8ef5c03776459d30ca5758ca | yes | Frozen hardware capture. Supplies the board, driver and CUDA environment. |
| flash-bf16-summary.json | 67357 | d8f671234a0cebc00597891147537d330aea56140a2e17f91d9850e369d95376 | yes | Campaign summary with per-arm throughput and first-pair rank 0 CUDA allocation and reservation bytes. |
| flash-bf16-host-memory.txt | 211 | e2fdef8ee14b65768a6d439c9de2e40ecc124299f37c5a5dcf8142423fff2dd1 | yes | Supplies the total and allocated host memory. |
| flash-bf16-nvidia-smi.txt | 28056 | 91fe11d8d5e61653ba541cf64eed6ba4a0022d970d1c5862b56f59f330a1a565 | yes | Frozen hardware capture. Supplies the board, driver and CUDA environment. |
| h3-fsdp-followup-20261027.md | 14174 | 2f8e86ba0389d4ba789d4c5a2df43797e0e22e1582b721f221d2ffa6046d341c | no | Supplies the cohort setup, training settings and precision-specific result details. Contains billing details. |
| h3-bf16-result-20261027.md | 13034 | 4f149b0ba12d6c2764f82ac2ea4f3a648d4472a676fcb12fafe4b4d864d7ec27 | no | Supplies the cohort setup, training settings and precision-specific result details. Contains billing details. |
| h3-flash-bf16-result-20261027.md | 14842 | d48ff42e930adbc2e2d7f475d7bac316c13a46d0ea8e858957d79c09c1309204 | no | Supplies the cohort setup, training settings and precision-specific result details. Contains billing details. |
| h3-fsdp-lora-20261026.md | 28818 | 5627a30ce7e8d0a4a8354949dfabbc429c07e627d63b3eb6ec2fff8be76988ff | no | Documents the short pilot that was excluded from scaling. Contains private links and billing details. |
