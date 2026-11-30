# Evidence sources

| File | Source path | Source commit | Size (bytes) | SHA-256 | Copied | Notes |
| --- | --- | --- | ---: | --- | --- | --- |
| run1.json | benchmarks/results/l2l-synth70b-ticket05/run1.json | 96df4325d422397384d21bb21d492843c67fb84e | 3211 | 580e263287d64414ddb41ad907e6b0893c2280bc3debd2cc896efde723725436 | yes | Supplies single-run throughput, memory and I/O counters. |
| campaign-blocks.json | benchmarks/results/l2l-synth70b-ticket05-f1/results/campaign/blocks.json | 96df4325d422397384d21bb21d492843c67fb84e | 127354 | f84fa15e2d8a1e5266111ec5fa97cfa914e1cda049d83188523788d06c088558 | yes | Frozen per-arm metrics with original run labels. Supplies all 20 metric records and their validity sensors. |
| campaign-summary.json | benchmarks/results/l2l-synth70b-ticket05-f1/results/campaign/summary.json | 96df4325d422397384d21bb21d492843c67fb84e | 2516 | 0be0348ccb21dd36527bfae1e17de2804016bb99b96e3c1b22b9d05ad0b47fe6 | yes | Supplies the matched-arm throughput interval. |
| single-free.txt | benchmarks/results/l2l-synth70b-ticket05/free.txt | 96df4325d422397384d21bb21d492843c67fb84e | 267 | c15aff7dc097c8370d9e54f424759e8ec31ec7968750457fb3356fdf9d42ae6b | yes | Supplies the single-run hardware readback. |
| campaign-free.txt | benchmarks/results/l2l-synth70b-ticket05-f1/results/free.txt | 96df4325d422397384d21bb21d492843c67fb84e | 221 | 073298e6d11962dfb12ff10319e97985fa9b2a5cc06eb5382c2b0cc7756bede2 | yes | Supplies the campaign hardware readback. |
| single-nvidia-smi.txt | benchmarks/results/l2l-synth70b-ticket05/nvidia-smi.txt | 96df4325d422397384d21bb21d492843c67fb84e | 1689 | 82fc4f646c39cb9f9a686b63e5c1b807ad8b5c05e29a514b526c094ce57ae05a | yes | Supplies the single-run hardware readback. |
| campaign-nvidia-smi.txt | benchmarks/results/l2l-synth70b-ticket05-f1/results/nvidia-smi.txt | 96df4325d422397384d21bb21d492843c67fb84e | 1689 | 4f1060aa786e16cc70aea4dfe0a33f334313b60ee67117c67d8c6abf5578733d | yes | Supplies the campaign hardware readback. |
| packages.txt | benchmarks/results/l2l-synth70b-ticket05-f1/results/packages.txt | 96df4325d422397384d21bb21d492843c67fb84e | 1558 | 63bcc340e353348d636bd9f7347b97003989aca77469e4db36d8824b1432c052 | yes | Supplies package versions. |
| campaign-plan.json | benchmarks/results/l2l-synth70b-ticket05-f1/results/plan.json | 96df4325d422397384d21bb21d492843c67fb84e | 494 | 82a2296b5d2d3a8fe56f247144628b3f0f60af71fae323acddb0926c64050df7 | yes | Supplies the synthetic fixture shape. |
| synthetic-study.md | benchmarks/probe-vast-l2l-synth70b-a5-ticket05.md | 96df4325d422397384d21bb21d492843c67fb84e | 12391 | 9673da32ef189725a14dc27edbef29e5bc8653020bec154ec0b2d286a89d9b5d | no | Supplies the fixture setup and ordinary GA fit limitation. Contains billing details. |
