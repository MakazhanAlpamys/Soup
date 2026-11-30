# Evidence sources

| File | Source path | Source commit | Size (bytes) | SHA-256 | Copied | Notes |
| --- | --- | --- | ---: | --- | --- | --- |
| initial-diagnosis.json | benchmarks/results/l2l-pref-diagnose-a6-vast-rtx3060/diagnosis.json | 96df4325d422397384d21bb21d492843c67fb84e | 41006 | f982f4f3e7baee054ce0265bc02926e4a35b1c536a1f60fcf053f25424afa39f | yes | Supplies pinned FP32 equality and the initial BF16 control. |
| diagnosis.json | benchmarks/results/l2l-pref-diagnose-a6-vast-rtx3060-run2/diagnosis.json | 96df4325d422397384d21bb21d492843c67fb84e | 74212 | 743dda7bdfc9d7573c4d0d06673465c4d30e428277dd256a8f64a906c5eeb8a3 | yes | Supplies the FP32 comparisons, BF16 tolerance counts and SDPA replay. |
| environment.json | benchmarks/results/l2l-pref-diagnose-a6-vast-rtx3060-run2/environment.json | 96df4325d422397384d21bb21d492843c67fb84e | 420 | e76e226f6b0e0838bdc2696f4ea3f6102571bde542ada42e9a661fac30ba2bba | yes | Supplies container and runtime metadata. |
| lscpu.txt | benchmarks/results/l2l-pref-diagnose-a6-vast-rtx3060-run2/lscpu.txt | 96df4325d422397384d21bb21d492843c67fb84e | 3315 | 8f5be964d2a1875ae9d3608106679cfa79220aa3975a17bbdeef258eb05597f2 | yes | Supplies the host CPU. |
| kernel-study.md | benchmarks/probe-vast-l2l-dpo-sdpa-kernel-a6-ticket08.md | 96df4325d422397384d21bb21d492843c67fb84e | 24060 | 76ce38ffd71b4f8378863cd3d86db0e5aadbef775456ff4479a8be2543ec7286 | no | Supplies the session image and replay context. Contains vendor and billing details. |
