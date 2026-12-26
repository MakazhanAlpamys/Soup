# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| initial-diagnosis.json | 41006 | f982f4f3e7baee054ce0265bc02926e4a35b1c536a1f60fcf053f25424afa39f | yes | Supplies pinned FP32 equality and the initial BF16 control. |
| diagnosis.json | 74212 | 743dda7bdfc9d7573c4d0d06673465c4d30e428277dd256a8f64a906c5eeb8a3 | yes | Supplies the FP32 comparisons, BF16 tolerance counts and SDPA replay. |
| environment.json | 420 | e76e226f6b0e0838bdc2696f4ea3f6102571bde542ada42e9a661fac30ba2bba | yes | Supplies container and runtime metadata. |
| lscpu.txt | 3315 | 8f5be964d2a1875ae9d3608106679cfa79220aa3975a17bbdeef258eb05597f2 | yes | Supplies the host CPU. |
| kernel-study.md | 24060 | 76ce38ffd71b4f8378863cd3d86db0e5aadbef775456ff4479a8be2543ec7286 | no | Supplies the session image and replay context. Contains vendor and billing details. |
