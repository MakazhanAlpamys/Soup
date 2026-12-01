# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| phase_profile_sync_mbr.json | 9702 | 73725e90e4520fcc7e4c99cafa2090cf36b18beb60a43483e324810e5488a38a | yes | Supplies phase times and coverage, with instrumented and uninstrumented gradient digests. |
| timing-gate.json | 77247 | bab4bb20fa00d23e746b4f517dc94da90321f4dae540b6d0c66dc26ea73b1525 | no | Supplies the paired timing result, valid runs, sensor checks, and gradient digests. Contains a cloud-provider label. |
| host_environment.txt | 3645 | 36db673a8ea01de3dea92d52f9d164224dc29d2bf184600d697bc23f17e740e2 | no | Supplies host RAM, CPU, kernel, GPU, driver, and library versions. Contains an internal workflow reference in its model-preparation note. |
| timing-rule.md | 4121 | 254a072d6c1b4ce4ecc72ea661e2493b385dda39e1f849d4abbe368ee7b06e2e | no | Supplies the paired test, effect threshold, and required validity checks. Contains a cloud-provider name in prose. |
