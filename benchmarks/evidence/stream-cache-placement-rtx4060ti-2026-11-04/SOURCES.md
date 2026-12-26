# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| dense-report.md | 2417 | 2ece54181a8fa953dd1243a8d940ed96bc93f3ac689351f12550e186bcca9bc2 | yes | Supplies all dense results, timing pairs, the bootstrap interval and 179,904 exact comparisons. |
| synthetic/preflight.json | 383 | 8611607d33cf72b9cd56e2cfc8d0b5010a84202ea337fdb8ca3b29ffce9c19b4 | yes | Supplies GPU memory, the cgroup limit, CUDA and package versions. |
| synthetic/fixture.json | 492 | d4d692d7027afc4e6c8bc0d662e287bf345134ca57711d8fedda383677f73484 | yes | Supplies model parameter and layer counts and precision. |
| synthetic/history.json | 992 | 716834ff946e12454aa1d597543aba4bdfc22e25335eec4ebf46c02f2443b48c | yes | Supplies the cache selection, retained layer count and 1.754-second reuse correction. |
| synthetic/accuracy-ordinary.json | 750 | cda323b60c64a3d970894db18bfad19a787f29a1d2a3755d17ef1237fc9b287a | yes | Supplies pre-timing comparison counts and placement. |
| synthetic/accuracy-manual.json | 1526 | b3f322786ea5c92605f5195a2b01b8a655028637834ca0ef3585eaf1774560ec | yes | Supplies pre-timing comparison counts and placement. |
| synthetic/accuracy-joint.json | 2219 | 447450630f94fa2e2a3cd8e7e40aaa0db5365171d686117e62d6b7964b9c96fd | yes | Supplies pre-timing comparison counts and placement. |
| synthetic/timing-short-0-auto.json | 1757 | ac50a68829b0a3dd5ad4217d40c21d4e5ba3ac06d772d4733b693a94e0ce1efe | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-short-0-manual.json | 1386 | 66e2cfe1d5effa42cca01da2475f657b3f928da17e939ba3a84f5d3a5835529b | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-short-1-auto.json | 1758 | 1db5efe2cc754fc19f945c1ea36e1c7fc4fda5fc2aec43616f2774c64e8b686e | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-short-1-manual.json | 1388 | 75484f014dcfa1d62630c931fdd7f9c252624047ddb954229c6e77692973c61b | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-long-0-auto.json | 4337 | da370dfa25e3c571245a6329f2c6cc35aed6fc1cf03227f497ff221c9d96039c | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-long-0-manual.json | 3961 | 1ce25de4350f3d4fb7540b0d38cf6d193c645c4a9c7202d262105b8593c7d692 | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-long-1-auto.json | 4338 | 201d061cd62989697f6abf434a7a3c8e9904656eddfd556e4a22c91a4252b0c8 | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/timing-long-1-manual.json | 3966 | 7dd56370a76c9cac76ef390090230fa65a8f29d06e1aae555670770075e1e05b | yes | Supplies the per-run time and memory behind the medians. |
| synthetic/summary.json | 51685 | eb3a44eaf67af3987c42490989c5029bbcef1ff87d0dd74eae94974ba49e45a0 | no | Supplies medians and raw timing summaries. Diagnostic messages contain vendor paths. |
| synthetic/report.md | 3318 | ec13b29ff28c15580c2d37a44c88f109755940df13b4b9a03f0d13c9c13638a4 | no | Supplies the synthetic results, exactness count, correction and superseded pilot. Contains vendor names in prose. |
