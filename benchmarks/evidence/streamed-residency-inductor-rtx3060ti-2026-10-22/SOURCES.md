# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| f-resident-independent-timing-review.json | 10050 | 66798af0a68288e8666b010400a5af6cdc0e56d01687341e9ca5c4208fad5895 | yes | Supplies eager step pairs, interval, allocator peaks and trajectory checks. |
| f-accuracy-independent-replay.json | 233142 | 86b28d04633d4991f69a8db3e02c1639512670201780966aa25ce5caf7251957 | yes | Supplies eager and compiled training and semantic tensor comparisons. |
| g-native-14-independent-review.json | 6693 | 19050f8ff12198a62a8466ce86c4f57ba651a98a12f325def46cd211f5b5cce8 | yes | Supplies the recovered 14B native updates, finite and changed tensor counts and memory peaks. |
| 8b-capacity-preflight.json | 163 | a1b4c8c173b704bf11498b81dfc800410ded6d3bbeb5a2b5b3472fe43e1bbb31 | yes | Supplies the 8B available-RAM floor. |
| 14b-capacity-preflight.json | 163 | 741103ee5e085b0b7ff7beaa7168ea82c6b00158e13b8987c2dc765af4b0865e | yes | Supplies the 14B available-RAM floor. |
| environment.json | 20028 | 430ea6ce371db339cfe347a2410754fcc1114dc601d5877ce635dcdf774f5eb0 | yes | Frozen executed environment. Supplies GPU memory, the driver, CUDA and the runtime stack. |
| network-preflight.json | 374 | 2014a70228f188a7558ae76649904767d53c285ffa02927a9a2178d52b4f76c7 | yes | Supplies the standalone transfer rate and required minimum. |
| results.json | 265236 | e8405c631c5b926fe01c9b4713ee4e86adecd41d7fc35d9a699c73b1f4bdd9ca | no | Supplies the 32B admission figures and the 14B archive recovery. Contains spending details. |
| RESULTS.md | 14081 | dae3b9b4e6392c5f1f1a597d759c512ea369ca256b7a27e71e4ad7cd17803cd5 | no | Supplies printed interval and capacity values, compiler comparisons and the 24B staging outcome. Contains cost details. |
| protocol.json | 7514 | 703be4abc13c1617512a4f65b74609f2ec5dac3c5196eb8c70e878a0a9af2c5d | no | Supplies the pinned models, memory cap, reserve and compiler settings. Contains cost details. |
| stream8-compile-20261022-results.json | 3194 | bdd2e6a8722f5a66001ce06f81cc7e65093dafebe4329dee238897add219f8b4 | no | Connects the transfer-rate receipt to the physical RTX 3050 preflight. Contains budget details. |
