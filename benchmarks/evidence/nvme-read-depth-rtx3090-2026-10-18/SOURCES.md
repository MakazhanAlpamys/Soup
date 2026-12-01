# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| timed-arms.csv | 10493 | edf5cf504bfc8d07b1d21d4678f8606047fcad85f2d36396a0e718e3fa8df5fc | yes | Hash-pinned in the evidence manifest. Timed measurements for all table rows, including rates, step times, losses and I/O counters. |
| c2-diag-primitive-e1-campaign.json | 77287 | 36f7be9009a978d1a5580501fb21149de9993f74c93b2d447f5c80488eebb881 | yes | Hash-pinned in the evidence manifest. Read arm order, validity, range settings, block counts and rate ratios. |
| c2-diag-step-e3-campaign.json | 110038 | c767d610c6765646f2b29d2e7dae574e54b1643b28eeb10a6dfda4a961a32fd6 | yes | Hash-pinned in the evidence manifest. Step medians and means, peak VRAM, staging bytes, block counts and effect decision. |
| inventory.json | 7315 | 47fc0347a3298b38a9a28a053d30bf921f54e575eb37c8ee4c012fad4becd584 | yes | Hash-pinned in the evidence manifest. Linux kernel, Python, glibc, RAM, GPU, driver, NVMe and mount data. |
| c2-admission-e2.json | 3169 | 5cc2fae7fa89b983cdc0a911ab3e79aa8df69fb27d4eea6ce15c6eaa5a06a07a | yes | Hash-pinned in the evidence manifest. PyTorch and CUDA build, direct-I/O mapping, fixture bytes, pinned arenas and span counts. |
| final-metadata-summary.json | 602 | 66cfb9d8497e28787d7d180b7c89d790743e8ea64b30972e25d4b0fd30e50104 | yes | Hash-pinned in the evidence manifest. Final logical and allocated cache bytes. |
| commands.sh | 2503 | 249828f96b0791177f73a6aa640b5ecf21426766c719378864b0b07781062d1a | yes | Hash-pinned in the evidence manifest. Numerical settings for fixture generation and the model, plus the discarded step sequence counts. |
| sensor-diagnostic-command.txt | 3192 | c1f04fb71ce45c2aac269b854a473f23512bd789b6e5428476a56b1b52abf4d9 | no | Hash-pinned in the evidence manifest. Admission command, idle sample duration and subprocess settings. |
| prequiet-e3-command.txt | 964 | 62d7a280ce7e0455c68ba5507b68ff488c81fb52fc585cac69844fe76db1014e | no | Hash-pinned in the evidence manifest. Twelve five-second idle checks and the cache metadata comparison. |
| c2-prequiet-e3.json | 13740 | 8665973e3c248c50b7f10dc920c18c603ff2932b4a586bf3fc5b24754ea37d9f | yes | Hash-pinned in the evidence manifest. Final retry window measurements and cache metadata check. |
| c2-sensor-manual-e1.json | 257 | cec975d4cc72fdcf64507545db8e78183a4c1e3c2e572d2036c2a894f93e6705 | yes | Hash-pinned in the evidence manifest. First strict admission failure and measured read and write rates. |
| c2-diag-step-e1-error.json | 139 | 4a970240cfbcb74fff56919e41fa6c0e1ba042ffdcc6beea8bf2ef54791c9f60 | yes | Hash-pinned in the evidence manifest. First discarded step sequence error and empty timed results. |
| c2-final-tests-e3.log | 179 | 2d4d863593940ae9f9ae70dd909479b17041bcc82d97b25028a69c61354b8490 | yes | Hash-pinned in the evidence manifest. Short focused-validation receipt recording 73 passes. |
| full-suite-summary.json | 1379 | f3d03060eecef74cc85d7db82882c095112fb7762dd98307ec2cc0adff01c8de | yes | Windows full-suite attempt status and partial counts. |
| c2-environment-e2.json | 26639 | 462f28a73b3d1bef86371243f24d1a16be281dbfc677f04639226e45397a7900 | no | Linux CPU and package versions. Captures private source references. |
| frozen-linux-protocol-used.md | 14671 | c305917f9bceb45eb8ae44b65c0bc54ea78e9048b6bf77bb91695ef0836ef91f | no | Strict idle and physical-read thresholds, RAM floor, effect rules and VRAM allowance. Contains private operational and billing details. |
| frozen-diagnostic-protocol.md | 2682 | 7f4820bf6a0be25b67272677fd5946287b20c35d063a336bcb65c2216aaf504b | no | Read diagnostic write caps and effect rules. Contains private operational and billing details. |
| frozen-diagnostic-step-e3-protocol.md | 4782 | 6e9de255f9bbbbf3c0aa4124a8d82a2ead97bef8201936f037e473c91cbc778b | no | Final step retry rules and the discarded child count and read total. Contains private operational and billing details. |
| c2-gpu-correctness.log | 1889 | fc792b53901bb2e52e86129a77fd240366db31da1baa881415c1e13c2008737d | no | Expanded validation counts and failure details. Raw test log. |
| c2-evidence-final.tar.gz | 175874 | 193737baea14e2cf4279934860d73ddf9676d4733f54c9a5e4e5b26f16367468 | no | Raw archive containing the per-arm clocks, submitted byte totals, settings and discarded step records. |
| c2-full-suite.log.gz | 4237 | 6393f45726523ca43a0de81f72363bc76dacb64134f89f25df97f5bdf582044e | no | Earlier Linux full-suite attempt. Raw compressed test log. |
| environment.json | 664 | df43a069a73c2031467d6f236e19359006cbde48f394cc18a78664366816cdc1 | no | Windows build and software versions. Contains a private local source path. |
| cpu-correctness.json | 6997 | 89070ab1404901578e05c298dbe5d7af014d6fb7e56767f4682d184e6524a8bf | no | Windows full-span checks and pending-range maxima. Contains a private local source path. |
| c2-results-20261018.md | 12036 | 4e5ee345637112b15f695622fe3e0ead32a81c924fc3e37c8afa5f5d296e6e28 | no | Measurement date, tabulated precision, synthetic model setup, restart figures and validation totals. Contains private operational and billing details. |
| c2-resume-20261018.md | 9923 | f1c214eafe2efe492537940a9030c7380295015ef6be212a4f69c68b6337cf1c | no | Earlier host outcomes and two discarded read sequences. Contains private operational and billing details. |
| c2-per-drive-depth-20261018.md | 13016 | ce41ff71d577c452b699f71bb1daeb513f490f369ac67fc5d5e820b8603527fd | no | Windows full-span check totals, queue limits and environment context. Contains private workflow and source details. |
