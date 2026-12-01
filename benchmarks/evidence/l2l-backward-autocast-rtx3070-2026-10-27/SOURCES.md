# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| probe-3070/compare-ga1-ga2.txt | 1039 | 523bbccd5842ee234d87a3f6a01f0819b64a709b00e9c19498d97c73cc9c4e81 | yes | CUDA comparison of two GA runs. |
| probe-3070/compare-ga1-l2l-before.txt | 1356 | 4a2f0d6396b6fc774b2fa8412c016efb938612c45d55efdcfc95770b28b194f4 | yes | CUDA comparison of GA with layer-major before the intervention. |
| probe-3070/compare-ga1-l2l-after.txt | 1072 | f50cbc792c2cc4558606ed35c9881ecd2e3901c6a0c877fb19f8d7fd11b0de84 | yes | CUDA comparison of GA with layer-major after the intervention. |
| probe-3070/free.txt | 224 | e9b8830d087d0ae4dcf71e79285f37c8bb6037c5f8e332849b816a5c89e010f9 | yes | Visible host RAM. |
| probe-3070/nvidia-smi.txt | 1689 | ec38f22f7cd351d261e6049242e3490bc683588ff37dd34c2aa10ba74fcdb299 | yes | GPU, driver and CUDA version. |
| probe-3070/packages.txt | 1558 | 63bcc340e353348d636bd9f7347b97003989aca77469e4db36d8824b1432c052 | yes | Library versions. |
| campaign-3070/summary.json | 17766 | cb42fbe8d14fca25144db3e6ba0b7dd3af02a640a11bb86098483bb92a7f3087 | yes | Five-block repeat: throughput, loss error and noise-floor limits. |
| mps/soup-train/compare.txt | 2121 | 6e20ebe8a1a5e871f53013948b2ff379b267fafd03d1708d147f1fd5c5070de2 | yes | MPS soup train comparison before and after the fix. |
| mps/step-isolation-cpu.txt | 617 | 86bafd7d4791948e0b0753f51caf7821571b7a0ec9781bbf42e58de7077f09db | yes | CPU context control. |
| mps/step-isolation-mps.txt | 617 | 374e215bf6c22193f1e0022737d7d0861921515339c272810e3ec8f3b65cbdce | yes | MPS isolation control (maximum gradient differences). |
| red-green/tests-before-fix.txt | 634 | 33867a138a1dae72430f4ef6cf730784b25e7ec4b38f050195b267eeaf3fcd87 | yes | Context tests before the fix: 2 failed, 3 passed. |
| red-green/tests-after-fix.txt | 41 | 90aaedf1b5e0d7c4cb7b8264b5be9f6458479d78cb9f6edc128583c1310a7c67 | yes | Context tests after the fix. |
| campaign-3070/blocks.json | 259857 | f5b5ff7e378e426666487bb062279c8b4a222728ee44f0d369ce6f1f2a7e9bb9 | no | Per-block raw rows; summarised in campaign-3070/summary.json. |
| probe-3070/ga1/run.json | 598845 | 8b2600bce739997e9a1ae18a93a9641b22583550202e6f76a7bf60c20ace8590 | no | Per-update losses and gradient digests. The comparison receipts above supply the reported outcomes. |
| probe-3070/ga2/run.json | 598845 | 0e051c266e12e5e25c38265ca6c26229df72d2eb7bfc9d13bd37f7531609d30c | no | Per-update losses and gradient digests. The comparison receipts above supply the reported outcomes. |
| probe-3070/l2l-before/run.json | 598887 | 660ef0e1084f451c6bf218b381ac8bc611b38d080287edfaba5a24b6356d878e | no | Per-update losses and gradient digests. The comparison receipts above supply the reported outcomes. |
| probe-3070/l2l-after/run.json | 598882 | 9a55c554530e9936fba2d586f867bf45a823bf2460fa7afcfbe1816ea5e29d75 | no | Per-update losses and gradient digests. The comparison receipts above supply the reported outcomes. |
