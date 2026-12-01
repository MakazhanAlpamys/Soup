# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| rtx3070/summary.json | 27734 | 5994ac2670914c6451f9939cdeaf222914e2ad39f7cc4bfe0c118504244cff84 | yes | Frozen campaign output. Supplies kept blocks, allocation boundaries, throughput, intervals, memory and matched-batch loss. |
| rtx3090-epyc7532/summary.json | 37580 | 05bda840636e8ecaef3ee408a28ec085bae9d22a531be119861dbac08be9de55 | yes | Frozen campaign output. Supplies kept blocks, allocation boundaries, throughput, intervals, memory and matched-batch loss. |
| rtx3090-epyc7452/summary.json | 27924 | 17ca53527ef6cab6f19a37ed45bb240ac76801ea13fd2914ad152c5371c1f76a | yes | Frozen campaign output. Supplies kept blocks, allocation boundaries, throughput, intervals, memory and matched-batch loss. |
| rtx5070ti/summary.json | 40041 | 24958b48f5777468105887fc95bfa8c9c4d03a1459c5dad4ebc9e34bf05b3819 | yes | Frozen campaign output. Supplies kept blocks, allocation boundaries, throughput, intervals, memory and matched-batch loss. |
| rtx3070/nvidia-smi.txt | 1689 | fd5d941123918e22eab50eabf2708bf12a19a7837bef1fc3ccb444719bead6b9 | yes | Frozen hardware capture. Supplies the GPU and driver. |
| rtx3070/lscpu.txt | 3426 | 4013a46700323ae050506244dae65ee1b8fee17a5ea876c30932e919074d6b0f | yes | Supplies the CPU model. |
| rtx3090-epyc7532/nvidia-smi.txt | 1689 | 065ffdde4222f54acb2b1b997f33a51ba6b904bb2758168814ec2838094436fe | yes | Frozen hardware capture. Supplies the GPU and driver. |
| rtx3090-epyc7532/lscpu.txt | 3613 | 55cc56da2a4253e6e04a0abfcf020f2a7b54a083c441c96c4c864f72f94d55d4 | yes | Supplies the CPU model. |
| rtx3090-epyc7452/nvidia-smi.txt | 1689 | 41f7cd63b22830ae5b7308b42cbf8ef18b046ca2fd5d238e000828f6c6021c78 | yes | Frozen hardware capture. Supplies the GPU and driver. |
| rtx3090-epyc7452/lscpu.txt | 3634 | e4ace58ebcfbcd915dd23e11f106e2ec1ac7190d5df03175c9c46384ad15ceec | yes | Supplies the CPU model. |
| rtx5070ti/nvidia-smi.txt | 1689 | 07c314ef5af49cc822b200ccd2d2255b105c01627a23e8a12f2fb4f400e457df | yes | Frozen hardware capture. Supplies the GPU and driver. |
| rtx5070ti/lscpu.txt | 3661 | f85d5909868ef7fb4978104bed41d0a7bb6b204679c99ec7018d037979cd7ba7 | yes | Supplies the CPU model. |
| rtx5070ti/free.txt | 269 | 3e6444cbcfa089cd793732d0466e317310636fadc8afac6cd2695f3299a327aa | yes | Supplies the RTX 5070 Ti host memory. |
| rtx5070ti/packages.txt | 1555 | 8bb759a28dce898634cb45c4405be46892ec29c7ffc2211219de0dfd386de77d | yes | Supplies the measured package versions. |
| rtx3070/blocks.json | 938391 | 4235fff74083a28176944792da0bc4e5ebec9357969681b3d1bf763d8a1bcb47 | no | Raw block records. Supports the reported admission and arm accounting. |
| rtx3090-epyc7532/blocks.json | 1775345 | 4fbc697e0d9623ef0adc2b56c829da8be3f1fe77965172684bc32b40a973f033 | no | Raw block records above 1 MiB. Supports the reported admission and arm accounting. |
| rtx3090-epyc7452/blocks.json | 1063403 | 5e6394247051b2d3bc234acec5e01793c41dbf17ee19970919ce1387355ef36f | no | Raw block records above 1 MiB. Supports the reported admission and arm accounting. |
| rtx5070ti/blocks.json | 1316660 | 2d9a82b7e9f21eac3bfab11cba1f09b62913f57d94c30d48d65f5e49e81cb784 | no | Raw block records above 1 MiB. Supports the reported admission and arm accounting. |
| streamed-ga.yaml | 791 | c2f26d096a9b473f72cbed157ff20eee5cb26f411eaa757831cacb63a39fa78b | no | Supplies the ordinary streamed recipe. Contains internal labels in comments. |
| streamed-layer-major.yaml | 714 | 8b72c5c2cfbbb636135b02c0cab5e727a23713ee86bd727b88fd7f3d524f24e8 | no | Supplies the layer-major recipe. Contains internal labels in comments. |
| resident-accumulation.yaml | 867 | a324674a8af97a535e0c80413dc41bbfb34b6f1749dfa517e331c95ef9b76195 | no | Supplies the resident matched-batch recipe. Contains internal labels in comments. |
| october-28-report.md | 19077 | 62bc0cedb2933090f538ff80a8ddf7ff2bcfc01888b6ed3411ad9223f78ea88f | no | Supplies cohort setup including cgroup limits, results and overlay limitations. Contains vendor, billing and internal campaign details. |
| october-29-report.md | 7124 | 311b7b9efb04e936e21733050f7dd9f90afa9e627309d4b565169a1869d3ce04 | no | Supplies 5070 Ti results and seven-block admission shortfall. Contains vendor, billing and internal campaign details. |
