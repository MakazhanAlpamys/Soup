# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| part-b-run3-verification.json | 2873 | 472bb36a3f0e2fb9be870d268d0fafaf3545ab4488bbf6cc0af3cd683529093f | yes | Archive audit: 36 audited artifacts, engine array shapes and bitwise repeats. |
| part-b-run3-artifacts.json | 5951 | 8d67a679bf8b7609b3a67d2de168d3c22788015144ff5cc59fa005af69b26d79 | yes | Artifact sizes and hashes. |
| part-b-run3-reference-freeze.txt | 773 | 6c3611c42ed867cc47b645338e53847b31a3284df4c1500468179aece70945b1 | yes | Hash-pinned in the artifact inventory. Supplies reference package versions and preserves the captured local install path. |
| part-b-run3-converter-freeze.txt | 547 | fb47abb22c140d221c7bc464174335cf1fb3ec28f4411cac277e1b90ca04bd39 | yes | Hash-pinned in the artifact inventory. Supplies converter package versions and preserves the captured local install path. |
| part-b-real-model-run3.json | 33492 | 2c0a35dfc39da67b387fea8bff434bdc36a7b4e1a487d1a9355cfd34a6a14d07 | no | Source of the r, f, t and s_ref values; free-text box and host fields carry a hosting vendor name and hostnames. |
| part-b-run3-protocol.json | 2840 | 4cc18d98c43a7efb204a6fe6c5840ff711d71ec6a847cb1116cb98a3034a90ae | no | Preregistered rule; also carries budget and price figures. |
| part-b-real-model-run1.json | 32375 | 0f12e016e05342081b07c94c4b4d586b6713dd670b95c6368e0c821195238f5e | no | Earlier BF16 capture that failed base parity. Contains cloud vendor names in free text. |
| part-b-real-model-run2.json | 32407 | d3a51a79fb2be0a3bf9f21fda5ef0ba7e56c670c45d151e0d0fd76be9116db66 | no | Earlier FP32 capture with incomplete repeat controls. Contains cloud vendor names in free text. |
| scope-moe-serving.md | 4183 | 5c897a00462312c58c578acbc0040cc815e9115532e8addd7eb7f1565d34e996 | no | Design target, serving decision and target paths. Contains internal labels in prose. |
| scope-moe-serving-evidence.md | 25113 | 2b10df2c906da8872ceb2aa5cefcfd638347043a1252bf1bf36aa55c14d53a84 | no | Full-precision transport metrics, resident-weight arithmetic, target hardware and engine screening. Contains internal labels in prose. |
| probe-lora-hook-engines.md | 70102 | 11456641f11980e943651977c8077bebcc0d6119d45b13bd83262e6eb44b48d2 | no | Earlier controls and the repeat setup, including runtime and compiler versions. Contains internal labels, cloud vendor names and billing details. |
