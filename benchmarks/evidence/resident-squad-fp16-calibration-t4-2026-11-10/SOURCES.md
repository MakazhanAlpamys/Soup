# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| local-replay.json | 3307 | 9303d3ba0a6c43c64b030ede722edd1bba2c35a800c149adb6cff083cbc000b0 | yes | Replay output with per-arm summaries and the 616-tensor comparison. |
| evidence.zip | 424202 | b0e6616e6a52aa065e4472b7c701280227d73a18fe86840784d8896e1aea3d45 | no | Original bundle (424 KB); its members are listed below, with the public ones copied separately. |
| README.md | 2616 | 224121fa31b6f19813c834ea7d36e9827c9aa56bf2020883a5c1dbc2dd7f1a06 | no | Run summary; names the hosting service, a notebook and a remote repository. |
| summary.json | 38451 | f46c57545787ca63203dffa1f52ed23da45fc6fe8284c273f4098a252f92ccb3 | yes | Per-arm medians, memory peaks, losses and tensor comparisons. |
| nora-audit/result.json | 791 | 92e9cc27e63ecdfeb9482b5ded2bc25a856e9c762900087ef51f0714bfea9775 | yes | NoRA zero-update, gradient, save/load and merge audit. |
| model-manifest.json | 1202 | 78c5bb39b8f34649fe0447ae9c7455ac23131f9fb476d32fde6bb4577103b0cf | yes | Frozen model manifest. Supplies the base dtype, adapter rank and seed. |
| source/launch.py | 288518 | c4690d1e91a51ee70bf37bb8a39f018f0c501d11227c1ab50d4e9cddd9b10c56 | no | Executed launcher; names a hosting service, not copied. |
| dataset-manifest.json | 1207 | 8327c15a5b1a8839d45c405639fc8fadd8c6ef8c59a7e2c30a280aa0a59f3cb4 | yes | Hash-pinned in the run bundle. Supplies the model revision and train, validation and test counts. |
