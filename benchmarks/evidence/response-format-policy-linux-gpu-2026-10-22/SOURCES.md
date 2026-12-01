# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| full_comparison.json | 3557 | 89f2d8ed7ea3170bef7daa8e18fb0804fd6d1d9fcdc930438635811255941028 | yes | Supplies policy token counts, loss, timing, CUDA memory and original diagnostic scores. |
| boundary_comparison.json | 14976 | aa0c7bb22c4095f8683c59080bc706284e667596eb3612ae834b86b31d17c23a | yes | Supplies paired exact answers, losses, completion token totals and recovery outcomes. |
| FULL_STUDY_PROTOCOL.txt | 5553 | 33ebff41fca4633637b7a247ddfe13460e348ecb6af0cd74b16580dfbb240090 | yes | Hash-pinned in the confirmation spec. Supplies training and held-out counts and update controls. |
| full_study.json | 15951 | 1b80dd94d4b1358e9cb63f7a1e804a581436ff59d806fbfa5b733147f6f135d3 | no | Full training and update settings. Contains authorization details. |
| policy_pilot.json | 14600 | aae29e76054a4945799be621b61eced8c910ac2cc6cb96df5ab4aa269d6ef0aa | no | Model, recipe, filtering threshold and runtime pins. Contains billing and private workflow details. |
| BOUNDARY_CONFIRMATION_PROTOCOL.txt | 7311 | 7938187e5efc3718ccc6da6dadfebc94847a306bc0ba7170dc84d739302537f5 | no | Decoder cap, suite sizes and decision thresholds. Contains private authorization details. |
| turn_confirmation_suite_v1.json | 19042 | 6feda3272fbd4a0c086d8c32bd78058c72dfe9a66f03d1d625314080748edeb7 | yes | Hash-pinned in the confirmation spec. Defines the fresh task and family counts. |
| boundary_recovery.json | 2382 | cc5f98016505852a2981a19fb5a669457d644a63ecbc96879b13f4a1fa009646 | no | Recovery driver pin. Contains billing details. |
| FORMAT_PROMPT_PROTOCOL.txt | 3337 | 1f39e5e626e71d8d14784ea6b7894f94923951b4c1dbd657d868148767c90aa8 | no | Confirmation design counts. Contains billing and authorization details. |
| format_prompt_confirmation.json | 9109 | 0783300ddc6e7c641b467c9c7601ee0d09a9422f75927ec2e2b2c093f4af77c3 | no | Confirmation design and prepared status. Contains billing details. |
| REPORT_RU.txt | 12511 | 1bd65223338a8783e41df1763571cabc177a86ca5b4d441d980c2bac29837096 | no | Study dates, filtering and leakage screening parameters and CE margin. Contains internal labels in prose. |
