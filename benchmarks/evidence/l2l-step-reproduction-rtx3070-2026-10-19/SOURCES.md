# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| parent-verdict.json | 5150 | 60ccd7c01974ac40a2d2760aa5af0d650b61bcc041c638b4b6bf354def59a4be | yes | Hash-pinned in the run checksum inventory. Supplies the four scored gates, their exact metrics and the pinned/spill comparison. |
| idle-first-verdict.json | 1635 | 367981c635c547ebb5e8205975d93b3fd1c0ffd20abf7f4e6c1d75353649cf51 | yes | Frozen verdict. Supplies the idle-first ordinary-batch validity outcomes. |
| mixed-duration-verdict.json | 1637 | 8cd76e8b05597833012ac49a3857072a91598618a7208d1283c6319e642f8fdf | yes | Frozen verdict. Supplies the mixed-duration ordinary-batch validity outcomes. |
| long-control-verdict.json | 1533 | f0c766042c9893b24261c263fe9f200a8788090adeb7e845c1fe02dba59361d5 | yes | Frozen verdict. Supplies aggregate ordinary-batch throughput, spread, peak allocation and the batch bound. |
| preflight.json | 992 | ca829abd198bcb3b456d94c188ca217520c1f745986b338fcc94c24bd5ef313e | yes | Hash-pinned in the run checksum inventory. Supplies the parent run GPU, mount and cache size. |
| protocol.json | 82802 | fa3dcad4b337c9e0a6497ccd76915c2e221c1514bf624168fd126818b8c3ccc3 | yes | Frozen measured protocol. Supplies fixture parameters and scoring thresholds. |
| packages.txt | 1251 | a9eb1a9b8d470f2b012e600f6c6301d65a67c749733a87482bf72b48adf1787e | yes | Supplies package versions. |
| parent-report.md | 12567 | 049b2bcf107e6e0c07ef94b882bd52c5e7e125da7d8e2e282ec27abda59a3652 | no | Supplies the host and run setup. Contains vendor references and internal labels in prose. |
| reproduction-summary.md | 10372 | 8d4144bdd6f98291c307dfaa8695d5b5b929fe057a1c12f96abef147731286f0 | no | Supplies the tabulated per-round results and reproduction context. Contains vendor references and internal labels in prose. |
| long-control-protocol.json | 14025 | f040ec52f477bab439a366634f9dee1134b1e9fe1e9f3b0f3ca007a54b0484e2 | yes | Frozen measured protocol. Supplies the long-control warm-up, step and validity settings. |
| batch_1_r0.json | 10412 | f31d1c58c404cd7d21b8840c7b6778e2ad0a3cc8451b49f74b977198c9ba3306 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_1_r1.json | 10417 | 27bf3239cb645937642d2ad26e34bb9cfc81c8784d9eeb2861210482d0331539 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_2_r0.json | 10482 | e70294dbf40e31861887aa2f426a60c8351facf2b9f362e276568a6c68e761fc | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_2_r1.json | 10483 | 9ffe975086149d504e5b25b1512fded0458f1f21e654e7b7926f9285820d38aa | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_3_r0.json | 10556 | b812d3a7055793115224d389364cefcd8517299e71ff01c16c8b1f2df6e7adac | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_3_r1.json | 10565 | d0201c7eacbd02571f278edabe3eb4ffbb9fee00ff87dcbf65102483b46ae457 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_4_r0.json | 10616 | 378ef8c6b021aeeed998b25ecb6aec881f4d01f3c404f5f5da08fd54e8e6925f | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_4_r1.json | 10631 | 48631eb426058122607536905d64dcc2a1753714d31148d981c798678524c021 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_5_r0.json | 5293 | c03b866fce47b031c3f0e3a540e680678404007b47dd7c48b44899744d43c272 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| batch_5_r1.json | 5295 | 6038aad43d82e6706e5b768cdca9c9705d94679f11de7d50a5cae2e6aa763319 | yes | Frozen ordinary-batch measurements. Supply the per-round timing, allocation or allocator failure. |
| earlier-laptop-report.md | 23001 | b9eb8f9eec0e6b8daf12a2bbdddaf6ee2293c7c0e89517ae7c1b5fbe4358048b | no | Supplies the October 7 laptop outcomes. Contains internal labels in prose. |
