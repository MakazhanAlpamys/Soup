# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| verdict.json | 25520 | 596ee59b7d16d04e22d6a699500f700c7e77a43ecba2561da189682f74410270 | yes | Hash-pinned in the run checksum inventory. Supplies equality, accounting, overhead and shared-drive results. |
| cleanup.json | 6014 | b758d503c5e7267730b9d314bd1f26135e585911e70f3b274d87536f82a1eb43 | yes | Hash-pinned cleanup receipt. Supplies signal, exception and ENOSPC outcomes. |
| preflight.json | 3005 | a6d7bc58de2305b2645c08fb40cc3005e8acee336d46bbef08604cfc858a11b9 | yes | Hash-pinned host receipt. Supplies the hardware and cgroup limits. |
| earlier-verdict.json | 52803 | b2c7fbec8adc1b0cdd1ad5c915a2980d57a86e7a57240da8a9279fb71d5f700e | yes | Hash-pinned earlier verdict. Supplies the 280-arm accounting result and 4 B excess. |
| admission-summary.md | 2394 | 9517132e0c63ec391848fb53b6c48f60de9aaf7a24ce17cffa6a5f720a9207a6 | no | Supplies the three screened host outcomes. Contains vendor references and internal labels in prose. |
| protocol.json | 86020 | d3b39ce7149d9ce83aa09316ae21c8c85a070b4dcf16b0763635efb570fa08e2 | yes | Frozen measured protocol. Supplies the model pin, admission criteria and scoring thresholds. |
| final-report.md | 4645 | 8493bf8789a8433e22a0f2d15cd0dcf4c57a48168e0a5c0218b6b5c393c4cdc5 | no | Supplies guest image, host RAM and real ENOSPC volume size. Contains vendor references and internal labels in prose. |
