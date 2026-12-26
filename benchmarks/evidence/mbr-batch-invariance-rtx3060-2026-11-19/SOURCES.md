# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| native-l2l.json | 4858 | 1c654d761c5728541550d2baf1cd8ca8ca15edf5083d16a5670b54471a95b8ba | yes | Supplies the native per-microbatch loss and gradient digest. |
| native-grouped.json | 4846 | f6f7cf90f6704b88ccb65e7794c97940a029a4e6f768004bf8045af45c2858c3 | yes | Supplies the native grouped loss and gradient digest. |
| segmented.json | 4853 | 653107d99159c6bd834d10b1362da412d8fdc2c1d74c84d22c8eb3aaac503854 | yes | Supplies the segmented loss and digest for comparison with native L2L. |
| rowwise-l2l.json | 4858 | 472f3e5484954d38ecff74c53a6077d182ee32bf75dae96b3d535b47e011db3c | yes | Supplies the corrected row-wise control loss and gradient digest. |
| rowwise-mbr.json | 4849 | 9825e37b872853e02aaa820381df1b68e51142305b6a7dfcbe0af226c9285e7f | yes | Supplies the corrected row-wise candidate loss and gradient digest. |
| l2l-vs-segmented-report.json | 78623 | 1f2e158b6c70bd0585083286f604d704a8f36a71475d03a8effa816957677171 | no | Supplies the paired timing change and t statistic against native L2L. Contains a cloud-provider label. |
| grouped-vs-segmented-report.json | 78550 | 284038a3a450e4c6dd0dd067b59535b120000ecd44582fbc3c3147f5d40f75f2 | no | Supplies the paired timing change and t statistic against native grouped MBR. Contains a cloud-provider label. |
| environment-report.md | 4848 | 52fe3efa31d12f7cbd13183a63c216be0a69dce8159609018547362928c20a1a | no | Supplies host and software versions and the superseded gradient comparison. Contains cloud-provider and internal run labels. |
| timing-rule.md | 10247 | 67b437491e493035134f49694d943efaa56085c90c58385a596da8e8250030ed | no | Supplies the 10% overhead allowance and the paired test rule. Contains cloud-provider and billing details. |
