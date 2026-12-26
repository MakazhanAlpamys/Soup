# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| boundary-memory.json | 911 | 779d6aa572f74c2101754eef274a59a6ef5f5a4af3cac58febb33b77c1c2266b | yes | Supplies both boundary-store totals at both sequence lengths. |
| quality-summary.json | 30898 | ea30e05d45d63c6390dfb9fe82b8204ac2cdbb8a065db6636ce6165925631338 | yes | Hash-pinned in the final result index. Supplies the reported decision, aggregate counts, and evaluation bounds. |
| gpu.txt | 46 | 5bb6ddf0bd97218709b6126470716cdd03b50f7c88111eed0b340c2170574167 | yes | Supplies the scored run GPU, driver, and VRAM. |
| numerical-gate.json | 2688963 | 7bc580de7cf30a936e204f4723bb9b0e884c26a57ba756056c8f1cb114b38a05 | no | Supplies the observed relative L2, cosine, and numerical criteria. Exceeds 1 MiB and contains cloud-provider and approval details. |
| native-preparation-summary.json | 16661 | ee39e494d962dc9496eb5f431b0551736ffb3ca099b8fc758895486e364d319f | no | Supplies the underlying storage probes and resource outcomes. Contains billing and cloud-provider details. |
| result-index.json | 5847 | 241990c06bb056fb041c389683eac312aa5f8eef0d38936fb69639240ab8527e | no | Supplies the reused and new scoring-piece counts and hashes for the separate paired data. Contains approval history and private workstation paths. |
| training-runbook.md | 42740 | a40198e2828ff285211544a26e62271b98a909092c0e404bd0f4ab786d4cde4b | no | Supplies the package and model pins, training counts, seed, and scoring method. Contains billing and approval details. |
