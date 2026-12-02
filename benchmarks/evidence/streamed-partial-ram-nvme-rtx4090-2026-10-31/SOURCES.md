# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| synthetic-application-local-review.json | 4083 | 115f7eaa22e26b1885c18ca9455120a975aa98a1e0c86bf3bf1bd931764e5f1a | yes | Frozen final pilot metrics. Supplies application reads, step counts and parity. |
| synthetic-calibrated-local-review.json | 17131 | 756d2ea56cdb7d450517c38e496c158c97b9dd0884ea4980fb691ca0946cb4e2 | yes | Frozen final calibrated-pilot metrics. Supplies physical process reads, step counts and parity. |
| dense-pilot-local-review.json | 29316 | de49f09b9e5fa747dcfd2b7fe5f71d6dcc8935efee59eebb7d3c4b23eebf3a77 | yes | Frozen final dense-pilot replay. Supplies physical reads, tokens per second, parity and validity checks. |
| dense-confirmation-partial-review.json | 4354 | 8c8ac02b2291e861339d58dbfa2eac4878714716d46c94aaf181e0f5ec32fd4d | yes | Frozen partial replay. Supplies completed and planned arm counts, measured steps, CUDA controls and invalid arm indices. |
| dense-pilot-prepared.json | 26084 | 28b5f0b9e255a3232882899f890963576c6986a3d3758a68a6e20b4a46248e4e | yes | Frozen input receipt. Supplies model revision, dtype, batch and prediction-target counts and RAM limits. |
| packages.txt | 1979 | 66673e2a13fc90657603a83f1654d699140ed2896189917b0823a2904d9d5de2 | yes | Supplies the measured dense-pilot package versions. |
| STATUS.md | 17468 | 31b16c0a7b52be019aa063666986dfa1118d80597c6e3bfca80ae83d0d4290f8 | no | Supplies the recorded pilot dates and rounded dense throughput. Contains internal study and operations details. |
| REPRESENTATIVE_PROTOCOL.txt | 6620 | 9e40e2255eac8a7eadee11e287996ff2e13094000eb7bd50d14121de59a36726 | no | Supplies the dense recipe, RAM and admission limits. Contains internal and cost details. |
| CONFIRMATION_PROTOCOL.txt | 4885 | ef62f7d197ac0d72a930ce3b9ea7d6bcbc4f88c9446251ce4655ae327fe75049 | no | Supplies the required block count and foreign-read stop rule. Contains internal and cost details. |
| dense-pilot-gpu-final.txt | 14270 | fe74964496b21e3fb99e049b48ff4d01ebd1d5bbec68f9d0910158a42ae1441b | no | Full device diagnostic. Supplies the dense-pilot GPU memory, driver and reported CUDA. |
| dense-confirmation-gpu-final.txt | 14263 | ab27bd68b4c03820850d49b357bbc0c7d30b4e1c83b692661f4328776650a8dd | no | Full device diagnostic. Supplies the confirmation GPU memory, driver and reported CUDA. |
