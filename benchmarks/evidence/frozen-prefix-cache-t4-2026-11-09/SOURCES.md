# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| olmoe_v2_full_matrix_summary.json | 2301 | b968c5163414f68830a2b17864d582ce199fb0bdfb21edf27c8bb1407b991dd5 | yes | Supplies full-matrix task losses, relative changes, step counts and parity status. |
| olmoe_v2_full_k4_parity.json | 609 | 816357f7c9616626747492a4170879483dea0cd52503ce09fd47dd8f4976977e | yes | Supplies exact loss and adapter comparisons, cache counters and fingerprint recomputations. |
| olmoe_v2_full_k8_parity.json | 609 | 5cae5182de6e864b3f06e850b3cd2e98cf15c2174cf60d2b8fbd27942051bd86 | yes | Supplies exact loss and adapter comparisons, cache counters and fingerprint recomputations. |
| olmoe_v2_full_k12_parity.json | 609 | 8ced7ce2d6ec2cc6d4c16e88f34b7411cfceec0c386db4a4a060837b3b604657 | yes | Supplies exact loss and adapter comparisons, cache counters and fingerprint recomputations. |
| W32.yaml | 723 | d544f610b37d03c63b01d1e5400c60e6509ee96d1c3dbd53ce59600244ee1128 | yes | Supplies rank-4 training and dataset settings used by the recipe and hybrid runs. |
| S32.yaml | 797 | 8cab73238c38df0750329214fea90434ca7b3b1ad8bfc9e758b7e51acf82771f | yes | Supplies rank-16 settings and the seven LoRA target projections. |
| O16.yaml | 747 | 3fef3b8220bcbbf901ac382556ac9cab0b59ab60fd071a4f0cde216c3f575ebf | yes | Supplies the planned 16-layer OLMoE control and zero router-loss coefficient. |
| mistral-recipe-analysis.json | 2788 | 07a524ac8e9e2caac1160ae0dcf6b551000987268b3f48f01b547dd0ec144a0a | yes | Frozen analysis snapshot. Supplies validation CE, gap percentages and gate deltas. |
| mistral-hybrid-one-seed-analysis.json | 2293 | 6bc1adbe23d5f3c42ed15f1e665a0403575305b44291b7ab0a49b4bde03893ac | yes | Frozen analysis snapshot. Supplies the superseded seed-42 quality decision. |
| mistral-hybrid-three-seed-analysis.json | 10663 | b48e90070fb50c150c647e8a46924db89a2bbcd501dfe9f620ed663ea6ec94b7 | yes | Frozen analysis snapshot. Supplies same-seed CE gaps, mean suite deltas and the anchor check. |
| mistral-hybrid-timing-analysis.json | 14907 | 9f74184847f3d08dab971239edb39db8eb200727bf201e984a4f5c5c91ea79e6 | yes | Frozen analysis snapshot. Supplies cycle and median ratios, parity, cache counts and GPU state. |
| olmoe-setup.md | 3919 | f23b333c358793caf6c998c28aa33cc1c56e45088f4efd3b62ee1d70d1d85cca | no | Supplies the OLMoE revision, hardware and matrix settings. Contains internal labels and approval details. |
| olmoe-hybrid-protocol.txt | 3738 | d3a2d178556e0ad669b8ecacc42aeb5acdac2303c063e010e5a577c1cdcdb1e8 | no | Supplies the planned top-layer count, hardware and router-loss control. Names the hosting provider and describes quota. |
| mistral-recipe-report.md | 4105 | 554418ea3f1d7a11aa5216140adac09b55630c892c41837702342295f74c62c1 | no | Supplies the rounded recipe table and abandoned starts. Names the hosting provider and describes internal decisions. |
| mistral-hybrid-one-seed-report.md | 3964 | 024b9a94fce08a49754d643640472f227315d63b030895b82bd18718e9e87405 | no | Supplies the earlier quality decision and freeze check. Names the hosting provider. |
| mistral-hybrid-three-seed-report.md | 3732 | d87c89658a3845f4bbe2e63afd327acf94c107559372ca0b3b11148b2eb66fbc | no | Supplies the rounded three-seed table and exact anchor CE. Names the hosting provider. |
| mistral-hybrid-timing-report.md | 3284 | 04b425a30b703f2de7475938884b5539722d92c104069c7e140479056fe0016d | no | Supplies the rounded timing table, parity results and exclusions. Names the hosting provider. |
| mistral-recipe-protocol.txt | 5327 | 343a199d0bedf204683eaf66df57b0d7b1962aa6497c835cddca46f67fcf5733 | no | Supplies the model revision, generation cap, gates and recipe decision thresholds. Names the hosting provider and describes quota. |
| mistral-hybrid-three-seed-protocol.txt | 4167 | 0ec587ee0d22d12b7d5ce2be419558ec152aa3206a95cfc7cd84b32681157b5e | no | Supplies the three-seed quality thresholds. Names the hosting provider and describes quota. |
| mistral-hybrid-timing-protocol.txt | 4188 | d249deb87ae67c69f1bf995d271013178056d3b995eed372c72d89d9cd0a0f95 | no | Supplies the timing thresholds, run order and seed. Names the hosting provider and describes approval details. |
| mistral-hybrid-timing-addendum.txt | 1574 | cca05dabcae2535406ded6adc0fb4024f37614d74258d4ccb12b727d2e68c725 | no | Supplies the date and retained process times for the excluded attempt. Names the hosting provider. |
| mistral-timing-session.json | 23256 | 643fa1b245e60d98e0b55deb4eb0f67c654131de6c03eb58f688ff6c12522e3c | no | Supplies installed package pins. Includes private checkout paths. |
| mistral-timing-first-cached-arm.json | 1436 | 9e6c8ce4b0de934b80e2ece029a4babba87b71808710c5a0b8d23694accc911f | no | Supplies GPU memory and driver readbacks. Includes private checkout paths. |
