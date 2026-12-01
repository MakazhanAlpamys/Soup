# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| xeon-timing.json | 118660 | 568d19fa1a20cd81d305150000f5d06871513b7b33b7f88671068ad009f19ced | no | Supplies the Xeon step times, paired changes, gradient digests, and valid block counts. Contains a cloud-provider label. |
| threadripper-timing.json | 120407 | 5defe50186e0cd560efb8751edbcbc8fc4cdb490f95c194eee18fdbe9831c885 | no | Supplies the Threadripper step times, paired changes, gradient digests, and valid block counts. Contains a cloud-provider label. |
| xeon-l2l-training.json | 43545 | f8ac10a8dbbd993780a770463cbd4bb8cb9026d55ad973c0bf79722dff9be44f | yes | Supplies Xeon native L2L training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| xeon-grouped-training.json | 43502 | 84c3b4d96ee73d39edb6f3ec41922e99e025d6392735bb4316b6d7b8c18aeba2 | yes | Supplies Xeon native grouped MBR training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| xeon-exact-training.json | 43491 | 1c56af09af7257770735706743749488be4a49cb136623a5c91998a4c1bf7e26 | yes | Supplies Xeon exact MBR training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| threadripper-l2l-training.json | 43563 | 8667be3cc7133714494e6d96707b2b40c04795b20269e4e1f4f1e55131ed7c51 | yes | Supplies Threadripper native L2L training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| threadripper-grouped-training.json | 43470 | b371ba62a5cbb8ad73273178408fd5819e3c4aded0abeffbe10ec7e09ea4dc8e | yes | Supplies Threadripper native grouped MBR training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| threadripper-exact-training.json | 43455 | 6db868bf97cb4ac27f556b0d9ecd3484649431e76cd4cdb6eaf71604057b7c50 | yes | Supplies Threadripper exact MBR training time, fetches, per-step losses and adapter hashes, and held-out scores. |
| study-report.md | 7009 | f22e577f25727acd19edf1e8a5e5a6720aebb67796073524b38887dd4d9728d1 | no | Supplies software versions and the timing and training run context. Contains cloud-provider and internal run labels. |
