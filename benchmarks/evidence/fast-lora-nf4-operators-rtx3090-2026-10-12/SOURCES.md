# Evidence sources

Files marked `no` are not published; the size and SHA-256 name the file the record was written from.

| File | Size (bytes) | SHA-256 | Published | Notes |
| --- | ---: | --- | --- | --- |
| d2-rtx3090-20261012-v7-handoff.zip | 16785983 | 3323b99c08b927f19c6bc329f0dc4aae4032beb6aff4dda474f51f2a7bdc5a0c | no | Raw archive, over 1 MiB; holds the replay audit behind the 116 files and 895 quantities. |
| d2-rtx3090-report-20261012-v7.md | 6922 | 9791b37b326e7a87fe10f308da62fd006bbc42a6a052985c87aded8abcdc27c9 | no | Source report with the fixture tables; free text carries internal labels. |
| independent-audit-v7.json | 577798 | 2eaac824ad74fc89d05143ce9fe1652b5fe2b7c4e67b4ec2353df02d7a68421e | no | Replay audit of 116 tensor files and 895 quantities; size and hash as recorded in package-manifest.json and verified on the extracted member. File paths inside name a hosting vendor. |
| acceptance-summary.json | 2947 | 4c513bddc6ad7db8cc9d4ddefefc7b8ac15a72342a0208def04e41d2c576b509 | yes | Frozen run summary. Identifies the accepted fixtures and the invalid timing stages. |
| gpu-regressions.xml | 2675 | c7f9912645db6f2e07fa1f7968489181a6e434a9557096b949e3666868aabe0d | yes | Short test receipt. Supplies the 15 selected tests and zero failures, errors and skips. |
| bf16-control-summary.json | 294 | 86cdfd0921cdcd5c4342342720c3c1b2844c8654dca684437c875c6bff9ee555 | yes | Supplies the rejected BF16 control and its 20 execution sites. |
| fp16-control-summary.json | 295 | 35807b9372c2bf8ddf39b64055c09a34cb60560d2926a9a97642fe32bcbf44ce | yes | Supplies the rejected FP16 control and its 20 execution sites. |
| variants-summary.json | 6993 | ff16940e4e52043b1bce83737804dc97560798068cce1b2a178f125c39f638b3 | yes | Frozen run summary. Supplies library versions and the layout, contiguous-input and linear controls. |
