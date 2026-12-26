# Native MLX SFT startup with and without an Arrow cache

Measured 2026-12-01 on an Apple M4 (Mac16,1), 16 GiB unified memory, macOS
26.7.3 (25G342), and CPython 3.12.12. The Soup source pin is
`0ad5299503c001f9554d25a14fd000d809bad477`, after the native MLX training
change in `8261bbd`. This is the remaining measurement from
[#1991](https://github.com/MakazhanAlpamys/Soup/issues/1991#issuecomment-7309846322).

## Paths and cache state

The primary run used five repetitions per path in fresh offline processes.
The harness rotated the order across repetitions. Before each child it
sequentially read the complete recipe, model and input JSONL files. For the cached path it also
read the Arrow tree in full. This is a deliberately warm macOS file-cache
condition for fixture inputs, with the file and byte counts recorded for each
case. The run did not purge the OS cache or verify page residency after the
read. A cold **Arrow build** means the output directory was fresh, even
though its inputs were pre-read.

| Path | Work performed |
| --- | --- |
| Cold build | Run the public `soup data preprocess <recipe> --output <fresh-dir> --yes` path. The measured command reads the tokenizer and raw JSONL, renders and tokenizes both splits, writes Arrow, and verifies and publishes the cache. |
| Cached startup | Run `soup train --config <recipe> --yes` with `data.format: pre_tokenized` and `data.tokenized_path` pointing to an existing cache. |
| Raw startup | Run the same training command with `data.format: chatml` on the original JSONL. |

For both training paths the harness observes the shipped native loop and caps
its iteration budget at one optimizer update, with validation out of that
loop. It retains the validation split for the split-count check. First-batch
wall time starts in the fresh child before importing Soup and the native
runtime and ends after materializing the first training batch. Model load,
batch materialization and the time from batch readiness to the completed
update callback are recorded separately. Process wall time includes interpreter
startup and exit. RSS comes from macOS `getrusage` in bytes, including imports
and the runtime. It is sampled at first-batch readiness and at the end of the
worker and describes the process resident high-water mark.

## Fixture and checks

The harness generates a deterministic two-layer dense Llama checkpoint, a
WordLevel tokenizer and 8,192 synthetic two-turn chat records locally. The
recipes use per-message training labels, a 7,168/1,024 train/validation
split, max length 128, rank-4 LoRA, batch size four and seed 42. Before
collecting timings, the harness verifies the native trainer type, both split
counts and exact padded input IDs and labels against the seeded first batch
read directly from the produced Arrow data. Both the raw and cached native
paths must agree with it. Timed training runs repeat the batch hash check and
execute a finite-loss optimizer update. The raw record contains the fixture
hashes, selected Arrow row indices and every trial.

MLX 0.32.4, MLX-LM 0.32.2, Transformers 5.19.0, Tokenizers 0.23.3,
datasets 5.1.0, PyArrow 26.0.1 and NumPy 2.5.5. The isolated environment
contains no PyTorch, PEFT or TRL.

## Results

Primary run medians with the observed minimum and maximum across five
repetitions. MiB uses 1,048,576 bytes.

| Path | Process wall s | Process peak RSS MiB | First batch ready s | RSS at first batch MiB |
| --- | ---: | ---: | ---: | ---: |
| Cold build | 3.425 [3.379, 3.783] | 299.7 [299.2, 300.3] | — | — |
| Cached startup | 1.595 [1.587, 1.637] | 238.8 [238.4, 239.1] | 1.404 [1.374, 1.420] | 238.8 [238.4, 239.1] |
| Raw startup | 1.046 [1.037, 1.094] | 148.8 [148.7, 149.7] | 0.896 [0.883, 0.930] | 141.3 [141.3, 142.2] |

The Arrow cache took 0.507 s longer to reach the first batch and used 89.9
MiB more process peak RSS than raw data in this fixture. Median Arrow open
and cached-row validation took 0.245 s and 0.273 s. Raw text tokenization
in this masking mode is lazy. It processed a setup probe and a training
batch by the endpoint, while the cached path validated the whole cache.
Materializing the first batch itself took 0.40 ms cached and 1.19 ms raw.
Median model load was below 9 ms in both cases. The first native update
took 14.83 ms cached and 13.70 ms raw and produced the same loss in all
ten training runs. These timings describe startup and one update on this
fixture. Full-epoch throughput and physically cold OS page-cache behavior
are outside this measurement.

An independent replay with a new scratch directory and three repetitions per
path had the same first-batch hash. The medians for cached and raw readiness
were 1.376 s and 0.965 s, with process peak RSS of 238.6 MiB and 148.9 MiB
respectively. The repeat cold build took 3.550 s and peaked at 288.1 MiB.
The native cache, cache producer and loss-label regression suites passed
74 tests in the measurement environment.

## Reproduce

Use Apple Silicon and Python 3.12. Place the
[`mlx_pretokenized_startup.py`](harness/mlx_pretokenized_startup.py) harness
in `benchmarks/harness/` of a checkout at the source pin above. The harness
creates its model, corpus and recipes and records the commands’ outputs in
the new scratch directory. It forces offline Hub and dataset resolution in
each measured child.

```bash
python3.12 -m venv /tmp/soup-1991-env
/tmp/soup-1991-env/bin/pip install -e '.[mlx]' \
  'mlx==0.32.4' 'mlx-lm==0.32.2' 'transformers==5.19.0' 'tokenizers==0.23.3' \
  'datasets==5.1.0' 'pyarrow==26.0.1' 'numpy==2.5.5'
/tmp/soup-1991-env/bin/python benchmarks/harness/mlx_pretokenized_startup.py \
  --work-dir /tmp/soup-1991-measurement --rows 8192 --runs 5
```

Raw trial data and medians are in
[`evidence/mlx-pretokenized-1991.json`](evidence/mlx-pretokenized-1991.json)
and the
[`repeat record`](evidence/mlx-pretokenized-1991-repeat.json) (`--runs 3`).
