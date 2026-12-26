# MBR campaigns

Run from the repository root with an editable Soup installation. Live runs use
a local Moonlight checkpoint, a per-expert shard cache and a local MBPP JSONL
file with `text` and `code` fields. Supply a JSON object mapping sequence lengths
to expected SHA-256 digests of the tokenized data. A digest covers the UTF-8
serialization from Python's `json.dumps({"seq": seq, "ids": input_ids})`, where
each entry of `input_ids` is truncated or EOS-padded to `seq`. The measurement
child checks that digest before constructing the model. Bit and trajectory runs
check the rank-16 Moonlight attention LoRA manifest.

Use a scratch output directory. Linux live campaigns require `systemd-inhibit`,
online AC power, host counters for the cache disk, and a caller-supplied health
command that exits zero to admit the next process. Speed requires CUDA and a
working `nvidia-smi`. On a multi-GPU host, select the GPU by UUID with
`CUDA_VISIBLE_DEVICES`. Set `PYTHON` to the interpreter path for the shell wrappers.

```sh
bash benchmarks/harness/run_mbr_bits.sh --source "$MODEL" --cache "$CACHE" \
  --dataset "$MBPP" --dataset-shas "$SHAS" --out "$OUT" --cases decoupled --gate "$GATE"
bash benchmarks/harness/run_mbr_speed.sh --source "$MODEL" --cache "$CACHE" \
  --dataset "$MBPP" --dataset-shas "$SHAS" --out "$OUT" --windows 8x64,8x512 --gate "$GATE"
python -m benchmarks.harness.mbr_campaign trajectory --source "$MODEL" --cache "$CACHE" \
  --dataset "$MBPP" --dataset-shas "$SHAS" --out "$OUT" --gate "$GATE"
```

Put `--gate` last, followed by its executable and arguments. Add `--resume`
before `--gate` to resume speed with the same model, data, recipe and windows.
The runner appends a reservation before starting each full replacement block.
After a torn JSONL write, preserve the raw output and start a fresh campaign
or repair the torn record before resuming. The trajectory defaults to eight
steps. Set `--steps` explicitly if the runs need to share a campaign ID.

The runner checks the installed Soup schema and step API before reading campaign
inputs. The decoupled arm needs bounded decoupled MBR from #3461. The segmented
diagnostic needs the `training.stream_expert_gemm` setting from #3475, and Soup's
current decoupled backward requires native expert GEMM. Fused arms require
`training.stream_expert_gemm='lt-fused'` and the CUDA implementation. Fused prefetch
also needs expert prefetch and fast row gathering in the streamed model builder.

Offline analysis uses only the selected campaign evidence and token digests.
Use the campaign ID emitted by the runner and the same cases and window list.
Use `--part bits` or `--part speed` for a single run type. Optional
`--reference-root` and `--reference-id` add bit comparisons against a second
campaign in the same format. A mismatch gives `differs`. Incomplete or invalid
evidence withholds the verdict and returns a nonzero status.

```sh
python -m benchmarks.harness.mbr_campaign_analyze --root "$OUT" \
  --campaign-id "$CAMPAIGN_ID" --dataset-shas "$SHAS" --part speed
```
