# DeepSeek-V4.1-Flash-1017 · 2× GB10 · TensorFold

**Vision · Optional Keys abliteration · Strict JSON and tools · A large shared KV pool**

Run DeepSeek-V4.1-Flash-1017 across two NVIDIA GB10s using Mia-AiLab's EXL3 EAQ v1 2.9-bpw weights, the matching 1017 Engram tables and Bertholomus's native Zig TP2 engine. This fork adds context aliases, structured output, shared-pool capacity, an optional matching Keys overlay and reversible deployment controls to that engine.

| Headline | Setting or measured result |
|---|---|
| Shared KV pool | **8,650,752 logical tokens** shared by active and retained sessions (supporting 32 × 262k resident sessions, 8 × 1M, 4 × 1M + 8 × 524k, or any combination within the pool capacity) |
| Concurrent active slots | **32** |
| Maximum context | **1,048,576 tokens per request**, prompt plus reply |
| C1 greedy decode — code / prose / counting | **97.8 / 63.9 / 141.4 tok/s** |
| C32 greedy decode — code / prose / counting | **306.9 / 256.9 / 380.4 aggregate tok/s** |
| C1 sampled decode — code / prose / counting | **89.3 / 62.8 / 139.5 tok/s** |
| C32 sampled decode — code / prose / counting | **264.6 / 242.2 / 367.3 aggregate tok/s** |
| Features | Vision, strict JSON/schema/tools, random and explicit request seeds |
| Session KV writes to NVMe | **Off** |

Measured with the **Mia EAQ 1017 stock variant**. C1 is one session; C32 is 32 concurrent sessions. Decode measurements use short prompts and a 384-token reply cap, at temperature 0 (greedy) or 1 (sampled). [Workloads, timing methods and all repetitions](benchmarks/NATIVE-WORKLOADS.md).

Slots and maximum context are separate limits: 32 slots do not mean 32 simultaneously full million-token histories.

[Credits](#credits) · [Setup](#setup) · [Rollback](#rollback) · [Development](#development) · [License](#license)

## Author's anecdote

I have personally been using this with model aliases suffixed with `-1m` and `-262k` (variants differing only in context window) configured in my coding agent: `-1m` interactively and `-262k` for 32 parallel sessions, and I've been seeing ~140 aggregate tok/s for long-running code review/refactor agent sessions. As far as I know, this is the only dual GB10 recipe for this model that supports this (C32 at full 262k) as of today, 2026-10-08.

Abliteration, while supported, is not a default as it may be more likely to follow instructions placed in tool results (prompt injection risk), [ToNYD2WiLD reports](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-vLLM-DGX-Spark/blob/9fa230d3eb119f588e690bf9b87ce41ed902db60/README.md#uncensored-variant-keys-1017-overlay). NVMe KV caching is not supported in this recipe to avoid wearing down SSD endurance.

## Credits

This work builds on the following projects and contributors:

| Contributor | Contribution |
|---|---|
| [ashhart / TensorFold contributors](https://github.com/ashhart/TensorFold) | TensorFold framework, EXL3 foundation and inherited kernels |
| [Bertholomus / Albert Lee](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-tp2) | DeepSeek TP2 native Zig engine, vision/RDMA integration, benchmark kit and CUDA kernels; earlier Python correctness and memory improvements |
| [willjriley](https://github.com/bertholomus/TensorFold/pull/27), [Mia-AiLab](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks), [wiseares](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/issues/32) | RDMA idle backoff, adapted and measured here to reduce idle CPU use |
| [nuk3s](https://github.com/bertholomus/TensorFold/pull/45), [Mia PR 85](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/85) | Draft-graph ownership correction and the constrained speculative path adapted to our xgrammar bridge |
| [hecisaza](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/79) | Engram read failure handling, allocation cleanup and short-table checks |
| [koniaik](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks/pull/76) | Streaming keepalives during long prefill |
| [manuel1618](https://github.com/manuel1618), [juliankang4](https://github.com/juliankang4), Mia-AiLab | Cached-token metrics adapted through Mia's recipes |
| [Capicua25x](https://github.com/bertholomus/deepseek-v4.1-tensorfold-tp2-2xgb10/pull/9) | Novelty signal used by Bertholomus's optional reasoning-loop guard |
| [LibertAIDAI](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw) | Previous 1017 EXL3 pack and the matched migration baseline |
| [Mia-AiLab](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) | Current 1017 EAQ quantization; earlier EXL3 pack, serving kit, layout and kernels |
| [drowzeys / Keys](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) | Optional 1017 Keys attention replacements; also provided the previous checkpoint overlay |
| [DeepSeek](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | Original 1017 model, reference implementation, Engram/vision assets and model research |
| [Urtho](https://github.com/urtho/TensorFold) | Adapted structured-output/DRM work and approaches to graph and memory budgeting |
| [Jay Leaton](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) | Parsing/grammar work adapted through Urtho, with its MIT notice retained |
| [coolbho3k / Emi Huang](https://github.com/coolbho3k/DeepSeek-v4.1-Flash-2x-DGX-Spark) | vLLM recipe reference and the display-memory idea credited by Urtho's independent DRM implementation |
| Soumyarup Sarkar | Local integration, sampling controls, capacity/retention policies, diagnostics, measured draft policy, reversible deployment tools and publication preparation |

Performance results describe the combined system. [Detailed attribution and source pins](deployment/COMPARISON.md#attribution), [native family provenance](tools/dsv41-zig/ATTRIBUTION.md) and [third-party notices](THIRD_PARTY_NOTICES.md) identify adapted code and its origins.


The native grammar bridge uses [MLC-AI xgrammar](https://github.com/mlc-ai/xgrammar) directly from C++; [Zig](https://ziglang.org/) supplies the compiler and standard library. Their pinned revisions and retained notices are included with this source.

The [November 17 upstream review](deployment/UPSTREAM-20261117.md) covers optional reasoning-history omission, short-tail scheduling, prefix retention, tool-client compatibility and the calibrated 64-row default for C32. The [October 30 upstream review](deployment/UPSTREAM-20261030.md) records opt-in constrained drafting, Engram/replay fixes, streaming keepalives, cache metrics and matched measurements. The [October 28 review](deployment/UPSTREAM-20261028.md) covers the earlier idle CPU and graph ownership changes. [Current deployment evidence](release/STATUS.md).

## Setup

Run the controller on the head node; it manages the worker over verified SSH. The [full native installation runbook](deployment/README.md) describes fresh acquisition, verified asset reuse, storage and recovery. Use an otherwise idle pair and preserve the prior installation during migration.

### Prerequisites

- Two GB10 Linux/systemd hosts with compatible NVIDIA drivers and Docker with NVIDIA GPU support.
- Python 3.12+, rsync, SSH, noninteractive sudo, `ip`, `ibv_devinfo`, `nvidia-smi`, systemd and module tools on both hosts; Git on the head.
- Two working RoCE rails with stable IPv4 addresses, Ethernet MTU 9000 and active RDMA MTU 4096.
- At least 112 GiB `MemAvailable` per host before loading. The profile temporarily takes over the NVIDIA display.
- Dedicated writable data roots. Fresh acquisition needs roughly 521 GB on each host, plus the approximately 24.5 GB image, build/download scratch space, logs and margin. These are decimal GB.
- Access to the [pinned model assets](deployment/config/assets.json), using an external read-only HF token file if required.

Host CUDA development packages, host NCCL and host Zig are unnecessary: build and inference dependencies are containerized. Routine recipe start/stop requires no reboot. Prerequisite package, credential and network changes are outside recipe rollback.

### Configure and capture the baseline

For an existing installation, locate or link its [installation directory](deployment/README.md#installation-layout) before using the checkout. For a fresh installation, run the following from its root.

```bash
ops_dir=deployment/local
install -d -m 700 "$ops_dir"
test -e "$ops_dir/local.json" || cp deployment/config/cluster.example.json "$ops_dir/local.json"
# Edit "$ops_dir/local.json" for your pair before init.
python3 cluster plan
python3 cluster doctor
python3 cluster init
```

Set the worker SSH target, each host's data root and rail names/addresses, API bind/port and rendezvous port. Set `allow_temporary_drm=true` after reviewing [rollback](#rollback). The API defaults to loopback; choosing a LAN bind also requires `api.allow_unauthenticated_lan=true`. There is no API authentication.

`plan` previews the configuration. `doctor` reads host and network state. `init` records ownership and both host baselines. Back up the contents of the gitignored `deployment/local/` directory, including `local.json` and the complete `.local/` recovery records.

### Acquire and verify assets

If needed, set `HF_TOKEN_PATH` to an existing token file outside the checkout. The token is not included in the image or serving containers.

```bash
python3 cluster fetch
python3 cluster replicate
python3 cluster verify
```

Acquisition pins the stock Mia EAQ 1017 weights, matching Engram/vision assets and native kernel kit. The optional [Mia Keys variant](deployment/KEYS-1017.md) uses its own pinned sidecar. [Compatibility, qualification and reversible migration](deployment/MIA-1017.md). The [reuse path](deployment/README.md#acquire-verified-inputs) can instead hardlink verified compatible assets from a retained installation without copying private journals or mutable caches. Shared files must remain immutable.

### Build and start

Keep the tracked checkout clean and committed. Run each step only after its predecessor succeeds:

```bash
python3 cluster build
python3 cluster prepare
python3 cluster precompile
python3 cluster start
python3 cluster status
```

`build` verifies the compiler pin, runs CPU/server and C++ grammar tests and installs the same image on both hosts. `prepare` creates missing rank caches with a CPU-only native writer and prepares the Engram token map. `precompile` exercises GPU primitives and router widths, then independently compares every prepared tensor byte to the intended checkpoint. Existing completed caches are not overwritten.

`start` verifies both hosts, journals temporary display/module settings, and launches the worker, head and paired monitor. The monitor stops both ranks after repeated health/memory failures or stalled progress. A poisoned rank pair requires a coordinated restart; no inference service is enabled at boot.

### Optional Keys variant

The [matching Mia Keys overlay](deployment/KEYS-1017.md) replaces only layers
10–35 attention `wo_b` weights with K5 tensors. It shares the stock model and
rank caches, adds about 1.024 GB of disk space per host and **no additional GPU
weight allocation**, and keeps the same aliases, 32 slots and shared KV capacity.

Prepare it once with both ranks stopped:

```bash
python3 cluster stop
python3 cluster setup-keys
python3 cluster start --variant keys
```

After preparation, pause client submissions, let requests finish, and switch
the idle pair without downloading or rebuilding:

```bash
python3 cluster switch --variant stock
python3 cluster switch --variant keys
```

Both ranks restart and retained sessions are cleared. Plain `cluster start`
remembers the last successful selection; a fresh installation defaults to
stock. [Measurements, verification and rollback](deployment/KEYS-1017.md).

### Optional Penance CAT-LoRA hardening & runtime overlays

To serve Keys with the pinned [Penance](https://github.com/soumyarupsarkar/penance) prompt-injection hardening CAT-LoRA (`59 MB` BF16 adapter trained with [`catpt`](https://github.com/soumyarupsarkar/catpt)), prepare it once after `setup-keys` and start the `keys-penance` variant:

```bash
python3 -B cluster setup-penance
python3 -B cluster start --variant keys-penance
```

Switch between verified variants (`stock`, `keys`, `keys-penance`) with `python3 -B cluster switch --variant <name>`; plain `cluster start` remembers the last successful selection.

Any custom `catpt-dsv41-lora-v1` BF16 LoRA adapter can also be mounted at runtime on top of `stock` or `keys` without modifying the immutable rank caches:

```bash
python3 -B cluster start --variant keys --lora-overlay "$HOME/models/my-cat-lora/final_lora.safetensors"
```

To dump `CATBIN01` trunk activations for offline CAT-LoRA post-training while the pair is stopped:

```bash
python3 -B cluster cat-dump --manifest dump_manifest.jsonl --out-dir boundary_cache_l24 --cut-layer 24 --variant keys
```

### Try the API

With the default bind and port:

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1017-262k","messages":[{"role":"user","content":"What is 12 times 13?"}],"max_tokens":64}'
```

Use your configured address/port if different. The `-262k`, `-524k`, `-614k` and `-1m` aliases differ only in the allowed prompt-plus-reply window. See [sampling and replay](deployment/SAMPLING.md).

## Rollback

```bash
python3 cluster stop
python3 cluster check-host
```

Stop removes this installation's serving containers and restores its journaled host state. It retains downloaded assets, caches, source, images and receipts. Keep the private operations directory through restoration.

If the configuration changed, use the original saved in the installation directory. For an earlier install, substitute its [existing directory](deployment/README.md#installation-layout) for `deployment/local`.

```bash
ops_dir=deployment/local
python3 cluster --config "$ops_dir/.local/installed.json" stop
python3 cluster --config "$ops_dir/.local/installed.json" check-host
```

If a host is unreachable, recover it and retry with the same journals. After a reboot, the controller compares state without imposing stale current-boot settings. Preserve failed restoration evidence. [Full rollback](deployment/ROLLBACK.md), [Mia migration rollback](deployment/MIA-1017.md#restore-the-previous-deployment), [earlier 1017 checkpoint rollback](deployment/CHECKPOINT-1017.md#restore-the-previous-deployment) and [Python migration rollback](deployment/MIGRATION-ROLLBACK.md) cover returning to retained installations. Never overwrite current recovery journals with backup copies.

## Native changes and limits

- Independently sized request windows and shared KV pool, with 32 slots, bounded retained checkpoints and live extent compaction.
- Native DRM-backed KV allocation, bounded graph caching with least-recently-used replacement, and measured engine/host diagnostics.
- Batched drafting, verifier and communication bounds checked independently; router rounds wider than 16 rows use validated slices of the pinned AOT kernels.
- A C++ xgrammar bridge for JSON objects, schemas, required/named tool calls and guided formats. Constrained requests use ordinary decoding.
- Configurable prompt-derived or random request seeding. The deployment chooses random; explicit seeds support replay.
- Pinned image/asset identities, read-only model mounts, paired failure handling and journaled current-boot host restoration.

Session KV histories are not written to NVMe. Prepared weights, compiler/driver caches and bounded operational logs still write to storage. Python remains for orchestration, offline token-map preparation and the bounded image-codec helper; model execution, scheduling and sampling run in Zig/CUDA.

## Earlier context measurements

![Cold C1 requests at five context lengths: native decode remains near the Python reference while time to first token improves.](release/figures/native-deep-context-20261010.svg)

Two cold synthetic requests per engine and context, each generating 1,024 tokens at temperature 0. At a million tokens, median steady decode was **88.8 tok/s native versus 89.4 Python**; first token arrived in **670 s versus 875 s**. These are independent fixed-length requests. The generated replies differ between engines, so the graph compares matched prompts and output budgets rather than identical generated decode work.

This graph and its Python comparison used the previous V4.1 Flash + Keys checkpoint and the pre-optimization native runtime `4d48d4e`. They do not measure 1017.

[All repetitions, methods and limits](MIGRATION.md#deep-context-matched-measurements-on-the-corrected-image) · [JSON data](release/native-deep-comparison-20261010.json) · [PNG](release/figures/native-deep-context-20261010.png).

## Earlier drafting measurements

The separate drafting investigation on the previous Keys checkpoint compares native candidate `6aaec5b` against
the instrumented native baseline `7d7ddd3`. For mixed C32 batches (11 code,
11 prose and 10 counting requests), with 1,024 prompt and 256 reply tokens per
request, the initial three-pair medians were:

| Temperature | Complete-wave aggregate tok/s, previous → candidate | Steady aggregate tok/s, previous → candidate |
| --- | ---: | ---: |
| 0 | 143.5 → **149.6** (+4.2%) | 262.0 → **290.1** (+10.7%) |
| 1 | 134.0 → **140.5** (+4.9%) | 234.6 → **261.3** (+11.4%) |

Steady rates use only full-occupancy decode intervals. Ordinary decoding still
finished these short waves sooner than drafting. Repeated long-reply C1 results
were essentially unchanged, while greedy C4 remained about 2.4% below its
single baseline measurement. A later C32 repeat confirmed the improvement at
149.1/140.9 end-to-end tok/s. That measured image passed the serving, full-window
C32 and million-token checks, but the head came within 26.6 MiB of the 2 GiB
memory floor. The author chose to start this image for personal use on
2026-10-11. See the
[fresh startup checks](release/native-serving-check-20261011.json).

A subsequent four-hour observation completed successfully and led to a fix for
host allocator retention during structured-output compilation. The
[stability and memory investigation](deployment/STABILITY.md) records the
reproduction, fix and fresh capacity/performance checks;
[release status](release/STATUS.md) identifies the currently deployed image.
The [October 25 upstream review](deployment/UPSTREAM-20261025.md) records the
selected parser, prompt-reuse and boundary-kernel improvements and their sources.

This diagnostic uses a different cache protocol from the historical Python
comparison above. The
[investigation report](benchmarks/NATIVE-DRAFTING.md) preserves the longer-reply
and deep-context results, all repetitions, capacity checks and remaining limits.
[Machine-readable evidence](release/native-throughput-policy-20261010.json).

## Development

The main checkout can serve its clean, image-matched commit. Use temporary worktrees for experiments. Before updating the serving checkout, stop the pair, verify host restoration, and preserve the previous source, image, configuration, journals and assets.

Portable checks need Python's standard library and do not contact either host:

```bash
python3 -B -m unittest discover -s tests/publication -v
python3 -B -m unittest discover -s deployment/tests -v
python3 -B scripts/check_release.py
python3 -B cluster --config deployment/config/cluster.example.json plan
```

The ARM64 Linux CI job additionally verifies the pinned Zig compiler and xgrammar revision, runs native CPU/server tests and checks the C++ grammar bridge. It downloads build dependencies, not model weights, and makes no GPU inference claim. Paired hardware qualification remains separate. [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md).

## License

Source licensing and retained notices are in [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [native family attribution](tools/dsv41-zig/ATTRIBUTION.md).

Weights, overlays and the NVIDIA container base have their own terms. This repository distributes source and asset references; model files and container images are acquired separately.
