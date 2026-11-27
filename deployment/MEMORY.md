# Native memory, admission and paired shutdown

The profile configures a shared **8,650,752-token logical KV pool**, **32 active slots** and an independent **1,048,576-token request ceiling**. These are three separate constraints. Active and retained histories share the pool. A slot count is not a guarantee that every slot can hold the largest allowed request simultaneously.

## Resident memory and host reserve

KV buffers, weights, attention scratch, drafter workspace, RDMA buffers, retained checkpoints, graph executables and host allocations all consume the two GB10s' unified memory. Logical pool tokens do not describe total resident bytes or populated history. Use the selected image's measurements and the host counters together.

The profile asks the engine to leave 2.5 GiB for the host. Startup requires 112 GiB available before model loading and 2 GiB while waiting for both ranks to become ready.

During serving, the watchdog normally counts a reading below 2 GiB of Linux `MemAvailable` as a failure. Long text turns can move hundreds of MiB into the kernel's per-CPU lists of free pages. The watchdog records those lists from `/proc/zoneinfo` on each host. [Linux page allocator](https://docs.kernel.org/mm/physical_memory.html)

A host can spend up to 20 seconds below 2 GiB if raw availability stays at or above 1.5 GiB, measured per-CPU free pages cover the entire shortfall, both 10-second memory-pressure averages are zero, the host OOM-kill count matches the last healthy memory sample, and the rank's cgroup reports zero OOM events and kills. The monitor continues checking both ranks, the API and scheduler progress during this interval. It records the decision and elapsed time in `floor_check`. A failed condition or an expired interval resumes normal failure counting until raw availability recovers. Two consecutive failed checks stop the pair. Missing evidence or a low first sample uses the same failure path.

The DRM allocator reserves 1,792 MiB of display memory and places eligible whole KV tensors there with alignment. Hot scratch and other tensors use the ordinary CUDA allocator. The controller journals the current-boot display/module changes before making them and restores them on stop. No inference service is enabled at boot.

CUDA allocation counters are not a complete host-memory measurement. Compare `MemAvailable`, swap, pressure and process RSS/private/PSS data as well. A low CUDA allocation count does not rule out host pressure, driver allocations, page cache or another process. The previous Python allocator investigation is historical and does not establish native stability.

For host growth, compare the recorded rank-process `RssAnon + VmSwap` alongside
live allocator and cache counters. Keep the container `anon + swap` indicator
separate: it includes additional swap charges, and swap-cache pages can be
accounted against both memory and swap ([Linux cgroup documentation](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html)).
Neither sum is the cluster's total physical memory use. The
[follow-up measurements](STABILITY.md#serving-follow-up) preserve both views.

The containers set `MALLOC_TRIM_THRESHOLD_=131072` to encourage glibc to return
freed heap space after grammar compilation. The explicit threshold also disables
glibc's dynamic threshold adjustment ([glibc allocator documentation](https://sourceware.org/glibc/manual/latest/html_node/Malloc-Tunable-Parameters.html)). It changes neither grammar-cache capacity
nor the KV pool, concurrency, graph limit or safety floor. This is a per-process
environment setting; it installs no host allocator configuration and changes no
kernel setting. See the [stability investigation](STABILITY.md) for measurements.

On GNU/Linux with glibc 2.33 or newer, `/health` includes `memory.host_glibc`:
`in_use_bytes` counts allocator in-use blocks plus direct mappings;
`free_arena_bytes` counts unused arena space. Neither is a physical-memory total:
free arena space can include discarded pages, and Zig's page-backed allocator,
CUDA/device allocations and other mappings are outside this accounting. The
watchdog preserves these numeric counters alongside host samples. Older libc
runtimes omit this optional section. Reading it never trims memory.

To undo only this allocator policy, stop the owned pair, remove
`MALLOC_TRIM_THRESHOLD_` from a reviewed profile, then commit, build and qualify
that profile through the normal controller workflow before starting both ranks.
Alternatively, restore the preserved previous source and matching preparation
records as described in [rollback](ROLLBACK.md#preserve-an-installation-before-updating-source).
Changing the environment of an existing process is insufficient.
The [normal stop and rollback](ROLLBACK.md) procedure restores host operation;
no host cleanup is required for this setting.

## Admission, retained prefixes and compaction

A request reserves space for prompt plus allowed reply. Requests can wait for enough contiguous pool space even when a slot is available. The aliases change the request ceiling, not the pool size or model weights.

The native implementation bounds retained checkpoint states at 64 and their snapshot budget at 512 MiB. Retained states are not additional active slots and their KV extents remain part of the shared pool. Eviction releases reusable history when admission needs the space.

When free space is fragmented, the native allocator can pack live reservations to the left using aligned, non-overlapping CUDA copies, synchronize relocation with the follower, update bases and invalidate stale snapshots. Qualification must demonstrate both an actual relocation and unchanged continuing output; a pure allocation-plan unit test is insufficient.

Target-round graphs are captured lazily for bounded shapes. The deployment
profile retains at most 144 executables, enough for all 48 row widths and three stretches in one
context bucket. A new shape evicts the least recently used executable and is
captured normally. The engine's default limit remains 512; the profile explicitly
selects the smaller bound. Alternating between many contexts and row shapes can
therefore add recapture latency. This bounds executable residency, not total
physical driver memory, and does not change the KV pool or retention budget.

Benchmark wall time includes captures and recaptures. Cost calibration excludes
capture rounds using the cumulative capture counter, since resident occupancy
can stay constant during replacement. Eager fallback remains available for a
sealed cache; the deployment does not select sealed operation. The
[drafting investigation](../benchmarks/NATIVE-DRAFTING.md) records the image-specific
hardware checks and observed memory limits.

## Read the native counters

`/health` exposes real native counters; missing Python counters must not be treated as zero:

| Field | Meaning |
|---|---|
| `native.pool_tokens`, `context_tokens`, `stream_slots` | Configured independent capacities |
| `native.active_streams`, `prefilling_streams` | Current workload occupancy |
| `native.prefill_tokens`, `verify_rounds`, `draft_passes` | Monotonic engine progress |
| `native.retained_states`, `snapshot_bytes` | Retained checkpoint count and bytes |
| `native.compactions`, `relocated_tokens` | Executed live relocations |
| `native.round_graphs`, `graph_limit` | Resident target-round graph executables and their configured limit |
| `native.graph_captures`, `graph_evictions`, `graph_eager_fallbacks` | Cumulative captures (including recaptures), replacements and eager fallbacks |
| `native.drm_reserved_bytes`, `drm_used_bytes` | Display-memory allocator budget and placement |
| `native.rdma_failed`, `runtime_poisoned` | Failure state requiring coordinated recovery |
| `scheduler.generation_tokens_total` | Committed outputs, including currently active requests |

`runtime_poisoned` is a top-level field. Once poisoned, the native server returns unhealthy status; neither rank can safely continue alone.

## Bounded private evidence and recovery

The paired monitor stores only allowlisted numeric health/host evidence. It does not collect prompts, replies, process argument lists or environment variables. Two rotating series retain at most 64 MiB on disk, plus a small in-memory window. They are operational writes, not NVMe session KV caching.

On a repeated health/memory failure or stalled progress, the monitor captures bounded diagnostics and stops the owned pair. Rank communication has its own timeout; an uncertain exchange poisons the runtime. The monitor does not automatically restart either rank.

Preserve the fault receipt, both rank logs and memory history before diagnosis. Logs can contain private information and must not be published wholesale. Stop and check host restoration through the same installation's controller, resolve the concrete fault, and restart both ranks together only when appropriate. [Rollback](ROLLBACK.md) retains source, images, assets and the recovery journals.

Short smoke tests establish neither full C32 capacity nor day-long stability. Native capacity, performance, quiet-window growth and endurance receipts are separate gates in [the migration plan](../MIGRATION.md).

The [four-hour stability observation](STABILITY.md) provides an initial mixed-load
run with matched quiet windows and per-run memory history on the serving image.
