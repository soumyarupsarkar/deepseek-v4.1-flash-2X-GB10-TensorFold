# Development, deployment and cutover

Run the installation from a clean checkout pinned to the qualified image.
Main can serve directly. Use a separate worktree for experiments or a cutover
that needs both revisions available. Keep the serving checkout at the same
path and commit while active. The paired monitor runs its controller there.

The gitignored `deployment/local/` directory holds `local.json` and `.local/`.
Back up both to preserve the installation UUID, original configuration, host
baselines, display journals, asset receipts and image checks. The directory
can also be a symlink to private storage. See the [installation layout](README.md#installation-layout)
for linking a checkout or locating an earlier installation.

## Qualify a cutover

1. Save the currently selected source commit, image ID, configuration, journals
   and asset roots in a private backup. Record any existing fault separately.
2. Stop the existing pair with its own controller and check its host restoration.
   Only one installation may occupy the GPUs and API port at a time.
3. Prepare a clean deployment checkout of the reviewed candidate. Initialize
   new, empty data roots with its own configuration and ownership records.
4. Fetch pinned assets, or use the [verified reuse workflow](README.md#acquire-verified-inputs).
   Reuse shares immutable bytes; it does not copy ownership records or mutable
   kernel caches. Refresh the previous controller's hash receipts if new
   hardlinks change the fingerprints it guards.
5. Build and transfer the exact same image, compare dependency inventories,
   prepare absent native rank caches, run GPU primitives with weights unloaded,
   compare every prepared tensor byte, and exercise interrupted-setup recovery.
6. Start the candidate and run the [paired acceptance workloads](../tools/qualification/README.md),
   retention checks and [benchmarks](../benchmarks/README.md). Keep failed and
   slow runs. Inspect host headroom as well as API/GPU health.
7. Exercise idle worker-loss cleanup and verify both hosts return to their own
   baselines. If an old-server fallback is part of the plan, test it separately
   before the final candidate restart.
8. Leave the selected source/image pair pinned, confirm LAN access and the
   paired monitor, and publish reviewed summaries with exact scope and limits.
   Keep raw host inventories, journals, credentials and ordinary traffic out
   of Git.

An allocator upper bound supplements the host floor; it does not reserve RAM
against unrelated processes or prove indefinite uptime. Preserve the monitor's
memory checks and qualify large-context/concurrent workloads after changing
memory policy. A short smoke test does not establish C32 or million-token fit.

The paired monitor retains bounded, private [memory diagnostics](MEMORY.md).
Preserve its history and fault snapshot before investigating a memory-floor
shutdown; the allocator ceiling does not account for every host allocation.

## Restore normal host operation

Use the active installation's saved configuration. Set `ops_dir` to its [installation directory](README.md#installation-layout).

```bash
ops_dir=deployment/local
python3 -B cluster --config "$ops_dir/.local/installed.json" stop
python3 -B cluster --config "$ops_dir/.local/installed.json" check-host
```

This restores the recipe-managed host state while retaining source, weights,
images and caches. Returning to a previous server is an optional separate step,
after restoration, using that server's own intact controller and journals.
See [rollback](ROLLBACK.md) before removing retained assets or image tags.

After a successful cutover, continue development in the canonical repository.
The previous operational repository remains a rollback reference, rather than
a second source of ongoing changes. Stop and verify restoration before changing
the production checkout or its selected image. Re-run the relevant acceptance
checks for each future deployment.

If an update changes asset revisions or prepared-weight compatibility, create
new owned data roots and qualify a separate installation. Preserve the original
shared files and import receipts. A loader-hash or asset-fingerprint refusal is
a compatibility check to resolve, not a reason to remove a receipt or overwrite
shared bytes. Reuse prepared caches only when their producer and compatibility
are established; otherwise prepare fresh caches from the verified model assets.
