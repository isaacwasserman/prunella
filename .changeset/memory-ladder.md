---
"prunella": major
---

Prunella is rewritten around one budget ladder and one stored state.

- `new Prunella({ estimator, storage, model, limit })` replaces `pruningPolicy` and `compaction`. Thresholds are fractions of `limit`.
- Storage is two hooks, `load` and `save`, with compare-and-set on a version. They replace `CompactorStore`. The state is JSON.
- Compaction writes observations and reflections. The rolling summary is removed. Records are dated, hold the current task, and stay the same after they are written, so a prompt cache before them stays valid. `prepare` returns `memoryEnd` for a cache point.
- Background jobs claim their records, so two runs or processes never do the same work. A host can run them on its own queue with `schedule` and `runJob`. `hooks.onJob` reports job progress.
- Pruning is stored and only grows. The pruning policy tree is replaced by `canPrune` (default: tool results) and `minPruneTokens`.
- A request that is still over `limit` is cut to fit with placeholders, with no model call.
- `recall` replaces `recall-pruned`. It also returns the original messages of a record.
- `prepare({ mode: "read" })` renders and writes nothing.
- With `getMessageDate`, observations are dated, and each user message on a new day starts with a date line.
