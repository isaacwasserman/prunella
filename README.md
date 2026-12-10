# prunella

Context management for AI SDK agents. Prunella keeps a conversation within a token limit: it prunes large old tool results to placeholders, writes observations that replace older messages, and rewrites the observations into a reflection when they grow. Your application stores the state through two storage hooks.

## Contents

- [Install](#install)
- [Usage](#usage)
- [How it works](#how-it-works)
  - [Budget ladder](#budget-ladder)
  - [Observations and reflections](#observations-and-reflections)
  - [Pruning](#pruning)
  - [Fit](#fit)
  - [Rendered context](#rendered-context)
- [Storage](#storage)
- [Background jobs](#background-jobs)
- [Options](#options)
- [Evaluation](#evaluation)
- [Development](#development)

## Install

```bash
bun add prunella @tokenxl/count
```

## Usage

```ts
import { createUsageEstimator } from "@tokenxl/count";
import { Prunella } from "prunella";

const prunella = new Prunella({
	estimator: createUsageEstimator("anthropic/claude-sonnet-5.5"),
	storage, // see Storage
	model: memoryModel, // writes observations and reflections
	limit: 150_000, // tokens of the whole request
});

const { messages, memoryEnd } = await prunella.prepare({
	messages: conversation,
	tools: myTools, // optional. Prunella only counts their tokens.
	instructions: myInstructions, // optional. Prunella only counts their tokens.
	sessionId: "session-1",
	config: undefined, // passed to storage and hooks
});

await generateText({
	model,
	instructions: myInstructions,
	messages,
	tools: { ...myTools, ...prunella.tools },
});
```

`estimator` counts tokens. Make it with `createUsageEstimator` from [`@tokenxl/count`](https://github.com/isaacwasserman/tokenx/tree/main/packages/count), with the profile of the model that gets the messages.

`prunella.tools` holds `recall`. It returns the original content of a pruned or cut part, or the original messages of an observations or reflection record. Long content comes in pages of about a quarter of `limit`; the agent passes `offset` to read the next page. Send it with every request. Token counts always include it.

`prepare({ mode: "read" })` renders the stored memory and changes nothing.

## How it works

Each `prepare` loads the session's state, makes a plan with no I/O, commits the plan's events, runs the jobs that the request needs, and renders. The plan is a pure function of the messages, the state, and the time, so it is tested with no model.

### Budget ladder

Thresholds are fractions of `limit`. The cheapest step comes first.

| Step | When | What |
| --- | --- | --- |
| Observe early | The request, with every prunable part pruned, reaches `observeEarly` (0.6), and unobserved compactable parts reach `observeEvery` (0.1) | A background job writes an observation. It waits as `ready`. While pruning alone can keep the request small, no model call is spent. |
| Prune | The request reaches `prune.at` (0.75) | Ready records activate, and the oldest prunable parts become placeholders until the request is at `prune.to` (0.5). All changes are made in the same step, so the prompt cache misses once. |
| Activate or observe | The request reaches `observe` (0.85) | Ready observations activate. With none ready, the turn writes one. |
| Reflect early | Active records reach `reflectEarly` (0.12) | A background job rewrites them into one reflection. |
| Reflect | Active records reach `reflect` (0.2) | A ready reflection activates. With none ready, the turn writes one. |
| Fit | The request is over `limit` | The oldest parts become placeholders for this request only. No model call. |

### Observations and reflections

- An observation covers parts that no other record covers. The observer reads the original parts, not placeholders, and gets the earlier records as context. It does not change them. So the rendered messages before a new record stay the same, and a prompt cache that ends there stays valid.
- The observer gets a part that is already pruned by name only, so it does not read large tool results again. `recall` on the record still returns them.
- The observer writes one line for each observation, with a priority mark (🔴, 🟡, 🟢, or ✅), exact values, "X is now Y (was Z)" for changed values, date lines, and absolute dates.
- Each observation holds the current task. Only the task of the last record is rendered, right after it.
- A reflection replaces the active records that it rewrites. Records written after it started stay. A reflection that is not smaller than its input fails.
- An observation covers the oldest continuous run of unobserved compactable parts. The run stops at a part that is held or may not be compacted, such as the latest user message, so each record renders where its parts were. The latest user message is never compacted or pruned, and parts newer than `keepRecent` are kept.
- A tool call and its result are observed together or not at all.

### Pruning

Pruning is selective: only parts that `canPrune` accepts (default: tool results) of at least `minPruneTokens` (default 200), older than `keepRecent`. A pruned part stays pruned until a record covers it, so the rendered messages change only when more parts are pruned, and `prune.to` leaves space before the next prune.

### Fit

If the request is still over `limit` (for example, because the model that writes memory failed, or one part is larger than the limit), Prunella cuts parts for this request only, with no model call:

1. The oldest parts become placeholders. The latest user message and the last message are kept.
2. If the request is still over `limit`, the largest parts that are left, those two included, are cut to their start, with a note that tells the agent how to read the rest with `recall`.

The request is over `limit` only when the instructions and tools alone are.

### Rendered context

Records render where their first part was, as `<observations id="...">` or `<reflection id="...">` user messages, followed by `<current-task>`. `memoryEnd` is the index after the memory messages: the messages before it change only when a record activates, so it is a good place for a cache point.

## Storage

Prunella stores one `MemoryState` for each session, with a version for compare-and-set:

```ts
const storage: MemoryStorage<Config> = {
	load: async ({ sessionId, config }) => {
		// return { state, version } or undefined
	},
	save: async ({ sessionId, config, state, expectedVersion }) => {
		// save only when the stored version is expectedVersion (or nothing is
		// stored and expectedVersion is undefined); return false otherwise
	},
};
```

A state is JSON. One row with a `jsonb` column and an integer version is enough. Every change is an event that `applyMemoryEvent` applies. When `save` returns false, Prunella loads the state again and applies the same events again. An event that no longer fits (a claim of parts that another run took, or an activation whose inputs changed) is skipped. So several runs and processes can share a session.

A state names message parts by ID. An ID comes from the part's content and its place in the conversation, so it stays the same from one request to the next. To find the part that an ID names, call `identifyParts(messages)`: it returns the IDs that `prepare` gives the messages, by message and part index. When the instance has `getMessageDate`, pass it too.

## Background jobs

A job is plain data: an observation carries its transcript and prior observations, and a reflection carries the records it rewrites. A job first claims its record. A claim of parts or records that another run holds is rejected, so the same work never runs twice. A claim that is not finished within `leaseMs` (10 minutes) is released. A job that fails marks its record `failed`. No new job of the same kind starts until `retryAfterMs` (5 minutes) has passed, so a model that is down is not called on every step.

By default, `schedule` runs a job in this process and gives the promise to `waitUntil`. With a job queue, send the job to the queue and run it in the worker:

```ts
const prunella = new Prunella({
	// ...
	schedule: (job, config) => queue.send("prunella", { job, config }),
});

// in the worker
await prunella.runJob(job, config);
```

When the turn needs a record that a job of the same instance is writing, it waits for that job. It does not wait for a job in another process: it renders without that record, and fit keeps the request within `limit`.

`hooks.onJob` fires with `started`, `finished`, `failed`, or `skipped`. `background` is true for a job that the turn does not wait for, so you can show that memory work is in progress.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `limit` | required | Tokens of the whole request. |
| `model` or `writer` | required | The model that writes memory, or a `MemoryWriter` with your own `observe` and `reflect`. |
| `thresholds` | see the ladder | Fractions of `limit`. |
| `keepRecent` | 20% of `limit` in tokens | A part age: `{ turns }`, `{ steps }`, `{ messages }`, or `{ tokens }`. |
| `canCompact` | every part | Parts that may be observed. |
| `canPrune` | tool results | Parts that may be pruned. |
| `minPruneTokens` | 200 | Smaller parts are not pruned. |
| `minObserveTokens` | 1000 | Fewer unobserved tokens are not observed in the turn. |
| `instructions` | none | Added to the observer and reflector prompts. |
| `getMessageDate` | none | The time a message was sent. Observations are dated with it, and each user message on a new day starts with a date line such as `[2026-11-02, Monday]`, so the agent can resolve relative dates in messages that no observation covers. The line never changes, so it does not break the prompt cache. Without it, the observer uses the time of the observation. |
| `leaseMs`, `retryAfterMs` | 10 min, 5 min | See Background jobs. |
| `schedule`, `waitUntil` | in process | See Background jobs. |
| `hooks.onJob` | none | Job progress. |

## Evaluation

`bun eval/run.ts [limit]` runs synthetic conversations through Prunella one step at a time, with Claude Haiku 5.5 on Amazon Bedrock as the memory model and as the agent. It asks questions about details from early in each conversation, and compares the answers with answers from the full conversation. It needs AWS credentials (`AWS_PROFILE`, default `ottoguard-dev`).

`bun eval/cost.ts [limit]` replays the same conversations one agent step at a time and compares the cost of the full conversation, Prunella 0.3.0 with its rolling summary, and this version, with an ideal prompt cache.

`bun eval/big-turn.ts` runs single large turns (many steps, one huge tool result, one huge user message) with a fake memory model, and reports whether any request goes over the limit.

## Development

```bash
bun install
bun test
bun run typecheck
bun run lint
```
