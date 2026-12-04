/**
 * A record of compacted memory. An observation covers parts that no other
 * record covers. A reflection rewrites the active records in `replaces` and
 * covers all of their parts; its `partIds` are set when it is claimed.
 */
export type MemoryRecord = {
	id: string;
	kind: "observation" | "reflection";
	/**
	 * `claimed`: a job is writing it. `ready`: written, not yet rendered.
	 * `active`: rendered in place of its parts. `failed`: its job failed, and
	 * the same job is not claimed again until `retryAfterMs` has passed.
	 */
	status: "claimed" | "ready" | "active" | "failed";
	partIds: string[];
	replaces: string[];
	text: string;
	currentTask?: string;
	/** Epoch milliseconds of the last status change. */
	updatedAt: number;
};

/** What Prunella stores for each session. Change it only with `applyMemoryEvent`. */
export type MemoryState = {
	records: MemoryRecord[];
	/** Parts that are pruned. A part stays pruned until a record covers it. */
	pruned: string[];
};

export type MemoryEvent =
	| { type: "pruned"; partIds: string[] }
	| {
			type: "claimed";
			record: Pick<MemoryRecord, "id" | "kind" | "partIds" | "replaces">;
			at: number;
	  }
	| {
			type: "written";
			id: string;
			text: string;
			currentTask?: string;
			at: number;
	  }
	| { type: "activated"; id: string; at: number }
	| { type: "failed"; id: string; at: number }
	| { type: "released"; id: string };

export function createMemoryState(): MemoryState {
	return { records: [], pruned: [] };
}

/**
 * The state after the event, or `undefined` when the event does not fit the
 * state: a claim of parts or records that another record holds, a result for
 * a record that is gone, or an activation whose inputs changed.
 */
export function applyMemoryEvent(
	state: MemoryState,
	event: MemoryEvent,
): MemoryState | undefined {
	const find = (id: string) => state.records.find((record) => record.id === id);
	const replace = (id: string, change: Partial<MemoryRecord>) => ({
		...state,
		records: state.records.map((record) =>
			record.id === id ? { ...record, ...change } : record,
		),
	});

	switch (event.type) {
		case "pruned": {
			const pruned = new Set(state.pruned);
			const added = event.partIds.filter((id) => !pruned.has(id));
			if (added.length === 0) return undefined;
			return { ...state, pruned: [...state.pruned, ...added] };
		}
		case "claimed": {
			let { record } = event;
			if (find(record.id)) return undefined;
			if (record.kind === "observation") {
				if (record.partIds.length === 0) return undefined;
				const held = heldPartIds(state);
				if (record.partIds.some((id) => held.has(id))) return undefined;
			} else {
				const active = new Set(
					state.records
						.filter((other) => other.status === "active")
						.map((other) => other.id),
				);
				const replacedElsewhere = new Set(
					state.records
						.filter(
							(other) =>
								other.kind === "reflection" &&
								(other.status === "claimed" || other.status === "ready"),
						)
						.flatMap((other) => other.replaces),
				);
				if (
					record.replaces.length === 0 ||
					record.replaces.some(
						(id) => !active.has(id) || replacedElsewhere.has(id),
					)
				) {
					return undefined;
				}
				const replaced = new Set(record.replaces);
				record = {
					...record,
					partIds: state.records
						.filter((other) => replaced.has(other.id))
						.flatMap((other) => other.partIds),
				};
			}
			return {
				...state,
				records: [
					...state.records,
					{ ...record, status: "claimed", text: "", updatedAt: event.at },
				],
			};
		}
		case "written": {
			if (find(event.id)?.status !== "claimed") return undefined;
			return replace(event.id, {
				status: "ready",
				text: event.text,
				currentTask: event.currentTask,
				updatedAt: event.at,
			});
		}
		case "activated": {
			const record = find(event.id);
			if (!record || record.status !== "ready" || !canActivate(state, record)) {
				return undefined;
			}
			const covered = new Set(record.partIds);
			const replaced = new Set(record.replaces);
			return {
				records: state.records
					.filter((other) => !replaced.has(other.id))
					.map((other) =>
						other.id === record.id
							? { ...other, status: "active", updatedAt: event.at }
							: other,
					),
				pruned: state.pruned.filter((id) => !covered.has(id)),
			};
		}
		case "failed": {
			if (find(event.id)?.status !== "claimed") return undefined;
			return replace(event.id, { status: "failed", updatedAt: event.at });
		}
		case "released": {
			if (!find(event.id)) return undefined;
			return {
				...state,
				records: state.records.filter((record) => record.id !== event.id),
			};
		}
	}
}

/**
 * An observation activates when no active record covers its parts. A
 * reflection activates when every record it replaces is still active.
 */
export function canActivate(state: MemoryState, record: MemoryRecord): boolean {
	if (record.kind === "reflection") {
		const activeIds = new Set(
			state.records
				.filter((other) => other.status === "active")
				.map((other) => other.id),
		);
		return record.replaces.every((id) => activeIds.has(id));
	}
	const covered = coveredPartIds(state);
	return record.partIds.every((id) => !covered.has(id));
}

/** Parts that active records cover: rendered as memory. */
export function coveredPartIds(state: MemoryState): Set<string> {
	return new Set(
		state.records
			.filter((record) => record.status === "active")
			.flatMap((record) => record.partIds),
	);
}

/** Parts that a record holds, so no new observation may claim them. */
export function heldPartIds(state: MemoryState): Set<string> {
	return new Set(
		state.records
			.filter((record) => record.status !== "failed")
			.flatMap((record) => record.partIds),
	);
}

/** Apply events in order. Each rejected event is skipped. */
export function applyMemoryEvents(
	state: MemoryState,
	events: MemoryEvent[],
): { state: MemoryState; accepted: boolean[] } {
	const accepted: boolean[] = [];
	for (const event of events) {
		const next = applyMemoryEvent(state, event);
		accepted.push(next !== undefined);
		if (next) state = next;
	}
	return { state, accepted };
}
