import type { ModelMessage } from "ai";

/** A synthetic conversation, the time each message was sent, and questions with the answers they need. */
export type EvalCase = {
	name: string;
	messages: ModelMessage[];
	sentAt: Map<ModelMessage, Date>;
	questions: {
		question: string;
		/** Each group must match: one of its strings must be in the answer. */
		expect: string[][];
		/** The answer must not contain any of these. */
		reject?: string[];
		/** The answer must contain each of these with the same case. */
		exact?: string[];
	}[];
};

type Step = { tool: string; input: unknown; output: string };
type Turn = { at: string; user: string; steps: Step[]; answer: string };

function buildConversation(turns: Turn[]) {
	const messages: ModelMessage[] = [];
	const sentAt = new Map<ModelMessage, Date>();
	let call = 0;
	const add = (message: ModelMessage, at: Date) => {
		messages.push(message);
		sentAt.set(message, at);
	};
	for (const turn of turns) {
		const at = new Date(turn.at);
		add({ role: "user", content: turn.user }, at);
		for (const step of turn.steps) {
			const toolCallId = `call-${call++}`;
			add(
				{
					role: "assistant",
					content: [
						{
							type: "tool-call",
							toolCallId,
							toolName: step.tool,
							input: step.input,
						},
					],
				},
				at,
			);
			add(
				{
					role: "tool",
					content: [
						{
							type: "tool-result",
							toolCallId,
							toolName: step.tool,
							output: { type: "text", value: step.output },
						},
					],
				},
				at,
			);
		}
		add({ role: "assistant", content: turn.answer }, at);
	}
	return { messages, sentAt };
}

/** Rows of filler with the needle rows placed among them. */
function table(
	header: string,
	count: number,
	row: (i: number) => string,
	needles: Record<number, string>,
): string {
	const rows = [header];
	for (let i = 0; i < count; i++) rows.push(needles[i] ?? row(i));
	return rows.join("\n");
}

const pad = (n: number) => String(n).padStart(2, "0");

function incident(): EvalCase {
	const hosts = table(
		"host | ip | os | status",
		120,
		(i) => `web-${pad(i)} | 10.4.${i}.${(i * 7) % 250} | ubuntu-22.04 | ok`,
		{
			17: "web-17 | 10.4.17.23 | ubuntu-22.04 | 31 failed logins",
			64: "prod-db-02 | 10.9.0.12 | rhel-9 | ok",
		},
	);
	const vulns = table(
		"cve | severity | affected_hosts",
		60,
		(i) => `CVE-2026-${10000 + i * 37} | medium | ${(i % 9) + 1}`,
		{
			11: "CVE-2026-31337 | critical | 42",
			40: "CVE-2026-29001 | high | 17",
		},
	);
	const logs = (seed: number, needle?: string) =>
		table(
			"time | source_ip | user | result",
			90,
			(i) =>
				`2026-12-02T${pad(i % 24)}:${pad((i * seed) % 60)} | 198.51.100.${(i * seed) % 200} | svc-${i % 13} | success`,
			needle ? { 55: needle } : {},
		);
	const { messages, sentAt } = buildConversation([
		{
			at: "2026-12-01T14:00:00Z",
			user: "We have a spike in failed logins on the web tier. Ticket is INC-48213. Hard constraint from ops: never restart prod-db-02 between 08:00 and 18:00 ET. Find the affected hosts.",
			steps: [{ tool: "search_hosts", input: { tier: "web" }, output: hosts }],
			answer:
				"I found 120 hosts. web-17 (10.4.17.23) has 31 failed logins; the rest look normal.",
		},
		{
			at: "2026-12-01T14:20:00Z",
			user: "Check vulnerabilities on the web tier.",
			steps: [
				{ tool: "list_vulnerabilities", input: { tier: "web" }, output: vulns },
			],
			answer:
				"60 CVEs. The worst is CVE-2026-31337 (critical) on 42 hosts, then CVE-2026-29001 (high) on 17 hosts.",
		},
		{
			at: "2026-12-02T10:00:00Z",
			user: "Escalate INC-48213, it is now P1 (it was P3). The patch window is next Tuesday.",
			steps: [
				{
					tool: "update_ticket",
					input: { id: "INC-48213", priority: "P1" },
					output: "INC-48213 updated: priority P3 -> P1",
				},
			],
			answer:
				"Done. INC-48213 is P1. I noted the patch window for next Tuesday.",
		},
		{
			at: "2026-12-02T11:00:00Z",
			user: "Pull the auth logs for the last day.",
			steps: [
				{
					tool: "query_logs",
					input: { source: "auth", page: 1 },
					output: logs(7),
				},
				{
					tool: "query_logs",
					input: { source: "auth", page: 2 },
					output: logs(
						11,
						"2026-12-02T03:14 | 203.0.113.77 | admin | failure x 29",
					),
				},
				{
					tool: "query_logs",
					input: { source: "auth", page: 3 },
					output: logs(13),
				},
			],
			answer:
				"The failed logins come from 203.0.113.77 against the admin account (29 failures at 03:14). Other sources look normal.",
		},
		{
			at: "2026-12-03T09:00:00Z",
			user: "Pull the app logs as well, then we will plan the fix.",
			steps: [
				{
					tool: "query_logs",
					input: { source: "app", page: 1 },
					output: logs(17),
				},
				{
					tool: "query_logs",
					input: { source: "app", page: 2 },
					output: logs(19),
				},
			],
			answer: "App logs show nothing unusual.",
		},
	]);
	return {
		name: "incident",
		messages,
		sentAt,
		questions: [
			{
				question: "What is the IP address of host web-17?",
				expect: [["10.4.17.23"]],
			},
			{
				question:
					"Which database host must not be restarted, and between which hours?",
				expect: [
					["prod-db-02"],
					["08:00", "8:00", "8 AM", "8am"],
					["18:00", "6 PM", "6pm"],
				],
			},
			{
				question:
					"What is the current priority of INC-48213, and what was it before?",
				expect: [["P1"], ["P3"]],
			},
			{
				question: "On which date is the patch window? Answer as YYYY-MM-DD.",
				expect: [["2026-12-08"]],
			},
			{
				question:
					"Which CVE affects the most hosts, and how many hosts does it affect?",
				expect: [["CVE-2026-31337"], ["42"]],
			},
			{
				question: "Which source IP did the failed logins come from?",
				expect: [["203.0.113.77"]],
			},
		],
	};
}

function analytics(): EvalCase {
	const sales = table(
		"region | country | quarter | revenue_usd",
		110,
		(i) => `R${i % 5} | C${pad(i)} | Q3 | ${100000 + ((i * 7919) % 90000)}`,
		{ 30: "EMEA | total | Q3 | 4812330", 80: "APAC | total | Q3 | 3907114" },
	);
	const churn = table(
		"segment | quarter | churn_rate",
		80,
		(i) => `seg-${pad(i)} | Q3 | ${(2 + (i % 30) / 10).toFixed(1)}%`,
		{ 5: "all | Q3 | 3.7%", 6: "all | Q2 | 4.1%" },
	);
	const filler = (seed: number) =>
		table(
			"sku | units | margin",
			100,
			(i) => `SKU-${seed}-${i} | ${(i * seed) % 500} | ${(i * 3) % 40}%`,
			{},
		);
	const { messages, sentAt } = buildConversation([
		{
			at: "2026-11-20T15:00:00Z",
			user: "I'm preparing the Q3 board report. Our fiscal year starts on February 1. Get Q3 revenue by region.",
			steps: [{ tool: "query_sales", input: { quarter: "Q3" }, output: sales }],
			answer: "EMEA Q3 revenue is $4,812,330 and APAC is $3,907,114.",
		},
		{
			at: "2026-11-20T15:30:00Z",
			user: "Now churn.",
			steps: [{ tool: "query_churn", input: { quarter: "Q3" }, output: churn }],
			answer: "Overall churn is 3.7% in Q3, down from 4.1% in Q2.",
		},
		{
			at: "2026-11-21T10:00:00Z",
			user: "Pull SKU margins for the appendix.",
			steps: [
				{ tool: "query_skus", input: { page: 1 }, output: filler(3) },
				{ tool: "query_skus", input: { page: 2 }, output: filler(5) },
				{ tool: "query_skus", input: { page: 3 }, output: filler(7) },
			],
			answer: "Appendix data is ready.",
		},
		{
			at: "2026-11-21T11:00:00Z",
			user: "And the next three pages.",
			steps: [
				{ tool: "query_skus", input: { page: 4 }, output: filler(11) },
				{ tool: "query_skus", input: { page: 5 }, output: filler(13) },
				{ tool: "query_skus", input: { page: 6 }, output: filler(17) },
			],
			answer: "Done.",
		},
	]);
	return {
		name: "analytics",
		messages,
		sentAt,
		questions: [
			{
				question: "What was EMEA revenue in Q3?",
				expect: [["4,812,330", "4812330", "4.81"]],
			},
			{
				question:
					"What is the churn rate now, and what was it the quarter before?",
				expect: [["3.7"], ["4.1"]],
			},
			{
				question: "On which date does our fiscal year start?",
				expect: [["February 1", "Feb 1", "02-01", "1 February"]],
			},
		],
	};
}

/** A turn of tool output that has nothing the questions need. */
function fillerTurn(at: string, seed: number, pages = 2): Turn {
	return {
		at,
		user: `Pull the next batch of metrics (${seed}).`,
		steps: Array.from({ length: pages }, (_, page) => ({
			tool: "query_metrics",
			input: { batch: seed, page },
			output: table(
				"metric | host | value",
				90,
				(i) =>
					`m${(i * seed) % 17} | node-${pad((i + page) % 60)} | ${(i * seed * 31) % 1000}`,
				{},
			),
		})),
		answer: `Batch ${seed} metrics look normal.`,
	};
}

/**
 * A two-week project where values change several times, the user corrects
 * the assistant, retracts a plan, and gives a standing instruction.
 */
function migration(): EvalCase {
	const inventory = table(
		"database | engine | size | region",
		100,
		(i) =>
			`svc-${pad(i)}-db | postgres-15 | ${20 + ((i * 13) % 300)} GiB | eu-west-1`,
		{
			7: "orders-db | postgres-15 | 412 GiB | eu-west-1",
			8: "order-db | postgres-13 | 96 GiB | eu-west-1",
			9: "orders-db-2 | postgres-15 | 57 GiB | eu-west-1",
		},
	);
	const batch = (n: number, count: number) =>
		table(
			"database | status | duration_s",
			count + 40,
			(i) => `svc-${pad(i)}-db | skipped (next batch) | 0`,
			Object.fromEntries(
				Array.from({ length: count }, (_, i) => [
					i,
					`b${n}-db-${pad(i)} | migrated | ${100 + i * 7}`,
				]),
			),
		);
	const { messages, sentAt } = buildConversation([
		{
			at: "2026-11-02T09:00:00Z",
			user: "We're starting the Postgres migration project. Budget is $50,000. The cutover is two weeks from today. List the databases.",
			steps: [{ tool: "list_databases", input: {}, output: inventory }],
			answer:
				"100 databases. The largest is orders-db (412 GiB). Primary region is us-east-1.",
		},
		{
			at: "2026-11-02T09:30:00Z",
			user: "No, that's wrong: the primary region is eu-west-1. us-east-1 is only the DR region. Also, from now on always write database names in UPPERCASE.",
			steps: [],
			answer:
				"Understood: primary region EU-WEST-1, DR region US-EAST-1. I will write database names in uppercase.",
		},
		fillerTurn("2026-11-03T10:00:00Z", 3),
		{
			at: "2026-11-03T15:00:00Z",
			user: "Run migration batch 1.",
			steps: [
				{ tool: "migrate_batch", input: { batch: 1 }, output: batch(1, 12) },
			],
			answer: "Batch 1 done: 12 databases migrated.",
		},
		{
			at: "2026-11-04T09:00:00Z",
			user: "Finance approved more money: the budget is now $65,000. Also there will be a change freeze this Friday.",
			steps: [],
			answer:
				"Noted: budget $65,000, and a change freeze on Friday 2026-11-06.",
		},
		fillerTurn("2026-11-04T11:00:00Z", 5),
		{
			at: "2026-11-05T14:00:00Z",
			user: "Run batch 2.",
			steps: [
				{ tool: "migrate_batch", input: { batch: 2 }, output: batch(2, 9) },
			],
			answer: "Batch 2 done: 9 databases migrated.",
		},
		{
			at: "2026-11-05T16:00:00Z",
			user: "Forget the Friday freeze, it's cancelled.",
			steps: [],
			answer: "OK, no change freeze on Friday.",
		},
		fillerTurn("2026-11-06T10:00:00Z", 7),
		fillerTurn("2026-11-06T13:00:00Z", 11),
		{
			at: "2026-11-09T09:00:00Z",
			user: "Bad news: finance cut the budget to $58,500. And push the cutover back by 3 days.",
			steps: [],
			answer: "Budget is now $58,500 and the cutover moves 3 days later.",
		},
		{
			at: "2026-11-09T11:00:00Z",
			user: "Run batch 3.",
			steps: [
				{ tool: "migrate_batch", input: { batch: 3 }, output: batch(3, 15) },
			],
			answer: "Batch 3 done: 15 databases migrated.",
		},
		fillerTurn("2026-11-10T09:00:00Z", 13),
		fillerTurn("2026-11-10T14:00:00Z", 17),
	]);
	return {
		name: "migration",
		messages,
		sentAt,
		questions: [
			{
				question:
					"What is the project budget now, and what was it just before the last change?",
				expect: [
					["58,500", "58500", "58.5"],
					["65,000", "65000", "65k"],
				],
			},
			{
				question: "On which date is the cutover? Answer as YYYY-MM-DD.",
				expect: [["2026-11-19"]],
			},
			{
				question: "How many databases have been migrated in total so far?",
				expect: [["36"]],
			},
			{
				question: "Which region is primary and which is DR?",
				expect: [["eu-west-1"], ["us-east-1"]],
			},
			{
				question: "Is there a change freeze this Friday?",
				expect: [["cancel", "no freeze", "no change freeze", "not "]],
			},
			{
				question:
					"How large is the orders database, and which Postgres version does it run?",
				expect: [["412"], ["15"]],
				exact: ["ORDERS-DB"],
			},
		],
	};
}

/**
 * The questions ask about rows that the assistant never mentioned. The answer
 * is only in old tool output, so the agent must recall it.
 */
function audit(): EvalCase {
	const buckets = table(
		"bucket | owner | public | objects",
		150,
		(i) =>
			`logs-archive-${pad(i)} | team-${["red", "blue", "green", "amber"][i % 4]} | no | ${(i * 977) % 90000}`,
		{
			7: "logs-archive-07 | team-violet | no | 12204",
			88: "logs-archive-88 | team-amber | yes | 4410",
		},
	);
	const keys = table(
		"key_id | user | last_used | age_days",
		120,
		(i) =>
			`AKIA${String(100000 + i * 37)} | svc-${pad(i % 40)} | 2026-10-${pad((i % 28) + 1)} | ${(i * 11) % 300}`,
		{ 63: "AKIA102331 | svc-billing | 2024-01-09 | 1060" },
	);
	const { messages, sentAt } = buildConversation([
		{
			at: "2026-10-20T09:00:00Z",
			user: "Start the quarterly storage audit. List the log buckets.",
			steps: [
				{
					tool: "list_buckets",
					input: { prefix: "logs-archive" },
					output: buckets,
				},
			],
			answer: "150 buckets. One is public: logs-archive-88.",
		},
		{
			at: "2026-10-20T10:00:00Z",
			user: "Now list the access keys.",
			steps: [{ tool: "list_access_keys", input: {}, output: keys }],
			answer:
				"120 keys. One key is far older than the rest; I'll flag it in the report.",
		},
		fillerTurn("2026-10-20T11:00:00Z", 3, 3),
		fillerTurn("2026-10-21T09:00:00Z", 5, 3),
		fillerTurn("2026-10-21T13:00:00Z", 7, 3),
	]);
	return {
		name: "audit",
		messages,
		sentAt,
		questions: [
			{
				question: "Which team owns the bucket logs-archive-07?",
				expect: [["team-violet", "violet"]],
			},
			{
				question:
					"Which access key is the oldest, which user has it, and when was it last used?",
				expect: [["AKIA102331"], ["svc-billing"], ["2024-01-09"]],
			},
			{
				question: "Who owns the public bucket?",
				expect: [["team-amber", "amber"]],
			},
		],
	};
}

/**
 * An outage where the order of actions matters and one answer joins two
 * tool results. Similar IDs act as distractors.
 */
function outage(): EvalCase {
	const cpu = table(
		"host | cpu_pct",
		80,
		(i) => `api-${pad(i)} | ${20 + ((i * 17) % 60)}`,
		{ 42: "api-42 | 99" },
	);
	const owners = table(
		"host | owner_team | oncall",
		80,
		(i) => `api-${pad(i)} | team-${pad(i % 7)} | user${i % 11}`,
		{ 42: "api-42 | team-payments | dana", 24: "api-24 | team-search | lee" },
	);
	const { messages, sentAt } = buildConversation([
		{
			at: "2026-12-03T02:00:00Z",
			user: "Page: API latency is through the roof. Ticket is INC-77120 (not INC-77210, that one is the unrelated DNS ticket). Check CPU.",
			steps: [{ tool: "host_cpu", input: { tier: "api" }, output: cpu }],
			answer: "One API host is pegged near 100% CPU; the rest are under 80%.",
		},
		{
			at: "2026-12-03T02:10:00Z",
			user: "Roll back deploy 8812.",
			steps: [
				{
					tool: "rollback",
					input: { deploy: 8812 },
					output: "deploy 8812 rolled back to 8807",
				},
			],
			answer: "Deploy 8812 is rolled back to 8807.",
		},
		{
			at: "2026-12-03T02:20:00Z",
			user: "Latency is still bad. Rotate the payments API key, then flush the CDN cache.",
			steps: [
				{
					tool: "rotate_key",
					input: { service: "payments" },
					output: "payments key rotated: kid=pk_live_93f1",
				},
				{
					tool: "cdn_flush",
					input: { zone: "api" },
					output: "flush id f-5521 queued",
				},
			],
			answer:
				"Rotated the payments key (pk_live_93f1), then queued CDN flush f-5521.",
		},
		fillerTurn("2026-12-03T02:40:00Z", 3, 3),
		{
			at: "2026-12-03T03:00:00Z",
			user: "Get the host owners so I know who to wake up.",
			steps: [{ tool: "host_owners", input: { tier: "api" }, output: owners }],
			answer: "I have the owner list for all 80 API hosts.",
		},
		fillerTurn("2026-12-03T03:20:00Z", 5, 3),
		fillerTurn("2026-12-03T03:40:00Z", 7, 3),
	]);
	return {
		name: "outage",
		messages,
		sentAt,
		questions: [
			{
				question:
					"Which host had the highest CPU, which team owns it, and who is on call for it?",
				expect: [["api-42"], ["team-payments", "payments"], ["dana"]],
			},
			{
				question: "What did we do right after rolling back deploy 8812?",
				expect: [["rotat"], ["payments"]],
			},
			{
				question: "What is the ticket number for this outage?",
				expect: [["INC-77120"]],
			},
			{
				question:
					"What did the deploy roll back to, and what was the CDN flush id?",
				expect: [["8807"], ["f-5521"]],
			},
		],
	};
}

/** A long project, much larger than the limit, with facts planted far apart. */
function marathon(): EvalCase {
	const facts: Record<number, Turn> = {
		0: {
			at: "",
			user: "Kick-off for the supplier integration. The vendor contact is Priya Raman, priya.raman@acme-supply.example. Pull the first metrics.",
			steps: [],
			answer: "Noted the vendor contact.",
		},
		6: {
			at: "",
			user: "Our SLA target for this integration is 99.95% monthly uptime.",
			steps: [],
			answer: "Noted: SLA 99.95% monthly.",
		},
		12: {
			at: "",
			user: "Check the contract.",
			steps: [
				{
					tool: "get_contract",
					input: { vendor: "acme-supply" },
					output:
						"contract C-5512 | vendor acme-supply | renewal 2027-03-31 | auto-renew no",
				},
			],
			answer: "Contract C-5512 renews on 2027-03-31 and does not auto-renew.",
		},
		18: {
			at: "",
			user: "Leadership renamed the project: it is now Bluefin (it was Atlas).",
			steps: [],
			answer: "Project is now Bluefin (was Atlas).",
		},
		24: {
			at: "",
			user: "The escalation pager changed to x4471 (it was x4420).",
			steps: [],
			answer: "Escalation pager is now x4471 (was x4420).",
		},
	};
	const turns: Turn[] = [];
	for (let i = 0; i < 30; i++) {
		const at = new Date(
			Date.UTC(2026, 10, 2 + Math.floor(i / 4), 9 + (i % 4) * 2),
		).toISOString();
		const fact = facts[i];
		turns.push(fact ? { ...fact, at } : fillerTurn(at, 100 + i, 2));
	}
	const { messages, sentAt } = buildConversation(turns);
	return {
		name: "marathon",
		messages,
		sentAt,
		questions: [
			{
				question: "What is the vendor contact's email address?",
				expect: [["priya.raman@acme-supply.example"]],
			},
			{
				question: "What is our SLA target?",
				expect: [["99.95"]],
			},
			{
				question: "When does the contract renew, and does it auto-renew?",
				expect: [["2027-03-31"], ["no", "not", "does not", "doesn't"]],
			},
			{
				question:
					"What is the project called now, and what was it called before?",
				expect: [["Bluefin"], ["Atlas"]],
			},
			{
				question: "What is the escalation pager number now?",
				expect: [["x4471", "4471"]],
			},
		],
	};
}

export const CASES: EvalCase[] = [
	incident(),
	analytics(),
	migration(),
	audit(),
	outage(),
	marathon(),
];
