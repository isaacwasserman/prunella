---
"prunella": patch
---

Each part gets a unique ID. Before, two parts with the same content and the same neighbors (for example two runs of empty reasoning parts in one message) got the same ID, and walking a summary span over them never ended. A repeated identity now gets its occurrence number, and the first occurrence keeps its ID, so stored summaries still resolve. `getPartIdsInSpan` walks by position, so it always ends.
