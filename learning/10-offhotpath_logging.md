# Off-Hot-Path Request Logging: Technique and Why

## The core idea

`logging.py` (`RequestLogService`) persists request/response records to the database **without slowing down the request**. The request handler only enqueues a record and returns immediately. A background worker drains the queue and writes to Postgres in batches.

## Technique: bounded async queue + background batch worker

| Piece | What it is | What it does |
|-------|-----------|--------------|
| `asyncio.Queue(maxsize=1000)` | Bounded in-memory queue | Holds `RequestLogRecord`s until the worker writes them. Bounded so memory can't grow forever. |
| Background worker task (`_run`) | Single `asyncio.Task` | Loops forever, pulling records off the queue, batching them, and writing to the DB. |
| Batch writer (`_write`) | Writes `batch_size` (100) rows at a time | Fewer DB round-trips than one INSERT per request. |
| Flush interval (`0.5s`) | Timer | Forces a partial batch write even if `batch_size` isn't reached, so logs don't sit forever during low traffic. |
| Drop-oldest on full | Backpressure strategy | When the queue is full, the oldest record is discarded and the new one is enqueued. The request path is **never blocked**. |

## Why it is built this way

### 1. Database latency must not add to user-facing latency
A database write can take 5 ms normally but spike to 2 seconds during a maintenance window or network blip. If logging happened inline on the request path, every user would feel that spike. By enqueueing to an in-memory queue (a sub-microsecond operation), the request finishes fast regardless of DB health.

### 2. Bounded queue = predictable memory
An unbounded queue would grow without limit during a DB outage, eventually Out of memory the process. Capping it at `max_queue` means memory usage is predictable. When full, the service drops the **oldest** record (not the newest) because the oldest is least relevant and dropping it makes room for current traffic.

### 3. Batching = cheaper DB writes
One `INSERT` per request means one round-trip per request. Writing 100 rows in one transaction amortizes the connection and transaction overhead, reducing load on Postgres.

### 4. Survive DB outages
`_write` swallows database exceptions (`except Exception: log and continue`). If Postgres is down, the worker logs a warning, drops the batch, and keeps running. When the DB comes back, new records flow normally. The request path never fails because logging is down.

### 5. Graceful shutdown
`stop()` sets `_stopping = True`, flushes pending records, sends a `_STOP` sentinel, and awaits the worker. No records are lost on a clean shutdown.

## Learn from this pattern

- **Separate the fast path from the slow path.** If something doesn't need to happen before the response is sent, move it off the critical path.
- **Bound your buffers.** Unbounded queues are a memory bomb. Decide what happens when full: block, drop newest, or drop oldest.
- **Batch for throughput.** Batching turns many small expensive operations into fewer large efficient ones.
- **Fail independently.** The logging subsystem must be able to fail without taking down the primary feature (answering LLM requests).
- **Use asyncio primitives deliberately.** `asyncio.Event` for idle signaling, sentinels (`_STOP`, `_FLUSH`) for control messages, and `asyncio.wait` with `FIRST_COMPLETED` to wake on either a queue item or a timer.


##  Limitation: no per-user log guarantees
The queue is a **single global FIFO buffer**. It does not track which user a record belongs to, so when it's full:
- Oldest record (e.g., User A's request) is dropped.
- Newest record (e.g., User B's request) is added.
This means User A can lose their log entry while User B's is kept. It is not fair per user.
Why accept it? System stability is prioritized over per-user log completeness:
- Unbounded queue: memory grows forever → OOM crash → everyone loses service
- Block when full: User B waits → defeats the off-hot-path purpose
- Drop newest: you lose the request happening right now
- Drop oldest: you lose some history, but the gateway stays up

Per-user guarantees would require per-user queues with individual limits — more complex, and still doesn't prevent OOM with thousands of users. The global bounded queue is the simpler, safer default.

The drop counter **llm_request_logs_dropped_total** in gateway/app/services/logging.py lets operators monitor how much history is being lost.

## Related code

- `gateway/app/services/logging.py` — `RequestLogService`, `RequestLogRecord`, `_run`, `enqueue`, `_write`, `_next_item`
- Called from the API handler after a request completes: `log_service.enqueue(RequestLogRecord.from_exchange(request, response))`
