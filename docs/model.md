# Timing contract and extensions

## Inputs

**Machine** in atlas.py is the configuration schema. **configs/study.json** sets shared fields and per-variant overrides. All latencies and resource counts are positive integers in model ticks or slots. Set counts and associativity are independent. The sector is the cache allocation, coalescing and miss tracking unit. Each operation uses aligned four-byte words. CTA capacity is the minimum of warp, register and scratch limits rounded down in whole blocks. Register use defaults to 32 per lane, shared storage to 4096 bytes per block. Override these through simulate(grid,machine,policy,regs,shared).

An external trace is a JSON list of blocks, each a list of warps, each a nonempty list of operations. All blocks have the same warp count. All warps of one block execute the same number of barriers. There is no requirement that barrier arrival times match.

```json
[[[
  {"kind":"ld","dst":1,"addresses":[0,4,8,12]},
  {"kind":"alu","dst":2,"src":[1],"active":4},
  {"kind":"bar"}
]]]
```

A load lists one byte address per active lane. An ALU operation has a destination, optional source register indices and optional active count. Zero defaults to full width. Barriers drain prior completions and release the whole block after its last arrival. Control divergence is represented by explicit per-warp instructions and active counts. There are no values, stores, control-flow execution, or data races in the trace language.

## Event order

1. At tick t, settle all memory fills due by t. Admit new CTAs to the statically assigned SM when a completed block releases resources. Blocks distribute by ID modulo SM count. SMs are visited in index order. This is a deterministic tie break for simultaneous bank requests.
2. A scoreboard checks RAW and WAW readiness. Each resident warp exposes one head instruction. ALU and load launch capacity are separate and bounded by total issue width. A barrier consumes a slot. ALU latency is pipelined. At most one issue per warp per tick is possible.
3. Coalesce lane addresses in first-seen sector order. A private set-associative LRU L1 can hit or merge a pending sector. A new miss requires a free MSHR. Shared L2 hits and in-flight merges precede bank scheduling. A DRAM miss reserves its bank at max(current tick, bank availability). The next reservation is separated by bank_interval. End-to-end hit and miss latencies are alternatives, not additive stages. L2 has unlimited miss entries. Hits and coalescer fanout within a launch have no separate port limit.
4. If a load cannot complete admission, it retains the remaining suffix. A partial issue consumes a slot. An attempt with zero admitted sectors consumes no slot. A blocked warp sleeps until its earliest local pending fill. An admitted suffix does not recount previous sectors. The destination becomes available at the last response. A barrier or retirement waits for all outstanding work. The simulation skips globally idle ticks when no instruction issued.
5. A trace log row records tick, SM, global warp ID, warp PC, operation and remaining sector count. A PC may appear repeatedly during replay. IPC counts completed instruction admissions per grid tick. Utilization counts consumed issue slots over all SM ticks and includes partial admissions. Barrier wait is summed across warps. Retry counts include zero-progress attempts, potentially several per tick across distinct warps.

## Scheduling experiments

Round robin chooses the next global warp ID after the most recent grant on that SM. Greedy retains the last issuer, then favors low IDs. Pressure uses a per-warp exponentially smoothed sector count initialized to four and updated half-and-half when a load starts. Above the configured MSHR threshold it prefers cheaper requests, assigning nonloads zero cost. Rescue prefers blocks with more peers at a barrier. Joint uses that priority first and pressure second. Drain uses only the presence of an outstanding suffix. The last four policies include a ready-age override. Age excludes scoreboard and resource sleep. These are behavioral schedulers. The sorting logic has no modeled hardware area or clock cost.

Add workloads by returning lists of Op objects from workload, or exporting the trace format. Change arbitration at rank and add a CLI policy. A new memory model should preserve per-sector accounting and completion order. Use tests for single-warp latency, independent overlap, LRU, merging, a one-entry MSHR, terminal barriers and oversubscription before running sweeps. A production-oriented extension should introduce finite L2 queues, stores, partitions, bank conflicts in shared memory and real instruction traces.
