# Queue-driven NLLB-200 Translation Worker (GPU-aware, formatting-safe)

**Problem**
Translate user-generated text reliably at scale; keep async; keep formatting

**Constraints**
Large model, GPU memory variability, long texts, mixed languages, queue timeouts

**Architecture**
1. RabbitMQ task queue + GPU translation worker + reply queue.
2. Worker uses threadpool to avoid blocking IO thread.
3. NLLB-200 loads once, warms up, selects best GPU.

**Key decisions**
1. Queue-driven async boundary (decouples producer and worker)
2. ThreadPool offload (protects heartbeats / connection stability)
3. Token-budget batching (throughput + GPU safety)
4. Formatting protection (correctness > raw translation)

**Reliability**
1. ACK only after successful publish
2. NACK with requeue on failure
3. Exit-on-fatal reconnect strategy so container orchestrator restarts cleanly

**Performance**
1. GPU auto-select by free memory
2. Warmup to reduce first-job latency
3. Mixed precision + batching for throughput

**Results**
1. Provide what you can measure; if not, add “What I measured / would measure”:
2. job latency p50/p95
3. tokens/sec
4. GPU VRAM usage

**Tradeoffs**
1. RabbitMQ vs Kafka
2. Threadpool vs async inference server (Triton, vLLM-style)
3. One worker per GPU vs multi-tenant GPU sharing
4. queue depth / lag
5. error rate + retry rate

