# Phase 15 retrieval and answer evaluation

Benchmark `freshmind-rag-v1` was prepared in `scripts/rag_benchmark.py` before evaluation. It contains 54 questions: 36 knowledge questions with one expected authoritative source document each, and 18 deterministic routing cases including ambiguous and unsupported questions. The final ten knowledge questions form the declared holdout. The retrieval settings were not tuned against that subset. The corpus publication was incrementally updated after README and user-guide changes, and the identical benchmark was evaluated again without ranking changes.

Final active publication `68ebae15a396a7ae0a6a58d23f369dc084cb951d242363b85a8cc9cda02ec9c6` contains 17 allowlisted documents and 189 chunks. Initially 188 embeddings were computed, then three changed/new embeddings on the final incremental publication. Normalized 384-dimensional MiniLM vectors use pinned revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. The initial supervised indexing operation took 223.75 seconds including model download, with process-tree peak RSS 698,834,944 bytes. Incremental publication took 9.099 seconds in the worker, with peak RSS 548,376,576 bytes. The initial worker encountered a download timeout; the supported Xet transport resolved it. The final two publication versions remain auditable.

## Frozen retrieval metrics (K = 5)

| Metric | PostgreSQL keyword | Local exact dense + keyword RRF |
| --- | ---: | ---: |
| Knowledge denominator | 36 | 36 |
| Recall@5 / source hit rate | 94.44% (34/36) | 80.56% (29/36) |
| Precision@5 (expected-source chunks) | 26.67% | 25.56% |
| Mean reciprocal rank | 0.63519 | 0.50324 |
| Mean retrieval latency, all | 47.08 ms | 360.72 ms |
| First query latency | 114.95 ms | 9,035.74 ms |
| Subsequent mean latency (35) | 45.14 ms | 112.86 ms |
| Holdout denominator | 10 | 10 |
| Holdout recall@5 | 100% | 60% |
| Holdout precision@5 | 28% | 20% |
| Holdout MRR | 0.695 | 0.425 |

Keyword retrieval outperformed the evaluated hybrid configuration on this compact terminology-rich corpus. The hybrid implementation remains verified and the result is a research finding. The local native PostgreSQL service has no pgvector extension; its hybrid run executes exact local dense scoring over the persisted PostgreSQL vectors. Neon pgvector exact cosine-distance verification separately passed. These measurements are not native local pgvector latency measurements. The final retrieval benchmark completed in 17.687 supervised seconds at peak process-tree RSS 546,041,856 bytes. All 36 queries in each retrieval mode returned five citation IDs, with unique IDs per query generated from the actual retrieved chunks. Source-hit metrics use a single expected source per question and do not assess every possibly relevant passage.

## Deterministic answer verification

All 18 routing cases matched their declared expected route (100%). The fixture and real local application tests exercise source citation validation, unknown source rejection, unauthorized operations, ambiguity, owner-scoped conversations and structured forecast and planner values. The numerical parity checks compare exact published forecast predictions and actual optimizer results with the ordinary authenticated endpoints. Provider contract tests use synthetic HTTP responses to cover valid and fabricated citation IDs, rate limits, timeouts and nonzero pricing rejection. Those are deterministic tests, not evidence of live language-model quality.

The configured root `.env` lacks an OpenRouter API key and model. The official unauthenticated model catalog was reachable and returned 14 zero-priced `:free` identifiers at the time of inspection. No generation call was authorized by usable credentials. Consequently a live answer accuracy, citation faithfulness, unsupported-claim rate and generation latency denominator is unavailable. Local structured and evidence-excerpt answers are verified separately. [OpenRouter free models](https://openrouter.ai/collections/free-models)
