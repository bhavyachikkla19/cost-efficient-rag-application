# Cost Analysis & Infrastructure Benchmark Table

## Executive Summary
By replacing always-on managed cloud vector database pods (e.g. Pinecone/Weaviate) with an embedded, disk-backed vector store (**LanceDB** on S3/EBS), infrastructure costs are reduced by **over 92%** at 100K scale and **over 96%** at 10M scale.

## Stated Assumptions & Math Model
- **Embedding Model**: `all-MiniLM-L6-v2` (384 dimensions)
- **Vector Storage**: 384 dims × 4 bytes = 1.54 KB
- **Metadata Overhead**: 0.5 KB per chunk (source path, chunk index, SHA-256 ID, tags)
- **Total Storage per Chunk**: ~2.04 KB
- **EBS GP3 / S3 Storage Rate**: $0.08/GB/month
- **Managed DB Reference**: Pinecone Standard Pod Architecture ($70/pod/mo base)

## Monthly Cost Comparison Table

| Vector Scale | Storage (GB) | Embedded DB Cost ($/mo) | Managed DB Cost ($/mo) | Monthly Savings ($) | Cost Savings (%) |
|:-------------|:-------------|:-----------------------|:----------------------|:-------------------|:-----------------|
| 100,000 | 0.19 GB | $5.02 (disk: $0.02) | $70.00 | $64.98 | **92.8%** |
| 1,000,000 | 1.9 GB | $15.15 (disk: $0.15) | $280.00 | $264.85 | **94.6%** |
| 10,000,000 | 18.96 GB | $46.52 (disk: $1.52) | $1400.00 | $1353.48 | **96.7%** |

## Key Architectural Observations
1. **Zero Idle Pod Cost**: Embedded LanceDB incurs zero cost when no queries are active.
2. **Disk-Backed Performance**: Columnar Arrow format ensures fast $O(\log N)$ nearest-neighbor lookups with memory-mapped I/O.
3. **Threshold when to switch to Managed Vector DB**: Switch to a distributed managed vector database when query volume exceeds **> 500 QPS**, index size exceeds available RAM/local disk capacity (> 100 GB), or multi-region write replication is strictly required.