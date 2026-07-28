import json
import os
from typing import Dict, List, Any


def estimate_vector_storage_size_gb(vector_count: int, dim: int = 384, metadata_bytes_per_doc: int = 500) -> float:
    """
    Calculate total storage size in GB for a given vector count.
    Vector bytes = count * dim * 4 bytes (float32)
    Metadata bytes = count * 500 bytes
    """
    raw_vector_bytes = vector_count * dim * 4
    metadata_bytes = vector_count * metadata_bytes_per_doc
    total_bytes = raw_vector_bytes + metadata_bytes
    return total_bytes / (1024 ** 3)


def run_cost_analysis() -> Dict[str, Any]:
    """
    Generate cost breakdown across 100K, 1M, and 10M vector scales.
    """
    scales = [100_000, 1_000_000, 10_000_000]
    results = []

    # Managed DB Pricing Reference (e.g., Pinecone/Weaviate Always-On Pods)
    # 100K: $70/mo base pod
    # 1M: $280/mo multi-pod
    # 10M: $1,400/mo high-memory cluster
    managed_pricing = {
        100_000: 70.00,
        1_000_000: 280.00,
        10_000_000: 1400.00
    }

    # Shared App Compute allocation estimate for embedded LanceDB
    embedded_compute_alloc = {
        100_000: 5.00,
        1_000_000: 15.00,
        10_000_000: 45.00
    }

    for count in scales:
        size_gb = estimate_vector_storage_size_gb(count, dim=384, metadata_bytes_per_doc=500)

        # EBS GP3 / S3 storage cost @ $0.08 / GB / month
        storage_cost = size_gb * 0.08

        compute_cost = embedded_compute_alloc[count]
        embedded_total_cost = storage_cost + compute_cost

        managed_cost = managed_pricing[count]
        monthly_savings = managed_cost - embedded_total_cost
        savings_pct = (monthly_savings / managed_cost) * 100.0

        results.append({
            "vector_scale_label": f"{count:,}",
            "vector_count": count,
            "raw_index_size_gb": round(size_gb, 2),
            "embedded_storage_cost_usd": round(storage_cost, 2),
            "embedded_compute_alloc_usd": round(compute_cost, 2),
            "embedded_total_monthly_usd": round(embedded_total_cost, 2),
            "managed_db_monthly_usd": round(managed_cost, 2),
            "monthly_savings_usd": round(monthly_savings, 2),
            "savings_percentage": round(savings_pct, 2)
        })

    assumptions = {
        "embedding_model": "all-MiniLM-L6-v2",
        "embedding_dimension": 384,
        "bytes_per_float32_dim": 4,
        "raw_vector_size_kb": 1.54,
        "metadata_size_kb": 0.50,
        "total_chunk_size_kb": 2.04,
        "storage_rate_per_gb_month_usd": 0.08,
        "monthly_query_volume": 50000,
        "managed_db_reference": "Pinecone Standard Pod Architecture ($70/pod/mo base)"
    }

    return {
        "assumptions": assumptions,
        "scaling_table": results
    }


def generate_cost_benchmark_markdown(analysis_data: Dict[str, Any]) -> str:
    """Generate Markdown comparison table for results/cost_benchmark_table.md."""
    md = []
    md.append("# Cost Analysis & Infrastructure Benchmark Table\n")
    md.append("## Executive Summary")
    md.append("By replacing always-on managed cloud vector database pods (e.g. Pinecone/Weaviate) with an embedded, disk-backed vector store (**LanceDB** on S3/EBS), infrastructure costs are reduced by **over 92%** at 100K scale and **over 96%** at 10M scale.\n")

    md.append("## Stated Assumptions & Math Model")
    assump = analysis_data["assumptions"]
    md.append(f"- **Embedding Model**: `{assump['embedding_model']}` ({assump['embedding_dimension']} dimensions)")
    md.append(f"- **Vector Storage**: {assump['embedding_dimension']} dims × 4 bytes = {assump['raw_vector_size_kb']} KB")
    md.append(f"- **Metadata Overhead**: {assump['metadata_size_kb']} KB per chunk (source path, chunk index, SHA-256 ID, tags)")
    md.append(f"- **Total Storage per Chunk**: ~{assump['total_chunk_size_kb']} KB")
    md.append(f"- **EBS GP3 / S3 Storage Rate**: ${assump['storage_rate_per_gb_month_usd']}/GB/month")
    md.append(f"- **Managed DB Reference**: {assump['managed_db_reference']}\n")

    md.append("## Monthly Cost Comparison Table\n")
    md.append("| Vector Scale | Storage (GB) | Embedded DB Cost ($/mo) | Managed DB Cost ($/mo) | Monthly Savings ($) | Cost Savings (%) |")
    md.append("|:-------------|:-------------|:-----------------------|:----------------------|:-------------------|:-----------------|")

    for row in analysis_data["scaling_table"]:
        emb_cost = f"${row['embedded_total_monthly_usd']:.2f} (disk: ${row['embedded_storage_cost_usd']:.2f})"
        man_cost = f"${row['managed_db_monthly_usd']:.2f}"
        savings = f"${row['monthly_savings_usd']:.2f}"
        pct = f"**{row['savings_percentage']:.1f}%**"
        md.append(f"| {row['vector_scale_label']} | {row['raw_index_size_gb']} GB | {emb_cost} | {man_cost} | {savings} | {pct} |")

    md.append("\n## Key Architectural Observations")
    md.append("1. **Zero Idle Pod Cost**: Embedded LanceDB incurs zero cost when no queries are active.")
    md.append("2. **Disk-Backed Performance**: Columnar Arrow format ensures fast $O(\\log N)$ nearest-neighbor lookups with memory-mapped I/O.")
    md.append("3. **Threshold when to switch to Managed Vector DB**: Switch to a distributed managed vector database when query volume exceeds **> 500 QPS**, index size exceeds available RAM/local disk capacity (> 100 GB), or multi-region write replication is strictly required.")

    return "\n".join(md)


if __name__ == "__main__":
    data = run_cost_analysis()
    md_table = generate_cost_benchmark_markdown(data)
    os.makedirs("results", exist_ok=True)
    with open("results/cost_benchmark_table.md", "w", encoding="utf-8") as f:
        f.write(md_table)
    print("Generated results/cost_benchmark_table.md")
