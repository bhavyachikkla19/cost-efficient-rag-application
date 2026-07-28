import os
from pypdf import PdfWriter
import struct

def create_sample_pdf(filename: str):
    """
    Create a clean, valid sample PDF document containing vector search guide text.
    """
    pdf_content = (
        "%PDF-1.4\n"
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        "4 0 obj\n<< /Length 750 >>\nstream\n"
        "BT\n"
        "/F1 16 Tf\n"
        "50 720 Td\n(Vector Search Metrics and Benchmark Guide) Tj\n"
        "/F1 12 Tf\n"
        "0 -30 Td\n(1. Similarity Metrics in High-Dimensional Vector Spaces) Tj\n"
        "0 -20 Td\n(Cosine similarity measures the cosine of the angle between two non-zero vectors.) Tj\n"
        "0 -15 Td\n(It ranges from -1.0 to +1.0, where 1.0 indicates identical directional orientation.) Tj\n"
        "0 -30 Td\n(2. Information Retrieval Metrics) Tj\n"
        "0 -20 Td\n(Recall at k measures the proportion of gold relevant items retrieved in top k results.) Tj\n"
        "0 -15 Td\n(Mean Reciprocal Rank or MRR evaluates the reciprocal rank of the first relevant chunk.) Tj\n"
        "0 -15 Td\n(nDCG at k measures normalized discounted cumulative gain considering item rank order.) Tj\n"
        "0 -30 Td\n(3. Latency Metrics: p50 and p95 Query Performance) Tj\n"
        "0 -20 Td\n(p50 latency represents the median response time across all user queries.) Tj\n"
        "0 -15 Td\n(p95 latency tracks the 95th percentile latency bound for tail response times.) Tj\n"
        "ET\n"
        "endstream\nendobj\n"
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        "xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \n0000000244 00000 n \n0000001045 00000 n \n"
        "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n1115\n%%EOF\n"
    )
    with open(filename, "wb") as f:
        f.write(pdf_content.encode("latin-1"))

if __name__ == "__main__":
    os.makedirs("data/raw_documents", exist_ok=True)
    create_sample_pdf("data/raw_documents/vector_search_guide.pdf")
    print("Created PDF: data/raw_documents/vector_search_guide.pdf")
