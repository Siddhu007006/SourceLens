"""Canonical corpus integrity utilities for M4.3 B1 baseline."""
import hashlib
import json
from pathlib import Path
from typing import Dict, List


def compute_file_hash(filepath: Path, algorithm: str = "sha256") -> str:
    """Compute hash of a file."""
    hash_func = hashlib.new(algorithm)
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def generate_canonical_corpus_inventory(
    corpus_dir: Path, output_path: Path
) -> Dict:
    """Generate inventory and hashes for canonical PDF-only corpus."""
    canonical_pdfs = [
        "academic_attendance.pdf",
        "academic_examinations.pdf",
        "academic_grading.pdf",
        "hr_benefits.pdf",
        "hr_leave_policies.pdf",
        "hr_workplace_policies.pdf",
        "it_network_vpn.pdf",
        "it_password_management.pdf",
        "it_troubleshooting.pdf",
    ]

    inventory = {
        "canonical_corpus_version": "1.0",
        "created_date": "2026-12-14",
        "total_documents": len(canonical_pdfs),
        "documents": [],
    }

    for pdf_name in canonical_pdfs:
        pdf_path = corpus_dir / pdf_name
        if pdf_path.exists():
            file_hash = compute_file_hash(pdf_path)
            file_size = pdf_path.stat().st_size

            # Map to domain
            if pdf_name.startswith("academic_"):
                domain = "Academic Administration"
            elif pdf_name.startswith("hr_"):
                domain = "HR"
            elif pdf_name.startswith("it_"):
                domain = "IT Support"
            else:
                domain = "Unknown"

            inventory["documents"].append(
                {
                    "filename": pdf_name,
                    "domain": domain,
                    "path": str(pdf_path),
                    "size_bytes": file_size,
                    "sha256_hash": file_hash,
                }
            )
        else:
            print(f"Warning: {pdf_name} not found in corpus directory")

    # Save inventory
    with open(output_path, "w") as f:
        json.dump(inventory, f, indent=2)

    return inventory


if __name__ == "__main__":
    corpus_dir = Path(__file__).parent.parent / "evaluation_documents"
    output_path = Path(__file__).parent.parent / "M4.3_CANONICAL_CORPUS_INVENTORY.json"

    inventory = generate_canonical_corpus_inventory(corpus_dir, output_path)
    print(f"Generated canonical corpus inventory: {output_path}")
    print(f"Total documents: {inventory['total_documents']}")
    for doc in inventory["documents"]:
        print(f"  {doc['filename']}: {doc['sha256_hash']}")