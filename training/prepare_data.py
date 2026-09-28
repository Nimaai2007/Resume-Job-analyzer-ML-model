"""Dataset preparation and cleaning for the training pipeline.

Usage:
    python training/prepare_data.py
    python training/prepare_data.py --source data/raw/external_dataset.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.nlp.skill_extractor import extract_skills, normalize_skill


def clean_text(text: str) -> str:
    """Normalize and clean text."""
    import html as html_mod
    text = html_mod.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_label(raw_label: str) -> int | None:
    """Normalize label to 0/1 binary.

    Mapping:
        'No Fit', '0', 'unsuitable', 'no' -> 0
        'Good Fit', 'Potential Fit', '1', 'suitable', 'yes' -> 1
    """
    label = str(raw_label).strip().lower()
    if label in ("0", "no fit", "unsuitable", "no", "false", "not fit", "reject"):
        return 0
    if label in ("1", "good fit", "potential fit", "suitable", "yes", "true", "fit", "accept"):
        return 1
    try:
        val = float(label)
        return 1 if val >= 0.5 else 0
    except ValueError:
        return None


def prepare_from_matches_csv(input_path: str, jobs_path: str, output_path: str) -> dict:
    """Prepare training data from matches.csv + jobs.csv.

    Parameters
    ----------
    input_path : str
        Path to matches CSV (resume_text, job_title, job_description, label, ...).
    jobs_path : str
        Path to jobs.csv for cross-referencing.
    output_path : str
        Path to write the cleaned dataset.
    """
    report = {
        "total_records": 0,
        "valid_records": 0,
        "removed_records": 0,
        "duplicate_records": 0,
        "missing_values": 0,
        "class_distribution": {},
    }

    # Load jobs for cross-reference
    jobs_by_title: dict[str, dict] = {}
    if Path(jobs_path).exists():
        with open(jobs_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                jobs_by_title[row.get("job_title", "").lower()] = row

    rows: list[dict] = []
    seen: set[str] = set()

    with open(input_path, newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            report["total_records"] += 1

            resume_text = clean_text(raw.get("resume_text", ""))
            job_title = raw.get("job_title", "").strip()
            job_desc = clean_text(raw.get("job_description", ""))
            raw_label = raw.get("label", "")

            # Skip records with missing critical fields
            if not resume_text or not job_title or raw_label == "":
                report["missing_values"] += 1
                report["removed_records"] += 1
                continue

            # Normalize label
            label = normalize_label(raw_label)
            if label is None:
                report["removed_records"] += 1
                continue

            # Duplicate detection (by resume text + job title hash)
            dup_key = f"{resume_text[:200]}||{job_title}"
            if dup_key in seen:
                report["duplicate_records"] += 1
                report["removed_records"] += 1
                continue
            seen.add(dup_key)

            # Determine required skills
            exp_req = float(raw.get("experience_required", 0) or 0)

            # Try to enrich from jobs.csv
            job_ref = jobs_by_title.get(job_title.lower(), {})
            if not job_desc and job_ref:
                job_desc = job_ref.get("job_description", "")
            if exp_req == 0 and job_ref:
                exp_req = float(job_ref.get("experience_required", 0) or 0)

            rows.append({
                "resume_text": resume_text,
                "job_title": job_title,
                "job_description": job_desc,
                "experience_required": exp_req,
                "label": label,
            })

    report["valid_records"] = len(rows)

    # Class distribution
    label_counts = Counter(r["label"] for r in rows)
    report["class_distribution"] = dict(label_counts)

    # Write cleaned dataset
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["resume_text", "job_title", "job_description", "experience_required", "label"])
        writer.writeheader()
        writer.writerows(rows)

    return report


def main():
    ap = argparse.ArgumentParser(description="Prepare training dataset")
    ap.add_argument("--source", default="data/sample_matches.csv", help="Source CSV file")
    ap.add_argument("--jobs", default="data/jobs.csv", help="Jobs CSV for cross-reference")
    ap.add_argument("--output", default="data/processed/training_data.csv", help="Output path")
    args = ap.parse_args()

    print("=" * 60)
    print("  DATASET PREPARATION")
    print("=" * 60)

    if not Path(args.source).exists():
        print(f"\n[ERROR] Source file not found: {args.source}")
        print("  Create data/sample_matches.csv or provide --source path")
        sys.exit(1)

    print(f"\n[DATA] Source: {args.source}")
    report = prepare_from_matches_csv(args.source, args.jobs, args.output)

    print(f"\n  Dataset Report:")
    print(f"  Total records:     {report['total_records']}")
    print(f"  Valid records:     {report['valid_records']}")
    print(f"  Removed records:   {report['removed_records']}")
    print(f"  Duplicate records: {report['duplicate_records']}")
    print(f"  Missing values:    {report['missing_values']}")
    print(f"  Class distribution: {report['class_distribution']}")

    # Save report
    report_path = Path(args.output).parent / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVE] Cleaned dataset: {args.output}")
    print(f"[SAVE] Report: {report_path}")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
