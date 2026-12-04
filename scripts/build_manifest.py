import argparse
import csv
import hashlib
import json
import random
from pathlib import Path


def _claim_label(claim):
    labels = {
        annotation["label"]
        for annotations in claim.get("evidence", {}).values()
        for annotation in annotations
    }
    if not labels:
        return None
    if len(labels) != 1:
        raise ValueError(f"Claim {claim['id']} has mixed evidence labels: {labels}")
    return next(iter(labels))


def split_claims(claims, seed=20261126, dev_per_label=10,
                 pilot_per_label=30, holdout_per_label=10) -> dict[str, list[int]]:
    groups = {"SUPPORT": [], "CONTRADICT": []}
    for claim in claims:
        label = _claim_label(claim)
        if label in groups:
            groups[label].append(claim["id"])

    required = dev_per_label + pilot_per_label + holdout_per_label
    for label, claim_ids in groups.items():
        if len(claim_ids) < required:
            raise ValueError(
                f"Insufficient {label} claims: need {required}, found {len(claim_ids)}"
            )

    result = {"dev": [], "pilot": [], "holdout": []}
    rng = random.Random(seed)
    for claim_ids in groups.values():
        shuffled = sorted(claim_ids)
        rng.shuffle(shuffled)
        dev_end = dev_per_label
        pilot_end = dev_end + pilot_per_label
        result["dev"].extend(shuffled[:dev_end])
        result["pilot"].extend(shuffled[dev_end:pilot_end])
        result["holdout"].extend(shuffled[pilot_end:pilot_end + holdout_per_label])
    return {name: sorted(ids) for name, ids in result.items()}


def select_distractors(claim, corpus, similarity, gold_doc_ids, count=2) -> list[int]:
    gold_doc_ids = set(gold_doc_ids)
    candidates = sorted(doc_id for doc_id in corpus if doc_id not in gold_doc_ids)
    if len(candidates) < count:
        raise ValueError(f"Need {count} distractor candidates, found {len(candidates)}")
    ranked = sorted(
        candidates,
        key=lambda doc_id: (-similarity(claim["claim"], doc_id), doc_id),
    )
    return ranked[:count]


def build_evidence_pool(claim, corpus, distractor_ids) -> list[dict]:
    gold_doc_ids = sorted(int(doc_id) for doc_id in claim["evidence"])
    if set(gold_doc_ids) & set(distractor_ids):
        raise ValueError("Gold documents cannot also be distractors")
    pool = []
    for role, doc_ids in (("gold", gold_doc_ids), ("distractor", distractor_ids)):
        for doc_id in doc_ids:
            document = corpus[doc_id]
            pool.append({
                "doc_id": doc_id,
                "title": document.get("title", ""),
                "abstract": document["abstract"],
                "role": role,
            })
    return pool


def select_full_study(holdout_claims, train_claims, seed=20261127,
                      train_per_label=140) -> list[int]:
    holdout_ids = {claim["id"] for claim in holdout_claims}
    overlap = holdout_ids & {claim["id"] for claim in train_claims}
    if overlap:
        raise ValueError(f"Train and holdout claim IDs overlap: {sorted(overlap)}")
    groups = {"SUPPORT": [], "CONTRADICT": []}
    for claim in train_claims:
        label = _claim_label(claim)
        if label in groups:
            groups[label].append(claim["id"])
    rng = random.Random(seed)
    selected = set(holdout_ids)
    for label, claim_ids in groups.items():
        if len(claim_ids) < train_per_label:
            raise ValueError(
                f"Insufficient train {label} claims: need {train_per_label}, found {len(claim_ids)}"
            )
        shuffled = sorted(claim_ids)
        rng.shuffle(shuffled)
        selected.update(shuffled[:train_per_label])
    return sorted(selected)


def create_manifest_rows(split, claims, corpus, similarity) -> tuple[list[dict], list[dict]]:
    sample_rows = []
    evidence_rows = []
    for claim in claims:
        label = _claim_label(claim)
        gold_doc_ids = sorted(int(doc_id) for doc_id in claim["evidence"])
        distractor_ids = select_distractors(
            claim, corpus, similarity, gold_doc_ids, count=2,
        )
        pool = build_evidence_pool(claim, corpus, distractor_ids)
        sample_rows.append({
            "split": split,
            "claim_id": claim["id"],
            "claim": claim["claim"],
            "label": label,
            "gold_doc_ids": ",".join(map(str, gold_doc_ids)),
            "cited_doc_ids": ",".join(map(str, sorted(claim.get("cited_doc_ids", [])))),
            "distractor_doc_ids": ",".join(map(str, distractor_ids)),
            "evidence_pool_ids": ",".join(str(doc["doc_id"]) for doc in pool),
        })
        for document in pool:
            evidence_rows.append({
                "split": split,
                "claim_id": claim["id"],
                "doc_id": document["doc_id"],
                "role": document["role"],
                "similarity_score": (
                    similarity(claim["claim"], document["doc_id"])
                    if document["role"] == "distractor" else ""
                ),
                "title": document["title"],
                "abstract_json": json.dumps(document["abstract"], ensure_ascii=False),
            })
    return sample_rows, evidence_rows


def write_manifest_files(output_dir, sample_rows, evidence_rows, metadata) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def write_csv(filename, rows):
        with (output / filename).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("sample_manifest.csv", sample_rows)
    write_csv("evidence_manifest.csv", evidence_rows)
    write_csv("dev_manifest.csv", [row for row in sample_rows if row["split"] == "dev"])
    write_csv("full_study_manifest.csv", [row for row in sample_rows if row["split"] == "full"])
    (output / "manifest_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/scifact/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--embedding-model", type=Path,
        default=Path(
            "C:/Users/sirh/.cache/huggingface/hub/"
            "models--sentence-transformers--all-MiniLM-L6-v2/"
            "snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
        ),
    )
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    dev_claims = load_jsonl(args.data_dir / "claims_dev.jsonl")
    train_claims = load_jsonl(args.data_dir / "claims_train.jsonl")
    corpus = {doc["doc_id"]: doc for doc in load_jsonl(args.data_dir / "corpus.jsonl")}
    dev_by_id = {claim["id"]: claim for claim in dev_claims}
    train_by_id = {claim["id"]: claim for claim in train_claims}

    splits = split_claims(dev_claims, seed=args.seed)
    selected_dev = [
        dev_by_id[claim_id]
        for split in ("dev", "pilot", "holdout")
        for claim_id in splits[split]
    ]
    holdout = [dev_by_id[claim_id] for claim_id in splits["holdout"]]
    full_ids = select_full_study(holdout, train_claims, seed=args.seed + 1)
    full_claims = [
        (dev_by_id if claim_id in dev_by_id else train_by_id)[claim_id]
        for claim_id in full_ids
    ]

    claim_texts = list(dict.fromkeys(
        claim["claim"] for claim in selected_dev + full_claims
    ))
    doc_ids = sorted(corpus)
    doc_texts = [
        f"{corpus[doc_id].get('title', '')} {' '.join(corpus[doc_id]['abstract'])}"
        for doc_id in doc_ids
    ]
    model = SentenceTransformer(str(args.embedding_model), local_files_only=True)
    embeddings = model.encode(
        claim_texts + doc_texts, normalize_embeddings=True,
        convert_to_numpy=True, batch_size=64, show_progress_bar=True,
    )
    claim_vectors = dict(zip(claim_texts, embeddings[:len(claim_texts)]))
    doc_vectors = dict(zip(doc_ids, embeddings[len(claim_texts):]))

    def similarity(claim_text, doc_id):
        return float(np.dot(claim_vectors[claim_text], doc_vectors[doc_id]))

    sample_rows = []
    evidence_rows = []
    for split in ("dev", "pilot", "holdout"):
        claims = [dev_by_id[claim_id] for claim_id in splits[split]]
        rows, evidence = create_manifest_rows(split, claims, corpus, similarity)
        sample_rows.extend(rows)
        evidence_rows.extend(evidence)
    rows, evidence = create_manifest_rows("full", full_claims, corpus, similarity)
    sample_rows.extend(rows)
    evidence_rows.extend(evidence)

    archive = args.data_dir.parent / "data.tar.gz"
    metadata = {
        "source_url": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
        "archive_sha256": _sha256(archive) if archive.exists() else None,
        "source_sha256": {
            name: _sha256(args.data_dir / name)
            for name in ("claims_dev.jsonl", "claims_train.jsonl", "corpus.jsonl")
        },
        "official_dev_count": len(dev_claims),
        "eligible_dev_count": sum(_claim_label(claim) in {"SUPPORT", "CONTRADICT"}
                                  for claim in dev_claims),
        "selected_dev_count": len(selected_dev),
        "split_seed": args.seed,
        "full_study_seed": args.seed + 1,
        "embedding_model": str(args.embedding_model),
        "embedding_snapshot": "c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
        "distractors_per_claim": 2,
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "full_study_count": len(full_ids),
    }
    write_manifest_files(args.output_dir, sample_rows, evidence_rows, metadata)
    print(json.dumps(metadata["split_counts"] | {"full": len(full_ids)}, indent=2))


if __name__ == "__main__":
    main()
