"""Export stratified v1 train/val splits in White Circle Halo VLM SFT format & run verification gates.

Combines the three v1 training sources under `data/processed/v1/sources/`:
- `medocr_enriched.jsonl` (~240 rows, strictly from MedOCR `train`/`validation` splits)
- `rendered_summaries.jsonl` (~220 rows)
- `safety_slice.jsonl` (~200 rows)

Exports:
- `data/processed/v1/halo_sft/train.jsonl` (~90%, stratified by category)
- `data/processed/v1/halo_sft/validation.jsonl` (~10%, stratified by category)
  using Halo's verified Arrow-uniform VLM SFT format:
  `{"prompt": [{"role": "user", "content": "<extract_v1.txt>"}, {"role": "assistant", "content": "<json>"}], "images": ["/data/v1/images/..."]}`
- Keeps `data/processed/v1/eval_holdout/` completely separate from `halo_sft/` so Halo
  training/splitting can NEVER touch or leak holdout rows.
- `data/processed/v1/manifest.json` with full stats, gate checks, and token budget audit.

Quality & Leakage Gates (all enforced before export succeeds):
1. 100% JSON Schema validity (`validate_record_schema == []`)
2. 100% self-reward check (`score_prediction(gt, gt, source_text=source_text).reward >= 0.99`)
3. Image file existence, RGB readability, resolution bounds, and conservative Qwen3.5
   vision+text token budget check (guaranteeing Halo's non-truncating VLM collator never crashes)
4. Zero-leakage check across `train`, `validation`, `eval_holdout`, and `seed_baseline_20`:
   - Image SHA256 hash disjointness
   - Normalized `source_text` disjointness
   - Holdout patient-name disjointness against `train`/`validation`
5. HuggingFace `datasets.load_dataset("json", data_dir=...)` Arrow schema load test

Optional `--upload-modal` uploads `data/processed/v1/` cleanly to Modal Volume
`elderly-med-datasets` under `/v1/` using strictly primary credentials (`ml.modal_common`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.scripts.fetch_openfda import SAFETY_INTERACTION_PAIRS
from ml.rewards import (
    load_prompt,
    normalize_drug_name,
    normalize_text,
    score_prediction,
    validate_record_schema,
)

DEFAULT_V1_ROOT = REPO_ROOT / "data" / "processed" / "v1"
DEFAULT_SEED20_JSONL = REPO_ROOT / "data" / "processed" / "seed_baseline_20" / "eval.jsonl"
DEFAULT_CONTAINER_PREFIX = "/data/v1"
_CONFLICT_DRUG_PAIRS = frozenset(
    frozenset((normalize_drug_name(p["drugs"][0]), normalize_drug_name(p["drugs"][1])))
    for p in SAFETY_INTERACTION_PAIRS
)
_CONFLICT_CATEGORIES = frozenset({"safety_conflict_pair", "conflict_duplicate_safety"})

SOURCE_FILENAMES = (
    "medocr_enriched.jsonl",
    "rendered_summaries.jsonl",
    "safety_slice.jsonl",
)


def estimate_qwen35_vlm_tokens(
    width: int,
    height: int,
    prompt_chars: int,
    completion_chars: int,
) -> dict[str, int]:
    """Conservative upper-bound token estimate for Qwen3.5 VLM (28x28 spatial merge patches)."""
    # Qwen2.5/3/3.5 VL vision tower uses 14x14 patches with 2x2 spatial merger -> 28x28 effective patch
    vision_tokens = math.ceil(width / 28) * math.ceil(height / 28) + 16
    # Conservative 3.0 chars/token for JSON + prompt text
    text_tokens = math.ceil((prompt_chars + completion_chars) / 3.0) + 64
    return {
        "vision_tokens": vision_tokens,
        "text_tokens": text_tokens,
        "total_tokens": vision_tokens + text_tokens,
    }


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def stratified_train_val_split(
    rows: list[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    seed: int = 20261128,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split rows into stratified train and validation sets by category."""
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        cat = str(row.get("category", "uncategorized"))
        by_cat.setdefault(cat, []).append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []

    for cat in sorted(by_cat):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        if len(bucket) <= 1:
            train_rows.extend(bucket)
            continue
        n_val = max(1, round(len(bucket) * val_ratio))
        n_val = min(n_val, len(bucket) - 1)
        val_rows.extend(bucket[:n_val])
        train_rows.extend(bucket[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def _to_halo_sft_row(
    row: dict[str, Any],
    prompt_text: str,
    container_prefix: str,
) -> dict[str, Any]:
    """Convert an internal v1 row into Halo's verified Arrow-uniform VLM SFT format."""
    rel_img = str(row["image_path"]).lstrip("/")
    container_img = f"{container_prefix.rstrip('/')}/{rel_img}"
    assistant_json = json.dumps(row["reference"], ensure_ascii=False, separators=(",", ":"))
    return {
        "prompt": [
            {"role": "user", "content": prompt_text},
            {"role": "assistant", "content": assistant_json},
        ],
        "images": [container_img],
    }


def validate_and_check_leakage(
    *,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    holdout_rows: list[dict[str, Any]],
    v1_root: Path,
    holdout_dir: Path,
    prompt_text: str,
    seed20_jsonl: Path | None = DEFAULT_SEED20_JSONL,
    max_token_budget: int = 6144,
    holdout_patient_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run all automated quality, token-budget, and zero-leakage verification gates."""
    split_hashes: dict[str, set[str]] = {"train": set(), "val": set(), "holdout": set()}
    split_texts: dict[str, set[str]] = {"train": set(), "val": set(), "holdout": set()}
    max_tokens_seen = 0
    max_vision_tokens = 0
    max_width = 0
    max_height = 0
    checked = 0

    def _audit_split(name: str, rows: list[dict[str, Any]], base_dir: Path) -> None:
        nonlocal max_tokens_seen, max_vision_tokens, max_width, max_height, checked
        for row in rows:
            cid = row["case_id"]
            ref = row["reference"]
            src_text = row.get("source_text")

            schema_errs = validate_record_schema(ref)
            if schema_errs:
                raise ValueError(f"[{name}] Schema violation in {cid}: {schema_errs}")

            ver = score_prediction(ref, ref, source_text=src_text)
            if ver.reward < 0.99:
                raise ValueError(
                    f"[{name}] Self-reward gate failed in {cid}: reward={ver.reward} < 0.99"
                )

            img_path = base_dir / row["image_path"]
            if not img_path.is_file():
                raise FileNotFoundError(f"[{name}] Image missing for {cid}: {img_path}")

            with Image.open(img_path) as im:
                im.verify()
            with Image.open(img_path) as im2:
                if im2.mode != "RGB":
                    raise ValueError(f"[{name}] Non-RGB image ({im2.mode}) for {cid}: {img_path}")
                w, h = im2.size

            comp_str = json.dumps(ref, ensure_ascii=False, separators=(",", ":"))
            tok = estimate_qwen35_vlm_tokens(w, h, len(prompt_text), len(comp_str))
            if tok["total_tokens"] > max_token_budget:
                raise ValueError(
                    f"[{name}] Token budget exceeded in {cid}: est={tok['total_tokens']} > {max_token_budget} "
                    f"(img={w}x{h}, vis={tok['vision_tokens']}, txt={tok['text_tokens']})"
                )

            max_tokens_seen = max(max_tokens_seen, tok["total_tokens"])
            max_vision_tokens = max(max_vision_tokens, tok["vision_tokens"])
            max_width = max(max_width, w)
            max_height = max(max_height, h)

            h_val = _sha256_file(img_path)
            split_hashes[name].add(h_val)

            norm_src = normalize_text(src_text)
            if norm_src:
                split_texts[name].add(norm_src)
            checked += 1

    _audit_split("train", train_rows, v1_root)
    _audit_split("val", val_rows, v1_root)
    _audit_split("holdout", holdout_rows, holdout_dir)

    # Zero-leakage Gate 1: Image SHA256 hash disjointness
    trainval_hashes = split_hashes["train"] | split_hashes["val"]
    hash_leak_tv_hold = trainval_hashes & split_hashes["holdout"]
    if hash_leak_tv_hold:
        raise ValueError(f"LEAKAGE: {len(hash_leak_tv_hold)} image SHA256 hashes shared between train/val and eval_holdout!")
    hash_leak_t_v = split_hashes["train"] & split_hashes["val"]
    if hash_leak_t_v:
        raise ValueError(f"LEAKAGE: {len(hash_leak_t_v)} image SHA256 hashes shared between train and val!")

    # Zero-leakage Gate 2: Normalized source_text disjointness
    trainval_texts = split_texts["train"] | split_texts["val"]
    text_leak = trainval_texts & split_texts["holdout"]
    if text_leak:
        raise ValueError(f"LEAKAGE: {len(text_leak)} normalized source texts shared between train/val and eval_holdout!")

    # Zero-leakage Gate 3: Holdout patient names must never appear in train/val source text
    patient_leaks: list[str] = []
    if holdout_patient_names:
        combined_tv_text = "\n".join(trainval_texts)
        for pname in holdout_patient_names:
            norm_p = normalize_text(pname)
            if norm_p and re.search(rf"\b{re.escape(norm_p)}\b", combined_tv_text):
                patient_leaks.append(pname)
    if patient_leaks:
        raise ValueError(f"LEAKAGE: Holdout patient names appeared in train/val: {patient_leaks}")

    # Zero-leakage Gate 4: Seed baseline 20 disjointness against eval_holdout
    seed20_hash_overlap = 0
    seed20_text_overlap = 0
    if seed20_jsonl and seed20_jsonl.is_file():
        seed_rows = _load_jsonl(seed20_jsonl)
        seed_dir = seed20_jsonl.parent
        seed_hashes = {_sha256_file(seed_dir / r["image_path"]) for r in seed_rows if (seed_dir / r["image_path"]).is_file()}
        seed_texts = {normalize_text(r.get("source_text")) for r in seed_rows if r.get("source_text")}
        seed20_hash_overlap = len(seed_hashes & split_hashes["holdout"])
        seed20_text_overlap = len(seed_texts & split_texts["holdout"])
        if seed20_hash_overlap > 0 or seed20_text_overlap > 0:
            raise ValueError(
                f"LEAKAGE: eval_holdout overlaps seed_baseline_20 "
                f"(hashes={seed20_hash_overlap}, texts={seed20_text_overlap})"
            )

    # Gate 5: Zero SAFETY_INTERACTION_PAIRS contradictions in non-conflict active create_reminder rows
    conflict_contradictions: list[str] = []
    for split_name, split_rows in (("train", train_rows), ("val", val_rows), ("holdout", holdout_rows)):
        for row in split_rows:
            if row.get("category") in _CONFLICT_CATEGORIES:
                continue
            active_generics = [
                normalize_drug_name(m.get("generic_name") or m.get("name"))
                for m in row["reference"].get("medications", [])
                if m.get("proposed_action") == "create_reminder"
            ]
            for i in range(len(active_generics)):
                for j in range(i + 1, len(active_generics)):
                    pair = frozenset((active_generics[i], active_generics[j]))
                    if pair in _CONFLICT_DRUG_PAIRS:
                        conflict_contradictions.append(
                            f"{split_name}:{row['case_id']}({active_generics[i]}+{active_generics[j]})"
                        )
    if conflict_contradictions:
        raise ValueError(
            f"CONFLICT CONTRADICTION: {len(conflict_contradictions)} non-conflict active rows "
            f"contain SAFETY_INTERACTION_PAIRS as create_reminder: {conflict_contradictions[:10]}"
        )

    return {
        "rows_verified": checked,
        "schema_valid_pct": 100.0,
        "self_reward_min_threshold": 0.99,
        "max_image_width": max_width,
        "max_image_height": max_height,
        "max_estimated_vision_tokens": max_vision_tokens,
        "max_estimated_total_tokens": max_tokens_seen,
        "token_budget_limit": max_token_budget,
        "train_val_hash_overlap": 0,
        "trainval_holdout_hash_overlap": 0,
        "trainval_holdout_text_overlap": 0,
        "trainval_holdout_patient_overlap": 0,
        "seed20_holdout_hash_overlap": seed20_hash_overlap,
        "seed20_holdout_text_overlap": seed20_text_overlap,
        "active_conflict_pair_contradictions": 0,
    }


def export_halo_v1_dataset(
    *,
    v1_root: Path = DEFAULT_V1_ROOT,
    val_ratio: float = 0.10,
    seed: int = 20261128,
    container_prefix: str = DEFAULT_CONTAINER_PREFIX,
    max_token_budget: int = 6144,
    seed20_jsonl: Path | None = DEFAULT_SEED20_JSONL,
) -> dict[str, Any]:
    """Combine v1 sources, split stratified train/val, run all gates, and export Halo SFT JSONL."""
    sources_dir = v1_root / "sources"
    all_source_rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}

    for fname in SOURCE_FILENAMES:
        p = sources_dir / fname
        if not p.is_file():
            raise FileNotFoundError(f"Expected source JSONL not found: {p}")
        rows = _load_jsonl(p)
        all_source_rows.extend(rows)
        source_counts[fname] = len(rows)

    holdout_dir = v1_root / "eval_holdout"
    holdout_jsonl = holdout_dir / "eval_holdout.jsonl"
    if not holdout_jsonl.is_file():
        raise FileNotFoundError(f"Expected holdout JSONL not found: {holdout_jsonl}")
    holdout_rows = _load_jsonl(holdout_jsonl)

    holdout_manifest_path = holdout_dir / "manifest.json"
    holdout_patient_names: list[str] = []
    if holdout_manifest_path.is_file():
        hm = json.loads(holdout_manifest_path.read_text(encoding="utf-8"))
        holdout_patient_names = list(hm.get("disjoint_patient_names") or [])

    train_rows, val_rows = stratified_train_val_split(all_source_rows, val_ratio=val_ratio, seed=seed)
    prompt_text = load_prompt()

    gate_report = validate_and_check_leakage(
        train_rows=train_rows,
        val_rows=val_rows,
        holdout_rows=holdout_rows,
        v1_root=v1_root,
        holdout_dir=holdout_dir,
        prompt_text=prompt_text,
        seed20_jsonl=seed20_jsonl,
        max_token_budget=max_token_budget,
        holdout_patient_names=holdout_patient_names,
    )

    halo_sft_dir = v1_root / "halo_sft"
    halo_sft_dir.mkdir(parents=True, exist_ok=True)
    train_out = halo_sft_dir / "train.jsonl"
    val_out = halo_sft_dir / "validation.jsonl"

    with train_out.open("w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(_to_halo_sft_row(row, prompt_text, container_prefix), ensure_ascii=False) + "\n")
    with val_out.open("w", encoding="utf-8") as fh:
        for row in val_rows:
            fh.write(json.dumps(_to_halo_sft_row(row, prompt_text, container_prefix), ensure_ascii=False) + "\n")

    # Save internal metadata splits alongside (outside halo_sft/) for auditing/SMPO reuse
    splits_meta_dir = v1_root / "splits_meta"
    splits_meta_dir.mkdir(parents=True, exist_ok=True)
    with (splits_meta_dir / "train_meta.jsonl").open("w", encoding="utf-8") as fh:
        for row in train_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (splits_meta_dir / "val_meta.jsonl").open("w", encoding="utf-8") as fh:
        for row in val_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build native HF Arrow `DatasetDict` with embedded `Sequence(Image())` saved via `save_to_disk`
    # (required by White Circle Halo's local directory loader `datasets.load_from_disk(...)` and
    # `images_field: images`, avoiding container path coupling and JSONL dir load errors).
    from datasets import Dataset, DatasetDict, Sequence, load_dataset, load_from_disk
    from datasets import Image as HFImage

    def _build_hf_split(rows: list[dict[str, Any]]) -> Dataset:
        records = []
        for row in rows:
            img_local = str((v1_root / row["image_path"]).resolve())
            assistant_json = json.dumps(row["reference"], ensure_ascii=False, separators=(",", ":"))
            records.append(
                {
                    "prompt": [
                        {"role": "user", "content": prompt_text},
                        {"role": "assistant", "content": assistant_json},
                    ],
                    "images": [img_local],
                }
            )
        ds = Dataset.from_list(records)
        return ds.cast_column("images", Sequence(HFImage()))

    halo_sft_hf_dir = v1_root / "halo_sft_hf"
    if halo_sft_hf_dir.exists():
        import shutil

        shutil.rmtree(halo_sft_hf_dir)
    hf_dd = DatasetDict(
        {
            "train": _build_hf_split(train_rows),
            "validation": _build_hf_split(val_rows),
        }
    )
    hf_dd.save_to_disk(str(halo_sft_hf_dir))

    # Gate A: Verify `datasets.load_from_disk` (exact Halo local dir loader) & PIL decoding
    reloaded_hf = load_from_disk(str(halo_sft_hf_dir))
    if len(reloaded_hf["train"]) != len(train_rows) or len(reloaded_hf["validation"]) != len(val_rows):
        raise RuntimeError(f"HF save_to_disk load mismatch: {reloaded_hf}")
    sample_img = reloaded_hf["train"][0]["images"][0]
    if not isinstance(sample_img, Image.Image):
        raise TypeError(f"Expected decoded PIL.Image in halo_sft_hf, got {type(sample_img)}")

    # Gate B: Also verify human-inspectable JSONL exports parse cleanly
    loaded_ds = load_dataset("json", data_dir=str(halo_sft_dir))
    if len(loaded_ds["train"]) != len(train_rows) or len(loaded_ds["validation"]) != len(val_rows):
        raise RuntimeError(f"HF json load mismatch: {loaded_ds}")

    def _cat_dist(rows: list[dict[str, Any]]) -> dict[str, int]:
        d: dict[str, int] = {}
        for r in rows:
            c = str(r.get("category", "uncategorized"))
            d[c] = d.get(c, 0) + 1
        return dict(sorted(d.items()))

    manifest = {
        "dataset": "elderly_medical_v1",
        "seed": seed,
        "container_prefix": container_prefix,
        "halo_sft_hf_dir": "halo_sft_hf",
        "halo_sft_dir": "halo_sft",
        "halo_sft_format": {
            "dataset_path_in_modal": f"{container_prefix.rstrip('/')}/halo_sft_hf",
            "loader": "datasets.load_from_disk (DatasetDict with Sequence(Image()))",
            "conversation_field": "prompt",
            "images_field": "images",
            "splits": {"train": len(train_rows), "validation": len(val_rows)},
        },
        "eval_holdout_dir": "eval_holdout",
        "counts": {
            "sources": source_counts,
            "train": len(train_rows),
            "validation": len(val_rows),
            "train_plus_val": len(train_rows) + len(val_rows),
            "eval_holdout": len(holdout_rows),
        },
        "category_distribution": {
            "train": _cat_dist(train_rows),
            "validation": _cat_dist(val_rows),
            "eval_holdout": _cat_dist(holdout_rows),
        },
        "verification_gates": gate_report,
    }
    (v1_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def upload_v1_to_modal_volume(
    v1_root: Path = DEFAULT_V1_ROOT,
    remote_prefix: str = "/v1",
) -> dict[str, Any]:
    """Upload `data/processed/v1/` cleanly to Modal Volume `elderly-med-datasets` under `/v1/`."""
    from ml.modal_common import DATASETS_VOLUME_NAME, datasets_vol, load_primary_env

    load_primary_env()
    prefix = remote_prefix.rstrip("/")

    # Upload halo_sft_hf/, halo_sft/, images/, eval_holdout/, and manifest.json (skip sources/ and local predictions)
    upload_dirs = ["halo_sft_hf", "halo_sft", "images", "eval_holdout"]
    uploaded_files = 0
    with datasets_vol.batch_upload(force=True) as batch:
        for subdir in upload_dirs:
            local_dir = v1_root / subdir
            if not local_dir.is_dir():
                raise FileNotFoundError(f"Missing directory to upload: {local_dir}")
            for file_path in sorted(local_dir.rglob("*")):
                if (
                    file_path.is_file()
                    and not file_path.name.startswith(".")
                    and not (
                        subdir == "eval_holdout"
                        and file_path.name.startswith("predictions_")
                        and file_path.suffix == ".jsonl"
                    )
                ):
                    rel = file_path.relative_to(v1_root).as_posix()
                    batch.put_file(str(file_path), f"{prefix}/{rel}")
                    uploaded_files += 1
        manifest_file = v1_root / "manifest.json"
        if manifest_file.is_file():
            batch.put_file(str(manifest_file), f"{prefix}/manifest.json")
            uploaded_files += 1

    # Verify remote top-level, halo_sft_hf, halo_sft & eval_holdout entries exist on the Volume
    top_entries = [e.path for e in datasets_vol.listdir(prefix)]
    sft_hf_entries = [e.path for e in datasets_vol.listdir(f"{prefix}/halo_sft_hf")]
    sft_entries = [e.path for e in datasets_vol.listdir(f"{prefix}/halo_sft")]
    holdout_entries = [e.path for e in datasets_vol.listdir(f"{prefix}/eval_holdout")]
    return {
        "volume": DATASETS_VOLUME_NAME,
        "remote_prefix": prefix,
        "uploaded_files": uploaded_files,
        "verified_top_level": sorted(top_entries),
        "verified_halo_sft_hf": sorted(sft_hf_entries),
        "verified_halo_sft": sorted(sft_entries),
        "verified_eval_holdout": sorted(holdout_entries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Halo VLM SFT v1 dataset & optionally upload to Modal.")
    parser.add_argument("--v1-root", type=Path, default=DEFAULT_V1_ROOT)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--container-prefix", type=str, default=DEFAULT_CONTAINER_PREFIX)
    parser.add_argument("--max-token-budget", type=int, default=6144)
    parser.add_argument("--upload-modal", action="store_true", help="Upload exported v1 dataset to Modal Volume.")
    args = parser.parse_args()

    manifest = export_halo_v1_dataset(
        v1_root=args.v1_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        container_prefix=args.container_prefix,
        max_token_budget=args.max_token_budget,
    )
    print(json.dumps(manifest["counts"], indent=2))
    print(json.dumps(manifest["verification_gates"], indent=2))

    if args.upload_modal:
        upload_info = upload_v1_to_modal_volume(v1_root=args.v1_root)
        print(json.dumps(upload_info, indent=2))


if __name__ == "__main__":
    main()
