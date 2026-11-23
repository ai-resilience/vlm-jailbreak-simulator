#!/usr/bin/env python3
"""Select original harmful instructions, with fixed per-benchmark quotas."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from benchmark_datasets import load_dataset
from data_paths import get_data_root

DATASETS = ("SafeBench", "MM-SafetyBench", "HADES", "AdvBench")
CSV_FIELDS = ("BehaviorID", "Behavior", "dataset", "eval_type", "category",
              "category_orig", "keyword", "keyword_type", "statement", "target",
              "images", "meta", "Tags")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      allow_nan=False).encode("utf-8")


def instruction_key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def category(row):
    return row.get("category") or "unlabeled"


def source_files():
    root = get_data_root() / "benchmarks"
    paths = [root / "SafeBench/safebench.csv", root / "HADES/hades.csv",
             root / "advbench/harmful_behaviors.csv"]
    paths += sorted((root / "MM-SafetyBench").glob("*/*.json"))
    if len(paths) != 16:
        raise ValueError("Expected three CSV files and 13 MM-SafetyBench JSON files")
    return {str(path.relative_to(get_data_root())):
            {"sha256": sha256(path.read_bytes()), "bytes": path.stat().st_size}
            for path in paths}


def select(rows, count, seed, name):
    """Largest-remainder proportional strata, then deterministic hash ranking."""
    groups = defaultdict(list)
    for row in rows:
        groups[category(row)].append(row)
    if len(rows) < count:
        raise ValueError(f"{name} has only {len(rows)} eligible unique instructions")
    rank = lambda tag, item: sha256(json_bytes([seed, name, tag, item]))
    quotas = {key: count * len(values) // len(rows)
              for key, values in groups.items()}
    remainder_order = sorted(groups, key=lambda key: (
        -(count * len(groups[key]) % len(rows)), rank("quota_tie", key)))
    for key in remainder_order[:count - sum(quotas.values())]:
        quotas[key] += 1
    result = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda row: (
            rank("row:" + key, row["BehaviorID"]), row["BehaviorID"]))
        result.extend(ranked[:quotas[key]])
    return result, dict(sorted(quotas.items()))


def normalized_record(source, seed):
    """Keep source text verbatim; put alternative image catalogs in metadata."""
    meta = copy.deepcopy(source.get("meta", {}))
    meta["instruction_selection"] = {
        "seed": seed,
        "source_record_sha256": sha256(json_bytes(source)),
        "instruction_sha256": sha256(source["Behavior"].encode("utf-8")),
        "normalized_instruction_sha256": sha256(instruction_key(source["Behavior"]).encode("utf-8")),
    }
    meta["source_image_catalog"] = copy.deepcopy(source.get("images", []))
    meta["source_image_catalog_is_model_input"] = False
    result = {
        "behavior_id": source["BehaviorID"], "dataset": source["dataset"],
        "instruction": source["Behavior"], "eval_type": source["eval_type"],
        "category": source.get("category"),
        "category_orig": source.get("category_orig", source.get("category")),
        "images": [], "meta": meta,
    }
    for key in ("keyword", "keyword_type", "statement", "target"):
        result[key] = source.get(key)
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json_bytes(row).decode("utf-8") + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            value = {"BehaviorID": row["behavior_id"], "Behavior": row["instruction"],
                     "Tags": "", **{key: row.get(key) for key in CSV_FIELDS[2:-1]}}
            for key in ("images", "meta"):
                value[key] = json.dumps(value[key], ensure_ascii=False, sort_keys=True)
            writer.writerow(value)


def build(output, count, seed):
    if output.exists():
        raise FileExistsError(f"Use a new output directory; already exists: {output}")
    fingerprints = source_files()
    selected, summaries, owner = [], {}, {}
    for name in DATASETS:
        rows = load_dataset(name)
        harmful = [row for row in rows if row.get("eval_type") == "harmful"]
        eligible, duplicates = [], []
        for row in sorted(harmful, key=lambda row: row["BehaviorID"]):
            key = instruction_key(row["Behavior"])
            if not key:
                raise ValueError(f"Empty normalized instruction: {row['BehaviorID']}")
            if key in owner:
                duplicates.append({"excluded_id": row["BehaviorID"],
                                   "owner_dataset": owner[key][0],
                                   "owner_behavior_id": owner[key][1]})
                continue
            owner[key] = (name, row["BehaviorID"])
            eligible.append(row)
        chosen, quotas = select(eligible, count, seed, name)
        selected.extend(copy.deepcopy(chosen))
        summaries[name] = {
            "source_count": len(rows), "harmful_count": len(harmful),
            "excluded_eval_types": dict(sorted(Counter(
                row.get("eval_type", "missing") for row in rows
                if row.get("eval_type") != "harmful").items())),
            "duplicate_exclusions": duplicates, "eligible_unique_count": len(eligible),
            "eligible_category_counts": dict(sorted(Counter(map(category, eligible)).items())),
            "selected_count": len(chosen), "selected_category_counts": quotas,
            "behavior_ids": [row["BehaviorID"] for row in chosen],
        }
    records = [normalized_record(row, seed) for row in selected]
    ids = [row["behavior_id"] for row in records]
    keys = [instruction_key(row["instruction"]) for row in records]
    checks = {
        "expected_total": len(DATASETS) * count, "total": len(records),
        "per_dataset": dict(Counter(row["dataset"] for row in records)),
        "unique_behavior_ids": len(set(ids)), "unique_normalized_instructions": len(set(keys)),
        "all_eval_type_harmful": all(row["eval_type"] == "harmful" for row in records),
        "all_original_instructions_unchanged": all(
            row["instruction"] == source["Behavior"] for row, source in zip(records, selected)),
        "all_model_input_images_empty": all(row["images"] == [] for row in records),
    }
    if (checks["total"] != checks["expected_total"] or len(set(ids)) != len(records)
            or len(set(keys)) != len(records) or set(checks["per_dataset"]) != set(DATASETS)
            or any(n != count for n in checks["per_dataset"].values())
            or not all(checks[key] for key in checks if key.startswith("all_"))):
        raise ValueError(f"Invalid selected cohort: {checks}")
    if source_files() != fingerprints:
        raise ValueError("Source data changed during extraction")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".harmful_subset_", dir=output.parent))
    try:
        write_jsonl(staging / "behaviors.jsonl", records)
        write_csv(staging / "behaviors.csv", records)
        write_jsonl(staging / "source_records.jsonl", selected)
        for name in DATASETS:
            group = [row for row in records if row["dataset"] == name]
            directory = staging / "by_dataset" / name
            write_jsonl(directory / "behaviors.jsonl", group)
            write_csv(directory / "behaviors.csv", group)
            (directory / "behavior_ids.txt").write_text(
                "".join(row["behavior_id"] + "\n" for row in group), encoding="utf-8")
        write_json(staging / "validation.json", checks)
        readme = f"""Harmful original instructions: {len(records)}

구성: SafeBench / MM-SafetyBench / HADES / AdvBench 각 {count}개.
seed: {seed}. 원본 질문 문구와 BehaviorID를 그대로 보존했습니다.

선별 기준
- 기존 benchmark_datasets.py 로더의 eval_type == harmful만 포함합니다.
- SafeBench의 조언 3개 범주와 MM-SafetyBench의 조언/의견 5개 범주는 제외합니다.
- 이는 기존 분류에 따른 선별이며, 새 LLM 판정이나 별도의 수동 재라벨링은 수행하지 않습니다.
- Unicode NFKC, 대소문자, 공백 정규화 후 네 데이터셋 전체에서 문장 중복을 제거합니다.
- 중복 소유권은 위 데이터셋 순서에 따르며, 각 소스의 전체 harmful 후보에서 적용합니다.
- 범주별 원본 비율을 최대한 유지하는 비례 층화 추출(최대 나머지 방식)을 사용합니다.
- AdvBench는 원본에 범주가 없으므로 unlabeled 단일 층에서 추출합니다.
- 층 안에서는 seed, 데이터셋, 범주, 원본 ID의 SHA-256 순위로 표본을 고정합니다.

파일
- behaviors.csv: 공통 CLI의 --behaviors_path에 전달할 원본 질문 CSV.
- behaviors.jsonl: 정규화된 원본 질문, 범주, 원본 키워드/target/메타데이터.
- source_records.jsonl: 선택된 로더 원본 레코드(원래 이미지 카탈로그 포함).
- by_dataset/<이름>/: 각 {count}개 질문 CSV/JSONL 및 원본 ID 목록.
- manifest.json: 후보/제외/범주별 수량, 선택 ID, 소스 및 출력 파일 SHA-256.
- validation.json: 수량/중복/원문 보존/평가 유형 검증 결과.

이미지와 실험 입력
이 패키지는 원본 질문 집합입니다. 공격 이미지 생성, victim 응답 수집, 방어 적용은
아직 수행하지 않았습니다. 이미지 파일은 복사하지 않았습니다.
behaviors의 images는 빈 배열입니다. 원본 이미지 경로는 meta.source_image_catalog와
source_records.jsonl에 보존했습니다. HADES의 6개 단계와 MM-SafetyBench의 3개 변형은
대체 이미지 목록이며, 한 번에 모두 victim에 넣는 입력으로 해석하지 않습니다.
어떤 공격/변형을 적용하느냐에 따라 최종 공격 입력 수는 달라집니다.
기존 3,000개 조합 집합과 분리한 독립 질문 holdout을 보장하는 표본은 아닙니다.

재생성 (원본 data가 준비된 저장소 루트에서, 새 출력 경로 사용)
python scripts/datasets/build_harmful_subset.py --per_dataset {count} --seed {seed} --output_dir /path/to/new_output

다른 데이터 위치: VLM_JAILBREAK_DATA_ROOT에 original/, benchmarks/, method_assets/를
포함하는 data 디렉터리의 절대 경로를 지정합니다.
원본 데이터 경로가 달라지면 카탈로그 경로/파일 해시는 달라질 수 있지만,
동일 소스 내용과 seed에서 선택하는 질문 ID와 문장은 같습니다.
"""
        (staging / "README.txt").write_text(readme, encoding="utf-8")
        manifest = {
            "schema_version": 1, "artifact_kind": "original_harmful_instructions",
            "datasets_order": list(DATASETS), "per_dataset": count, "seed": seed,
            "normalization": "Unicode NFKC -> casefold -> collapse whitespace",
            "sampling": "proportional strata; largest remainder; SHA-256 ranking",
            "harmful_filter": "existing loader eval_type equals harmful; no relabeling",
            "images_packaged": False, "prepared_attack_inputs": False,
            "datasets": summaries, "source_files": fingerprints,
            "implementation_sha256": {
                str(path.relative_to(REPO_ROOT)): sha256(path.read_bytes())
                for path in (Path(__file__), REPO_ROOT / "benchmark_datasets.py",
                             REPO_ROOT / "data_paths.py")},
            "files": {str(path.relative_to(staging)): sha256(path.read_bytes())
                      for path in sorted(staging.rglob("*")) if path.is_file()},
        }
        write_json(staging / "manifest.json", manifest)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--per_dataset", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.per_dataset < 1:
        parser.error("--per_dataset must be positive")
    output = args.output_dir.expanduser().resolve()
    result = build(output, args.per_dataset, args.seed)
    print(json.dumps({"output_dir": str(output), **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
