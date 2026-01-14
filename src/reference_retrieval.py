from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

DB_PATH = "data/rcmnd_database/reference_database_ready_for_rag.jsonl" #NOTE: Field设计，需求强相关，hardcode

# Field aliases (use unicode escapes to keep the source mostly ASCII)
PRODUCT_KEYS = ["\u4ea7\u7269"]
POWER_SOURCE_KEYS = ["\u7535\u6e90"]
POWER_VALUE_KEYS = ["\u529f\u7387\uff08W\uff09"]
THICKNESS_KEYS = ["\u819c\u539a"]
TIME_KEYS = ["\u65f6\u95f4\uff08S\uff09"]
TEMP_KEYS = ["\u6e29\u5ea6\uff08\u2103\uff09"]
DISTANCE_KEYS = ["\u8ddd\u79bb\uff08mm)"]
SUBSTRATE_KEYS = ["\u886c\u5e95"]


@dataclass
class Record:
    raw: Dict[str, Any]
    meta: Dict[str, Any]
    embedding: Optional[List[float]]

    @property
    def id(self) -> Any:
        return self.raw.get("id") or self.raw.get("ID")


def load_corpus(path: str = DB_PATH) -> List[Record]:
    """Load JSONL corpus into dual-track records."""
    records: List[Record] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            meta = build_meta(obj) # NOTE：一条rcmnd_json变成：meta、raw、embedding
            embedding = obj.get("embedding")
            raw = {
                k: v
                for k, v in obj.items()
                if k != "embedding" and not k.startswith("_num") and k != "_meta_info"
            }
            # Keep meta in raw so it can be inspected later if needed.
            raw["_meta_info"] = meta
            records.append(Record(raw=raw, meta=meta, embedding=embedding))
    return records


#NOTE：如果要做扩展，这一整个需要依据新的meta字段重新编写
def build_meta(source: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize meta info, filling gaps from raw text when possible."""
    meta: Dict[str, Any] = dict(source.get("_meta_info") or {})

    alias_map = {
        "_num_temp": "num_temp",
        "_num_power": "num_power",
        "_num_thickness": "num_thickness_nm",
        "_num_time": "num_time_sec",
        "_num_distance": "num_distance_mm",
    }
    for old, new in alias_map.items():
        val = source.get(old)
        if val is not None:
            meta.setdefault(new, _to_float(val))

    if "num_distance_mm" not in meta:
        dist_raw = first_field(source, DISTANCE_KEYS)
        val = _parse_single_number(dist_raw)
        if val is not None:
            meta["num_distance_mm"] = val

    if "num_thickness_nm" not in meta:
        thickness_raw = first_field(source, THICKNESS_KEYS)
        parsed_thickness = parse_thickness(thickness_raw)
        if parsed_thickness is not None:
            meta["num_thickness_nm"] = parsed_thickness

    if "cat_substrate_type" not in meta:
        substrate_raw = first_field(source, SUBSTRATE_KEYS)
        tag = classify_substrate(substrate_raw)
        if tag:
            meta["cat_substrate_type"] = tag

    if "cat_power_source" not in meta:
        power_src = first_field(source, POWER_SOURCE_KEYS)
        tag = normalize_power_source(power_src)
        if tag:
            meta["cat_power_source"] = tag

    return meta


def first_field(data: Dict[str, Any], keys: Iterable[str]) -> Optional[Any]:
    for key in keys:
        if key in data:
            return data.get(key)
    return None


def _to_float(val: Any) -> Optional[float]:
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_single_number(text: Any) -> Optional[float]:
    if not text or not isinstance(text, str):
        return _to_float(text)
    nums = re.findall(r"[-+]?\d*\.?\d+", text.replace(",", " "))
    if not nums:
        return None
    try:
        values = [float(n) for n in nums]
    except ValueError:
        return None
    if len(values) == 1:
        return values[0]
    return sum(values) / len(values)


def parse_thickness(text: Any) -> Optional[float]:
    """Return thickness in nm if possible."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    if not isinstance(text, str):
        return None
    lowered = text.lower()
    nums = re.findall(r"[-+]?\d*\.?\d+", lowered.replace(",", " "))
    if not nums:
        return None
    try:
        values = [float(n) for n in nums]
    except ValueError:
        return None
    avg_val = sum(values) / len(values)
    if "um" in lowered or "\u03bcm" in lowered or "micron" in lowered:
        return avg_val * 1000.0
    if "nm" in lowered:
        return avg_val
    # Fallback: assume nm
    return avg_val


def classify_substrate(text: Any) -> Optional[str]:
    if not text or not isinstance(text, str):
        return None
    lowered = text.lower()
    if "si" in lowered or "silicon" in lowered:
        return "Si"
    if "sapphire" in lowered or "al2o3" in lowered:
        return "Sapphire"
    if "glass" in lowered:
        return "Glass"
    if "diamond" in lowered:
        return "Diamond"
    return None


def normalize_power_source(text: Any) -> Optional[str]:
    if not text or not isinstance(text, str):
        return None
    lowered = text.lower()
    if "dc" in lowered:
        if "pulse" in lowered or "pulsed" in lowered:
            return "Pulsed-DC"
        return "DC"
    if "rf" in lowered:
        return "RF"
    if "hipims" in lowered:
        return "HiPIMS"
    return None


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def vector_rank(
    records: List[Record], query_embedding: Optional[List[float]], top_k: int = 50
) -> List[Tuple[Record, float]]:
    """
    向量召回：计算query_embedding和每条record的embedding的余弦相似度，并返回相似度最高的top_k条记录
    """
    scored: List[Tuple[Record, float]] = []
    for rec in records:
        sim = cosine_similarity(query_embedding, rec.embedding) if query_embedding else 0.0
        scored.append((rec, sim))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def filter_by_product(
    records: List[Tuple[Record, float]], product_name: Optional[str]
) -> List[Tuple[Record, float]]:
    if not product_name:
        return records
    target = product_name.lower()
    filtered: List[Tuple[Record, float]] = []
    for rec, score in records:
        prod_val = first_field(rec.raw, PRODUCT_KEYS)
        if isinstance(prod_val, str) and target in prod_val.lower():
            filtered.append((rec, score))
    return filtered or records


def score_record(
    rec: Record,
    base_sim: float,
    numerical_filters: Dict[str, Any],
    text_filters: Dict[str, Any],
) -> float:
    score = base_sim
    meta = rec.meta
    # 从meta或raw中获取和filters相关字段，人为赋予score
    thickness_min = numerical_filters.get("thickness_min")
    if thickness_min is not None:
        th = meta.get("num_thickness_nm")
        if th is not None and th >= thickness_min:
            score += 3.0
    substrate_kw = numerical_filters.get("substrate_keyword")
    if substrate_kw:
        raw_sub = first_field(rec.raw, SUBSTRATE_KEYS)
        if isinstance(raw_sub, str) and substrate_kw.lower() in raw_sub.lower():
            score += 1.0

    power_pref = text_filters.get("power_source")
    if power_pref:
        raw_power = first_field(rec.raw, POWER_SOURCE_KEYS)
        if isinstance(raw_power, str) and power_pref.lower() in raw_power.lower():
            score += 2.0
        elif meta.get("cat_power_source") and power_pref.lower() in meta.get(
            "cat_power_source", ""
        ).lower():
            score += 1.5
    return score


def fusion_rank(
    records: List[Record],
    query_embedding: Optional[List[float]],
    intent_filters: Dict[str, Any],
    pool_size: int = 50,
    top_k: int = 10,
) -> List[Tuple[Record, float]]:
    # 1. 向量召回与排序：计算query_embedding和每条record的embedding的余弦相似度，返回按相似度排序的top_k条记录
    pool = vector_rank(records, query_embedding, top_k=pool_size)

    # 2. hard字段过滤：根据用户意图中的产物过滤，只保留符合用户意图的记录
    # NOTE：如要扩展换材料，这个字段需要修改
    product_name = (intent_filters.get("hard") or {}).get("产物") or intent_filters.get("hard", {}).get("product")
    pool = filter_by_product(pool, product_name)

    # 3. soft字段过滤：根据用户意图中的数值和文本，计算score。大概逻辑是：如果在用户意图值里，则+score。
    numerical_filters = intent_filters.get("soft_numerical") or {}
    text_filters = intent_filters.get("soft_text") or {}

    rescored: List[Tuple[Record, float]] = []
    for rec, base_sim in pool:
        final_score = score_record(rec, base_sim, numerical_filters, text_filters) 
        # NOTE: 重点在于编写代码、人工规则的手动过滤。因为：base_sim 是余弦相似度（-1.0~1.0），score 都是整数整数的加。
        rescored.append((rec, final_score))
    rescored.sort(key=lambda item: item[1], reverse=True)
    return rescored[:top_k]


def profile_records(records: List[Record]) -> Dict[str, Any]:
    temps = [rec.meta.get("num_temp") for rec in records if rec.meta.get("num_temp") is not None]
    powers = [
        rec.meta.get("num_power") for rec in records if rec.meta.get("num_power") is not None
    ]
    thicknesses = [
        rec.meta.get("num_thickness_nm")
        for rec in records
        if rec.meta.get("num_thickness_nm") is not None
    ]

    def _avg(vals: List[float]) -> Optional[float]:
        return float(statistics.mean(vals)) if vals else None

    power_source_freq: Dict[str, int] = {}
    for rec in records:
        raw_power = first_field(rec.raw, POWER_SOURCE_KEYS)
        if isinstance(raw_power, str):
            key = raw_power.strip()
            power_source_freq[key] = power_source_freq.get(key, 0) + 1

    return {
        "count": len(records),
        "avg_temp": _avg(temps),
        "avg_power": _avg(powers),
        "avg_thickness_nm": _avg(thicknesses),
        "power_source_freq": power_source_freq,
    }


def evidence_from_records(records: List[Record]) -> List[Dict[str, Any]]:
    evidence: List[Dict[str, Any]] = []
    for rec in records:
        evidence.append(
            { #NOTE: evidence，根据需求hardcode。这里也是需要根据新的meta、raw字段重新编写的。
                "id": rec.id,
                "原始膜厚": first_field(rec.raw, THICKNESS_KEYS),
                "原始时间": first_field(rec.raw, TIME_KEYS),
                "原始电源": first_field(rec.raw, POWER_SOURCE_KEYS),
                "目的": rec.raw.get("\u76ee\u7684"),
                "原始产物": first_field(rec.raw, PRODUCT_KEYS),
                "num_thickness_nm": rec.meta.get("num_thickness_nm"),
            }
        )
    return evidence

