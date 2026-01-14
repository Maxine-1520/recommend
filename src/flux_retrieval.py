# -*- coding: utf-8 -*-
"""
flux_retrieval: Flux制备参数推荐的检索模块

基于reference_retrieval.py，适配flux字段结构
"""
from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

DB_PATH = "data/rcmnd_database/flux_database_ready_for_rag.jsonl"

# Field aliases for flux
PRODUCT_KEYS = ["产物"]
METHOD_KEYS = ["生长方法"]
FLUX_INFO_KEYS = ["助熔剂信息"]
CONTAINER_KEYS = ["容器"]
SEPARATION_KEYS = ["分离方式"]
CRYSTAL_INFO_KEYS = ["产物晶体的信息"]
OBJECTIVE_KEYS = ["目的"]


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
            meta = build_meta(obj)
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


def build_meta(source: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize meta info for flux fields, filling gaps from raw text when possible."""
    meta: Dict[str, Any] = dict(source.get("_meta_info") or {})

    # 提取数值字段
    # 温度字段
    temp_fields = [
        "次高温段温度",
        "最高温段保温温度",
        "低温段保温温度",
        "分离温度",
    ]
    for field in temp_fields:
        val = _parse_temperature(source.get(field, ""))
        if val is not None:
            meta[f"num_{field}"] = val

    # 时间字段
    time_fields = [
        "升温到次高温时间",
        "次高温段保温时间",
        "升温到最高温时间",
        "最高温段保温时间",
        "降温时间",
        "低温段保温时间",
    ]
    for field in time_fields:
        val = _parse_time(source.get(field, ""))
        if val is not None:
            meta[f"num_{field}"] = val

    # 速率字段
    rate_fields = ["降温速率", "冷却速率"]
    for field in rate_fields:
        val = _parse_rate(source.get(field, ""))
        if val is not None:
            meta[f"num_{field}"] = val

    # 文本字段分类
    flux_info = first_field(source, FLUX_INFO_KEYS)
    if flux_info and isinstance(flux_info, str) and flux_info.strip():
        meta["cat_flux_info"] = flux_info.strip()

    container = first_field(source, CONTAINER_KEYS)
    if container and isinstance(container, str) and container.strip():
        meta["cat_container"] = container.strip()

    separation = first_field(source, SEPARATION_KEYS)
    if separation and isinstance(separation, str) and separation.strip():
        meta["cat_separation"] = separation.strip()

    return meta


def first_field(data: Dict[str, Any], keys: Iterable[str]) -> Optional[Any]:
    """Get first available field from keys."""
    for key in keys:
        if key in data:
            val = data.get(key)
            if val and val != "":
                return val
    return None


def _to_float(val: Any) -> Optional[float]:
    """Convert value to float."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_single_number(text: Any) -> Optional[float]:
    """Parse a single number from text."""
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


def _parse_temperature(text: Any) -> Optional[float]:
    """Parse temperature from text, convert to Celsius."""
    if not text or not isinstance(text, str):
        return None
    
    text_lower = text.lower()
    nums = re.findall(r"[-+]?\d*\.?\d+", text_lower)
    if not nums:
        return None
    
    try:
        val = float(nums[0])
    except ValueError:
        return None
    
    # 转换单位
    if "k" in text_lower and "°" not in text_lower and "℃" not in text_lower:
        # 假设是开尔文，转换为摄氏度
        val = val - 273.15
    elif "f" in text_lower or "°f" in text_lower:
        # 华氏度转摄氏度
        val = (val - 32) * 5 / 9
    
    return val


def _parse_time(text: Any) -> Optional[float]:
    """Parse time from text, convert to hours."""
    if not text or not isinstance(text, str):
        return None
    
    text_lower = text.lower()
    nums = re.findall(r"[-+]?\d*\.?\d+", text_lower)
    if not nums:
        return None
    
    try:
        val = float(nums[0])
    except ValueError:
        return None
    
    # 转换单位
    if "min" in text_lower or "分钟" in text_lower:
        val = val / 60.0
    elif "s" in text_lower or "sec" in text_lower or "秒" in text_lower:
        val = val / 3600.0
    elif "day" in text_lower or "天" in text_lower:
        val = val * 24.0
    # h, hr, hour, 小时 默认就是小时
    
    return val


def _parse_rate(text: Any) -> Optional[float]:
    """Parse cooling/heating rate from text, convert to °C/h."""
    if not text or not isinstance(text, str):
        return None
    
    text_lower = text.lower()
    # 匹配 "数字 单位/时间单位" 格式，如 "1 K/h", "1.5°C/h"
    pattern = r"([-+]?\d*\.?\d+)\s*([km]?[°c]?)\s*/?\s*([hm]?[in]?)?"
    match = re.search(pattern, text_lower)
    if not match:
        # 尝试简单数字提取
        nums = re.findall(r"[-+]?\d*\.?\d+", text_lower)
        if nums:
            try:
                return float(nums[0])
            except ValueError:
                return None
        return None
    
    try:
        val = float(match.group(1))
    except (ValueError, IndexError):
        return None
    
    unit = match.group(2) if match.group(2) else ""
    time_unit = match.group(3) if match.group(3) else ""
    
    # 单位转换
    if "k" in unit and "°" not in unit and "c" not in unit:
        # 开尔文，需要转换
        pass  # 速率通常用K/h，保持原值
    elif "f" in unit or "°f" in unit:
        # 华氏度转摄氏度
        val = val * 5 / 9
    
    return val


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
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
    """向量召回：计算query_embedding和每条record的embedding的余弦相似度"""
    scored: List[Tuple[Record, float]] = []
    for rec in records:
        sim = cosine_similarity(query_embedding, rec.embedding) if query_embedding else 0.0
        scored.append((rec, sim))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def filter_by_hard_fields(
    records: List[Tuple[Record, float]],
    product_name: Optional[str],
    method_keyword: Optional[str],
) -> List[Tuple[Record, float]]:
    """Hard字段过滤：目标产物和生长方法"""
    if not product_name and not method_keyword:
        return records
    
    filtered: List[Tuple[Record, float]] = []
    
    for rec, score in records:
        match = True
        
        # 目标产物过滤
        if product_name:
            prod_val = first_field(rec.raw, PRODUCT_KEYS)
            if not prod_val or not isinstance(prod_val, str):
                match = False
            elif product_name.lower() not in prod_val.lower():
                match = False
        
        # 生长方法过滤
        if match and method_keyword:
            method_val = first_field(rec.raw, METHOD_KEYS)
            if not method_val or not isinstance(method_val, str):
                match = False
            elif method_keyword.lower() not in method_val.lower():
                match = False
        
        if match:
            filtered.append((rec, score))
    
    return filtered or records


def score_record(
    rec: Record,
    base_sim: float,
    numerical_filters: Dict[str, Any],
    text_filters: Dict[str, Any],
) -> float:
    """计算记录的soft过滤得分"""
    score = base_sim
    
    # soft_text过滤：助熔剂信息、容器匹配 +3分
    flux_keyword = text_filters.get("助熔剂信息")
    if flux_keyword:
        flux_val = first_field(rec.raw, FLUX_INFO_KEYS)
        if flux_val and isinstance(flux_val, str) and flux_keyword.lower() in flux_val.lower():
            score += 3.0
    
    container_keyword = text_filters.get("容器")
    if container_keyword:
        container_val = first_field(rec.raw, CONTAINER_KEYS)
        if container_val and isinstance(container_val, str) and container_keyword.lower() in container_val.lower():
            score += 3.0
    
    # soft_numerical过滤：产物晶体尺寸/质量满足要求 +2分
    crystal_size_min = numerical_filters.get("产物晶体尺寸")
    crystal_quality = numerical_filters.get("产物晶体质量")
    
    if crystal_size_min is not None or crystal_quality:
        crystal_info = first_field(rec.raw, CRYSTAL_INFO_KEYS)
        if crystal_info and isinstance(crystal_info, str):
            # 尝试从crystal_info中解析尺寸
            if crystal_size_min is not None:
                # 简单匹配：查找数字和mm
                size_match = re.search(r"(\d+\.?\d*)\s*mm", crystal_info.lower())
                if size_match:
                    try:
                        size_val = float(size_match.group(1))
                        if size_val >= crystal_size_min:
                            score += 2.0
                    except ValueError:
                        pass
            
            # 质量匹配（文本包含）
            if crystal_quality and crystal_quality.lower() in crystal_info.lower():
                score += 2.0
    
    return score


def fusion_rank(
    records: List[Record],
    query_embedding: Optional[List[float]],
    intent_filters: Dict[str, Any],
    pool_size: int = 50,
    top_k: int = 10,
) -> List[Tuple[Record, float]]:
    """混合检索+融合排序"""
    # 1. 向量召回
    pool = vector_rank(records, query_embedding, top_k=pool_size)
    
    # 2. hard字段过滤
    hard_filters = intent_filters.get("hard") or {}
    product_name = hard_filters.get("目标产物") or hard_filters.get("产物")
    method_keyword = None
    if hard_filters.get("生长方法"):
        method_keyword = hard_filters.get("生长方法")
    elif "flux" in str(intent_filters).lower():
        # 如果用户意图中提到flux，使用"flux"作为关键词
        method_keyword = "flux"
    
    pool = filter_by_hard_fields(pool, product_name, method_keyword)
    
    # 3. soft字段过滤和评分
    numerical_filters = intent_filters.get("soft_numerical") or {}
    text_filters = intent_filters.get("soft_text") or {}
    
    rescored: List[Tuple[Record, float]] = []
    for rec, base_sim in pool:
        final_score = score_record(rec, base_sim, numerical_filters, text_filters)
        rescored.append((rec, final_score))
    
    rescored.sort(key=lambda item: item[1], reverse=True)
    return rescored[:top_k]


def profile_records(records: List[Record]) -> Dict[str, Any]:
    """统计画像：数值字段平均值和文本字段频次"""
    # 数值字段统计
    temp_fields = [
        "num_次高温段温度",
        "num_最高温段保温温度",
        "num_低温段保温温度",
        "num_分离温度",
    ]
    time_fields = [
        "num_升温到次高温时间",
        "num_次高温段保温时间",
        "num_升温到最高温时间",
        "num_最高温段保温时间",
        "num_降温时间",
        "num_低温段保温时间",
    ]
    rate_fields = ["num_降温速率", "num_冷却速率"]
    
    def _avg(vals: List[float]) -> Optional[float]:
        return float(statistics.mean(vals)) if vals else None
    
    # 收集所有数值
    all_temps = []
    all_times = []
    all_rates = []
    
    for rec in records:
        meta = rec.meta
        for field in temp_fields:
            val = meta.get(field)
            if val is not None:
                all_temps.append(val)
        for field in time_fields:
            val = meta.get(field)
            if val is not None:
                all_times.append(val)
        for field in rate_fields:
            val = meta.get(field)
            if val is not None:
                all_rates.append(val)
    
    # 文本字段频次统计
    flux_info_freq: Dict[str, int] = {}
    container_freq: Dict[str, int] = {}
    separation_freq: Dict[str, int] = {}
    
    for rec in records:
        flux_info = rec.meta.get("cat_flux_info")
        if flux_info:
            flux_info_freq[flux_info] = flux_info_freq.get(flux_info, 0) + 1
        
        container = rec.meta.get("cat_container")
        if container:
            container_freq[container] = container_freq.get(container, 0) + 1
        
        separation = rec.meta.get("cat_separation")
        if separation:
            separation_freq[separation] = separation_freq.get(separation, 0) + 1
    
    result = {
        "count": len(records),
        "avg_temp": _avg(all_temps),
        "avg_time_h": _avg(all_times),
        "avg_rate": _avg(all_rates),
    }
    
    if flux_info_freq:
        result["助熔剂信息_freq"] = flux_info_freq
    if container_freq:
        result["容器_freq"] = container_freq
    if separation_freq:
        result["分离方式_freq"] = separation_freq
    
    return result


def evidence_from_records(records: List[Record]) -> List[Dict[str, Any]]:
    """从records中提取关键字段作为evidence"""
    evidence: List[Dict[str, Any]] = []
    for rec in records:
        evidence.append({
            "id": rec.id,
            "产物": first_field(rec.raw, PRODUCT_KEYS),
            "生长方法": first_field(rec.raw, METHOD_KEYS),
            "助熔剂信息": first_field(rec.raw, FLUX_INFO_KEYS),
            "容器": first_field(rec.raw, CONTAINER_KEYS),
            "产物晶体的信息": first_field(rec.raw, CRYSTAL_INFO_KEYS),
            "目的": first_field(rec.raw, OBJECTIVE_KEYS),
            "升温时间": rec.raw.get("升温到最高温时间", ""),
            "最高温段温度": rec.raw.get("最高温段保温温度", ""),
            "最高温段保温时间": rec.raw.get("最高温段保温时间", ""),
            "降温速率": rec.raw.get("降温速率", ""),
            "降温时间": rec.raw.get("降温时间", ""),
            "低温段温度": rec.raw.get("低温段保温温度", ""),
            "低温段保温时间": rec.raw.get("低温段保温时间", ""),
            "分离温度": rec.raw.get("分离温度", ""),
            "分离方法": rec.raw.get("分离方式", ""),
        })
    return evidence
