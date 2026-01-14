# -*- coding: utf-8 -*-
"""
flux_tuijian_api: Flux制备参数推荐API

Pipeline:
1) Parse user intent into structured filters.
2) Hybrid retrieval + fusion scoring over dual-track data.
3) Profiling + prompt assembly for the reasoner LLM.
4) Output a long rationale plus a JSON plan with trace information.
"""
from __future__ import annotations

import argparse
import json
import logging
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict, List, Optional

from reference_api import get_chat_response, get_embedding
from flux_retrieval import (
    DB_PATH,
    Record,
    evidence_from_records,
    fusion_rank,
    load_corpus,
    profile_records,
)

# Keep logging concise.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

# Load corpus once at import time.
CORPUS: List[Record] = load_corpus(DB_PATH)


def parse_user_intent(user_query: str) -> Dict[str, Any]:
    """Use LLM to parse intent; fall back to a lightweight default on failure."""
    system_prompt = "你是一个检索意图解析器，只输出紧凑JSON。"
    user_prompt = f"""
将用户需求转为JSON，不要解释。字段：
filters.hard.目标产物: 若提到具体产物（如 BaFe2As2）填入字符串，否则 null
filters.hard.生长方法: 若提到生长方法（如 flux、self-flux）填入字符串，否则 null
filters.soft_numerical.产物晶体尺寸: 若提到尺寸要求（单位mm），填入数值，否则 null
filters.soft_numerical.产物晶体质量: 若提到质量要求（如高质量、大尺寸），填入描述字符串，否则 null
filters.soft_text.助熔剂信息: 若提到助熔剂关键词，填入字符串，否则 null
filters.soft_text.容器: 若提到容器关键词（如坩埚、石英管），填入字符串，否则 null
filters.soft_vector: 用于向量召回的查询文本（默认使用完整user_query）

用户需求: {user_query}
按以上字段返回 JSON，禁止额外文本。
"""
    try:
        resp = get_chat_response(user_prompt.strip(), system_prompt=system_prompt, temperature=0.0)
        parsed = json.loads(resp)
        return _normalize_filters(parsed)
    except Exception as exc:  # noqa: BLE001
        logging.warning("Intent parse failed, using fallback: %s", exc)
        return {
            "filters": {
                "hard": {},
                "soft_vector": user_query,
                "soft_numerical": {},
                "soft_text": {},
            }
        }


def _normalize_filters(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize filters structure."""
    filters = parsed.get("filters") if isinstance(parsed, dict) else {}
    return {
        "filters": {
            "hard": filters.get("hard") or {},
            "soft_vector": filters.get("soft_vector") or "",
            "soft_numerical": filters.get("soft_numerical") or {},
            "soft_text": filters.get("soft_text") or {},
        }
    }


def _format_stats(stats: Dict[str, Any]) -> str:
    """格式化统计信息"""
    parts = []
    
    if stats.get("avg_temp") is not None:
        parts.append(f"平均温度约 {stats['avg_temp']:.1f} ℃")
    if stats.get("avg_time_h") is not None:
        parts.append(f"平均时间约 {stats['avg_time_h']:.1f} 小时")
    if stats.get("avg_rate") is not None:
        parts.append(f"平均速率约 {stats['avg_rate']:.1f} ℃/h")
    
    # 文本字段频次
    if stats.get("助熔剂信息_freq"):
        freq_str = ", ".join(
            f"{k}: {v}次" for k, v in stats["助熔剂信息_freq"].items()
        )
        parts.append(f"助熔剂分布: {freq_str}")
    
    if stats.get("容器_freq"):
        freq_str = ", ".join(
            f"{k}: {v}次" for k, v in stats["容器_freq"].items()
        )
        parts.append(f"容器分布: {freq_str}")
    
    if stats.get("分离方式_freq"):
        freq_str = ", ".join(
            f"{k}: {v}次" for k, v in stats["分离方式_freq"].items()
        )
        parts.append(f"分离方式分布: {freq_str}")
    
    return "；".join(parts) if parts else "暂无统计信息"


def build_reasoning_prompt(
    user_query: str,
    intent: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> str:
    """构建推理prompt，包含23个推荐字段的输出要求"""
    evidence_lines = []
    for idx, item in enumerate(evidence, 1):
        evidence_lines.append(
            f"[{idx}] ID:{item.get('id')} | 产物: {item.get('产物')} "
            f"| 生长方法: {item.get('生长方法')} | 助熔剂信息: {item.get('助熔剂信息')} "
            f"| 容器: {item.get('容器')} | 最高温段温度: {item.get('最高温段温度')} "
            f"| 最高温段保温时间: {item.get('最高温段保温时间')} | 降温速率: {item.get('降温速率')} "
            f"| 产物晶体的信息: {item.get('产物晶体的信息')} | 目的: {item.get('目的')}"
        )

    # 23个推荐字段列表
    field_descriptions = """
推荐输出JSON必须包含以下23个字段：

数值型字段（输出为范围 [最小值, 最大值]）：
- 升温到次高温时间: 达到次高温度所花费的时间（小时）
- 次高温段温度: 升到最高温前的次高温度（℃）
- 次高温段保温时间: 次高温段的保温时间（小时）
- 升温到最高温时间: 达到升温温度所花费的总时间（小时）
- 最高温段保温温度: 助熔剂溶液在生长过程中的高温段保温温度（℃）
- 最高温段保温时间: 在高温段保温温度持续的时间（小时）
- 降温速率: 高温段保温结束后开始降温后的降温速率（℃/h）
- 降温时间: 高温段保温结束后降温所用时间（小时）
- 低温段保温温度: 降温后在低温段保温的温度（℃）
- 低温段保温时间: 降温后在低温段保温的时间（小时）
- 冷却速率: 低温段保温结束后的冷却速率（℃/h）
- 分离温度: 将生长的晶体从固化的助熔剂中分离出来的温度（℃）

文本型字段（输出为文本字符串）：
- 目标产物: 目标生长的晶体材料化学式
- 生长方法: 晶体的具体生长方法
- 原料: 用于晶体生长的原材料（包含名称、纯度、性状、来源）
- 原料处理: 在Flux方法进行前对原料的处理方法
- 原料摩尔比: 目标晶体组分原料的摩尔比例
- 助熔剂信息: 所选用的助熔剂（溶剂）的化学式和比例
- 籽晶: 是否加入籽晶，辅助晶体生长
- 容器: 装填原料的容器
- 分离方式: 将生长的晶体从固化的助熔剂中分离出来的方法
- 晶体的进一步处理: 对分离出来的晶体的进一步处理的方式
- 产物晶体的信息: 对最终产物的信息描述（尺寸、质量等）
- "trace": {{"evidence_ids": [编号...], "notes": "简要风险提示或理由"}}
"""

    return f"""
你是材料工艺参数推荐专家，必须遵循"原始数据优先，数值仅做辅助"。

用户需求:
{user_query}

意图解析(JSON):
{json.dumps(intent, ensure_ascii=False, indent=2)}

统计参考(基于清洗后 meta 数据):
{_format_stats(stats)}

原始证据(请引用编号):
{chr(10).join(evidence_lines)}

{field_descriptions}

任务:
1) 输出一段不少于120字的中文说明，必须引用 [编号] 解释推荐依据和溯源。
2) 说明中要强调原始字段的判断（如 "最高温段温度 1423 K 来自 [1]"），数值字段仅作为辅助手段。
3) 说明后输出一段严格的 JSON（可被 json.loads 解析），包含上述全部23个字段：
   - 数值型字段输出为范围格式：[最小值, 最大值]
   - 文本型字段输出为文本字符串
   - 字段名必须与上述列表完全一致
4) 不要输出多余文本或 markdown 代码块。
"""


def recommend(user_query: str) -> Dict[str, Any]:
    """推荐主流程"""
    logging.info("Phase 1: 解析用户意图")
    intent = parse_user_intent(user_query)
    filters = intent.get("filters", {})
    query_for_vec = filters.get("soft_vector") or user_query

    logging.info("Phase 2: 生成向量召回 embedding")
    query_embedding = get_embedding(query_for_vec)
    if query_embedding:
        logging.info("Embedding 维度: %d", len(query_embedding))
    else:
        logging.info("Embedding 生成失败，使用0分召回兜底")

    logging.info("Phase 2: 混合检索+融合排序")
    ranked = fusion_rank(CORPUS, query_embedding, intent_filters=filters)
    top_records = [rec for rec, _ in ranked]
    logging.info("Top 结果数量: %d", len(top_records))

    logging.info("Phase 3: 统计画像 & 溯源证据")
    evidence = evidence_from_records(top_records)
    stats = profile_records(top_records)
    logging.info(
        "统计概要: avg_temp=%s, avg_time_h=%s, avg_rate=%s",
        stats.get("avg_temp"),
        stats.get("avg_time_h"),
        stats.get("avg_rate"),
    )

    reasoning_prompt = build_reasoning_prompt(user_query, intent, evidence, stats)
    logging.info("Phase 4: 调用推理 LLM 生成最终回复")
    llm_answer = get_chat_response(
        reasoning_prompt,
        system_prompt="你是一个严谨的科研参数推荐助手，输出溯源充分的答案。",
        temperature=0.3,
        think_budget=4096,
        max_tokens=16384, # NOTE: 因为要输出23个字段，每个字段可能比较长，所以需要设置成16384
    )
    if not llm_answer or not str(llm_answer).strip():
        logging.error("LLM 回复为空，可能是模型或提示词问题")
        logging.info("调试信息: intent=%s", intent)
        logging.info("调试信息: stats=%s", stats)
        logging.info("调试信息: reasoning_prompt=\n%s", reasoning_prompt)

    return {
        "intent": intent,
        "stats": stats,
        "evidence": evidence,
        "top_records": [{"id": rec.id, "raw": rec.raw} for rec in top_records],
        "model_answer": llm_answer,
    }


class _RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.rstrip("/") not in {"/recommend", "/tuijian", "/flux_recommend"}:
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "invalid json"})
            return
        query = payload.get("query") or payload.get("prompt")
        if not query:
            self._send_json(400, {"error": "query is required"})
            return
        logging.info("Handling recommendation for query: %s", query)
        result = recommend(query)
        self._send_json(200, result)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        # Silence default HTTP logging to keep output clean.
        return


def serve(port: int = 8001) -> None:
    """启动HTTP服务"""
    server = HTTPServer(("0.0.0.0", port), _RequestHandler)
    logging.info("flux_tuijian_api server started on port %d", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        logging.info("flux_tuijian_api server stopped")


def main() -> None:
    """主函数"""
    parser = argparse.ArgumentParser(description="Flux制备参数推荐API")
    parser.add_argument("--query", type=str, help="用户需求描述，直接返回推荐结果")
    parser.add_argument("--serve", action="store_true", help="启动HTTP服务，POST /flux_recommend")
    parser.add_argument("--port", type=int, default=8001, help="HTTP服务端口，默认8001")
    args = parser.parse_args()

    if args.serve:
        serve(args.port)
        return

    if args.query:
        result = recommend(args.query)
        print("==== Flux制备参数推荐结果 ====")
        print(result["model_answer"] or "(LLM 无输出)")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
