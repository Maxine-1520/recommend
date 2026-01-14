# -*- coding: utf-8 -*-
"""
tuijian_api: traceable parameter recommendation API.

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
from typing import Any, Dict, List, Optional, Tuple

from reference_api import get_chat_response, get_embedding
from reference_retrieval import (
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
    # NOTE：如要扩展换材料，这个意图解析json需要修改
    user_prompt = f"""
将用户需求转为JSON，不要解释。字段：
filters.hard.产物: 若提到具体产物（如 AlN）填入字符串，否则 null
filters.soft_vector: 用于向量召回的查询文本
filters.soft_numerical.thickness_min: 以 nm 为单位的厚度下限（无则 null）
filters.soft_numerical.substrate_keyword: 若提到衬底关键词（如 Si、sapphire），填字符串
filters.soft_text.power_source: 若提到电源类型（如 DC、RF、HiPIMS），填字符串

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
    parts = []
    if stats.get("avg_temp") is not None:
        parts.append(f"平均温度约 {stats['avg_temp']:.1f} ℃")
    if stats.get("avg_power") is not None:
        parts.append(f"平均功率约 {stats['avg_power']:.1f} W")
    if stats.get("avg_thickness_nm") is not None:
        parts.append(f"平均膜厚约 {stats['avg_thickness_nm']:.1f} nm")
    if stats.get("power_source_freq"):
        freq_str = ", ".join(
            f"{k}: {v}次" for k, v in stats["power_source_freq"].items()
        )
        parts.append(f"电源分布: {freq_str}")
    return "；".join(parts) if parts else "暂无统计信息"


def build_reasoning_prompt(
    user_query: str,
    intent: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    stats: Dict[str, Any],
) -> str:
    evidence_lines = []
    for idx, item in enumerate(evidence, 1):
        evidence_lines.append(
            f"[{idx}] ID:{item.get('id')} | 原始膜厚: {item.get('原始膜厚')} "
            f"| 原始时间: {item.get('原始时间')} | 原始电源: {item.get('原始电源')} "
            f"| 目的: {item.get('目的')}"
        ) #NOTE: evidence做好适配

    return f"""
你是材料工艺参数推荐专家，必须遵循“原始数据优先，数值仅做辅助”。

用户需求:
{user_query}

意图解析(JSON):
{json.dumps(intent, ensure_ascii=False, indent=2)}

统计参考(基于清洗后 meta 数据):
{_format_stats(stats)}

原始证据(请引用编号):
{chr(10).join(evidence_lines)}

任务:
1) 输出一段不少于120字的中文说明，必须引用 [编号] 解释推荐依据和溯源。
2) 说明中要强调原始字段的判断（如 “原始膜厚 1.95 um 来自 [1]”），数值字段仅作为辅助手段。
3) 说明后输出一段严格的 JSON（可被 json.loads 解析），字段包含：
   - "电源": 推荐电源类型字符串
   - "功率推荐W": [最小值, 最大值]
   - "温度推荐C": [最小值, 最大值]
   - "时间推荐s": 建议时间（秒）
   - "厚度目标nm": 目标膜厚（nm）
   - "trace": {{"evidence_ids": [编号...], "notes": "简要风险提示或理由"}}
4) 不要输出多余文本或 markdown 代码块。
""" #NOTE: 推荐的内容，要做修改


def recommend(user_query: str) -> Dict[str, Any]:
    logging.info("Phase 1: 解析用户意图")
    intent = parse_user_intent(user_query)
    filters = intent.get("filters", {})
    query_for_vec = filters.get("soft_vector") or user_query # 在这里生成用于检索的query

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
        "统计概要: avg_temp=%s, avg_power=%s, avg_thickness_nm=%s",
        stats.get("avg_temp"),
        stats.get("avg_power"),
        stats.get("avg_thickness_nm"),
    )

    reasoning_prompt = build_reasoning_prompt(user_query, intent, evidence, stats)
    logging.info("Phase 4: 调用推理 LLM 生成最终回复")
    llm_answer = get_chat_response(
        reasoning_prompt,
        system_prompt="你是一个严谨的科研参数推荐助手，输出溯源充分的答案。",
        temperature=0.3,
    )
    if not llm_answer or not str(llm_answer).strip():
        logging.error("LLM 回复为空，可能是模型或提示词问题")
        logging.info("调试信息: intent=%s", intent)
        logging.info("调试信息: stats=%s", stats)
        logging.info("调试信息: reasoning_prompt=\n%s", reasoning_prompt)

    return {
        "intent": intent,
        "stats": stats,
        "evidence": evidence, #NOTE: 给LLM读的evidence，整理成了条状表格形式
        #TODO: 这里把top_records丢了，溯源对人不友好，希望应该是能返回原始records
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
        if self.path.rstrip("/") not in {"/recommend", "/tuijian"}:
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


def serve(port: int = 8000) -> None:
    server = HTTPServer(("0.0.0.0", port), _RequestHandler)
    logging.info("tuijian_api server started on port %d", port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        logging.info("tuijian_api server stopped")


def main() -> None:
    parser = argparse.ArgumentParser(description="Traceable parameter recommendation API")
    parser.add_argument("--query", type=str, help="用户需求描述，直接返回推荐结果")
    parser.add_argument("--serve", action="store_true", help="启动HTTP服务，POST /recommend")
    parser.add_argument("--port", type=int, default=8000, help="HTTP服务端口，默认8000")
    args = parser.parse_args()

    if args.serve:
        serve(args.port)
        return

    if args.query:
        result = recommend(args.query)
        print("==== 溯源推荐结果 ====")
        print(result["model_answer"] or "(LLM 无输出)")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
