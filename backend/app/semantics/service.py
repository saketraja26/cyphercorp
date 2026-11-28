import os
from typing import Any, Dict, List, Optional



STATIC_METRICS_GLOSSARY: Dict[str, Dict[str, str]] = {
    "revenue": {
        "expression": "SUM(order_total)",
        "synonyms": ["revenue", "sales", "gross revenue", "turnover"],
    },
    "churn": {
        "expression": "COUNT(CASE WHEN status = 'churned' THEN 1 END)",
        "synonyms": ["churn", "churned users", "cancellations"],
    },
    "mrr": {
        "expression": "SUM(monthly_price)",
        "synonyms": ["mrr", "monthly recurring revenue"],
    },
}


def resolve_metrics_for_query(query: str, db_metrics: Optional[List[Any]] = None) -> str:
    """
    Scan natural language query against metric glossary definitions.
    Returns structured context string to inject into LLM prompt.
    """
    matched_instructions = []
    lower_query = query.lower()

    # 1. Check static glossary
    for m_name, meta in STATIC_METRICS_GLOSSARY.items():
        syns = meta["synonyms"]
        if any(s in lower_query for s in syns):
            matched_instructions.append(f"Metric '{m_name}' MUST be calculated using exact expression: {meta['expression']}")

    # 2. Check DB metrics if provided
    if db_metrics:
        for m in db_metrics:
            m_name = getattr(m, "name", "").lower()
            syn_list = [s.strip() for s in getattr(m, "synonyms", "").split(",") if s.strip()] if getattr(m, "synonyms", None) else [m_name]
            syn_list.append(m_name)
            if any(s in lower_query for s in syn_list if s):
                matched_instructions.append(f"Metric '{m.name}' MUST be calculated using exact expression: {m.expression}")

    if not matched_instructions:
        return ""

    return "\nSEMANTIC METRICS GLOSSARY (MANDATORY INSTRUCTIONS):\n" + "\n".join(matched_instructions) + "\n"
