"""Handoff criterion for 字幕质检字段预算."""


RULE = {"metric": 'top_information', "operator": '>=', "threshold": 0.03,
        "success_action": 'activate_caption_fields', "fallback_action": 'collect_more_audit_labels'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
