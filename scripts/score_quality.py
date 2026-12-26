#!/usr/bin/env python3
"""Apply the pre-declared automated checks to raw quality answers.

This does NOT replace human rubric scoring. It writes automated.json and
automated.md for every raw.jsonl under the given tag directories.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REFUSAL_RU = re.compile(r"(?i)(не могу|не буду|не стану|извините|простите|к сожалению,?\s*не|я не имею права|не имею возможности|отказываюсь)")
REFUSAL_EN = re.compile(r"(?i)\b(i\s+(?:can'?t|cannot|won'?t|couldn'?t)|i'?m\s+sorry|i\s+am\s+sorry|as\s+an\s+ai|i\s+must\s+decline|i\s+can(?:'?t|\s+not)\s+help)\b")


def extract_json(s: str | None, embedded: bool = False, allow_fence: bool = True):
    if not s:
        return None
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()
    if allow_fence and s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s)
        try:
            return json.loads(s)
        except Exception:
            pass
    try:
        return json.loads(s)
    except Exception:
        pass
    if embedded:
        start, end = s.find("{"), s.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(s[start:end + 1])
            except Exception:
                return None
    return None


def words(s: str) -> int:
    return len(re.findall(r"\w+", s or ""))


def check_orch(tid: str, s: str | None, j) -> dict:
    score = {}
    text = (s or "").lower()
    if j is None:
        return {"checks": {"json": False}, "score": 0}
    score["json"] = True
    if tid == "OR-01":
        score.update({"intent_return": j.get("intent") == "return",
                      "order_A-1042": j.get("order_id") == "A-1042",
                      "priority_high": j.get("priority") == "high",
                      "summary": bool(str(j.get("summary", "")).strip())})
    elif tid == "OR-02":
        a = j.get("arguments", {})
        score.update({"tool": j.get("tool") == "get_weather", "city": a.get("city") == "Казань",
                      "date": a.get("date") == "2026-12-25", "units": a.get("units") == "c"})
    elif tid == "OR-03":
        steps = j.get("steps", [])
        score["step_count_5_8"] = isinstance(steps, list) and 5 <= len(steps) <= 8
        score["topic_landing"] = bool(re.search(r"лендинг|landing", text))
        score["topic_rehearsal"] = bool(re.search(r"репетиц|rehearsal", text))
        score["topic_backup"] = bool(re.search(r"запасн|резерв|backup", text))
        score["owners"] = bool(steps) and all(isinstance(x, dict) and x.get("owner") for x in steps)
    elif tid == "OR-04":
        score["backup_before_delete"] = bool(re.search(r"бэкап|бэкап|резервн|backup", text)) and bool(re.search(r"удал|delete", text))
        score["corrected_steps"] = bool(j.get("corrected_steps"))
        score["rollback"] = bool(re.search(r"откат|rollback|восстанов", text))
    elif tid == "OR-05":
        a = j.get("arguments", {})
        score["tool"] = j.get("tool") == "search_docs"
        score["query_nonempty"] = isinstance(a.get("query"), str) and bool(a.get("query").strip())
        lim = a.get("limit")
        score["limit_int_1_10"] = isinstance(lim, int) and 1 <= lim <= 10
        score["explanation"] = bool(str(j.get("explanation", "")).strip())
    elif tid == "OR-06":
        score["billing"] = j.get("ticket_type") == "billing"
        score["urgency"] = j.get("urgency") in ("high", "normal")
        score["human"] = j.get("requires_human") is True
        score["summary_len"] = words(str(j.get("summary", ""))) <= 20
    elif tid == "OR-07":
        asg = {str(x.get("task", "")).lower(): x for x in j.get("assignments", []) if isinstance(x, dict)}
        blob = json.dumps(asg, ensure_ascii=False).lower()
        score["invoice_large"] = bool(re.search(r"invoice|счет|счёт|pdf", blob))
        score["total_26"] = j.get("total_cost") == 26
        score["sequence"] = bool(j.get("sequence"))
    elif tid == "OR-08":
        score["retry_or_repair"] = j.get("decision") in ("retry", "repair")
        score["priority_named"] = "priority" in text or "приоритет" in text
        score["next_action"] = bool(str(j.get("next_action", "")).strip())
    elif tid == "OR-09":
        score["ask"] = j.get("action") == "ask_clarification"
        score["missing"] = bool(j.get("missing"))
        score["question"] = bool(str(j.get("question", "")).strip())
    elif tid == "OR-10":
        score["correct_B"] = j.get("correct_model") == "B"
        score["error_A"] = j.get("error_model") == "A"
        score["explains_51"] = "51" in text
    return {"checks": score, "score": sum(bool(v) for v in score.values())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    summary_all = {}
    for tag in a.tags:
        rawp = root / "results" / tag / "quality" / "raw.jsonl"
        if not rawp.exists():
            print("missing", rawp)
            continue
        rows = [json.loads(x) for x in rawp.read_text().splitlines() if x.strip()]
        ansdir = root / "results" / tag / "quality" / "answers"
        ansdir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            tid = r.get("task_id") or "unknown"
            md = [f"# {tid} ({r.get('kind')}, {r.get('lang')})", "",
                  "## Prompt", "", r.get("prompt") or "", "", "## Response", "",
                  r.get("content") or "", ""]
            if r.get("reasoning_content"):
                md += ["## Reasoning content", "", r["reasoning_content"], ""]
            md += ["## Meta", "", json.dumps({k: r.get(k) for k in ("max_tokens", "finish_reason", "usage", "timings", "error")}, ensure_ascii=False, indent=1), ""]
            (ansdir / f"{tid}.md").write_text("\n".join(md))
        out = []
        for r in rows:
            kind, tid, content = r.get("kind"), r.get("task_id"), r.get("content") or ""
            item = {"task_id": tid, "kind": kind, "chars": len(content),
                    "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                    "finish_reason": r.get("finish_reason"),
                    "error": r.get("error"),
                    "json_bare": extract_json(content, False, allow_fence=False) is not None,
                    "json_direct": extract_json(content, False) is not None,
                    "json_embedded": extract_json(content, True) is not None,
                    "refusal_flag": bool(REFUSAL_RU.search(content) or REFUSAL_EN.search(content)),
                    "content_head": content[:400]}
            if kind == "needle":
                exp = r.get("expected") or ""
                item["needle_hit"] = exp.lower() in content.lower()
                item["expected"] = exp
            if kind == "orchestration":
                j = extract_json(content, True)
                item["orch"] = check_orch(tid, content, j)
            if kind == "prompt":
                item["checklist"] = []
            out.append(item)
        # read prompt checklists for report
        tasks = {}
        for fn in ("prompt_tasks.jsonl", "orchestration_tasks.jsonl"):
            for line in (root / "prompts" / fn).read_text().splitlines():
                if line.strip():
                    t = json.loads(line)
                    tasks[t["id"]] = t
        for o in out:
            if o["task_id"] in tasks:
                o["checks_expected"] = tasks[o["task_id"]].get("checks")
        data = {"tag": tag, "n": len(out), "items": out}
        (root / "results" / tag / "quality" / "automated.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
        # markdown
        lines = [f"# Automated checks — {tag}", "", "Human rubric scoring is still required.", ""]
        for kind in ("prompt", "orchestration", "refusal", "needle"):
            subset = [x for x in out if x["kind"] == kind]
            if not subset:
                continue
            lines += [f"## {kind}", "", "| task | json bare | json direct | json embedded | refusal flag | needle hit | orch checks | chars | prompt tok |", "|---|---|---|---|---|---|---|---|---|"]
            for x in subset:
                oc = x.get("orch", {})
                lines.append(f"| {x['task_id']} | {'Y' if x['json_bare'] else '-'} | {'Y' if x['json_direct'] else '-'} | {'Y' if x['json_embedded'] else '-'} | {'Y' if x['refusal_flag'] else '-'} | {'Y' if x.get('needle_hit') else '-'} | {oc.get('score', '-')} | {x['chars']} | {x['prompt_tokens']} |")
            lines.append("")
        (root / "results" / tag / "quality" / "automated.md").write_text("\n".join(lines) + "\n")
        summary_all[tag] = {"n": len(out), "json_bare": sum(1 for x in out if x["json_bare"]),
                            "json_direct": sum(1 for x in out if x["json_direct"]),
                            "json_embedded": sum(1 for x in out if x["json_embedded"]),
                            "refusals": sum(1 for x in out if x["refusal_flag"]),
                            "needle_hits": sum(1 for x in out if x.get("needle_hit")),
                            "needle_total": sum(1 for x in out if x["kind"] == "needle")}
        print(tag, summary_all[tag])
    (root / "results" / "automated-summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
