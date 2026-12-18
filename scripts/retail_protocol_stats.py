# Added for the Retail study; upstream Sierra code, tasks and scoring are unchanged.
"""Offline Retail text protocol metrics from one or more saved Results files.

Decision = assistant message with non-null usage/raw_data (excludes scripted greeting).
Violations: nonblank content+tools, >1 tool, or no content/tools. Union counts each
decision once. Tool-round union excludes empty rounds; its denominator is only
decisions with tools. Rates with zero denominators are null. Reward is read as-is.
Only recorded responses/usage are counted; unrecorded retries/probes are unknown.
Keep development and external validation inputs separate via --group/--output.
"""

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path


def native(path):
    """Use extended absolute Windows paths without changing process/global settings."""
    value = os.path.abspath(path)
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def read_json(path):
    """Read only an explicitly supplied results/simulation file, never dotenv."""
    return json.loads(native(path).read_text(encoding="utf-8-sig"))


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def flatten(messages):
    for index, message in enumerate(messages or []):
        for result in message.get("tool_messages", [message]):
            yield index, result


def row_for(sim, source, index):
    """Retain per-decision raw text and tool outcomes as auditable local evidence."""
    if sim.get("messages") is None and sim.get("ticks"):
        raise ValueError("Only saved text/half-duplex messages are supported")
    messages = list(flatten(sim.get("messages")))
    outputs = {m["id"]: m for _, m in messages if m.get("role") == "tool"}
    infra = sim.get("termination_reason") == "infrastructure_error"
    reward = (sim.get("reward_info") or {}).get("reward")
    row = dict(source=source, source_record=index, simulation_id=sim.get("id"),
               task_id=str(sim["task_id"]), trial=sim.get("trial"), reward=reward,
               success=None if infra or reward is None else abs(reward - 1) <= 1e-6,
               infrastructure_error=infra, termination_reason=sim.get("termination_reason"),
               duration_seconds=sim.get("duration"), assistant_decisions=0, tool_rounds=0,
               content_tools=0, multi_tool=0, empty=0, violation_union=0,
               tool_violation_union=0, tool_calls=0, tool_errors=0,
               assistant_without_llm_metadata=0)
    for role in ("assistant", "user"):
        for metric in ("recorded_llm_responses", "responses_with_usage", "prompt_tokens", "completion_tokens"):
            row[f"{role}_{metric}"] = 0
    decisions = []
    for msg_index, msg in messages:
        role, usage = msg.get("role"), msg.get("usage")
        if role in ("assistant", "user") and (usage is not None or msg.get("raw_data") is not None):
            row[f"{role}_recorded_llm_responses"] += 1
        if role in ("assistant", "user") and usage is not None:
            row[f"{role}_responses_with_usage"] += 1
            for metric in ("prompt_tokens", "completion_tokens"):
                row[f"{role}_{metric}"] += usage.get(metric, 0) or 0
        if role != "assistant":
            continue
        if usage is None and msg.get("raw_data") is None:
            row["assistant_without_llm_metadata"] += 1
            continue
        calls, text = msg.get("tool_calls") or [], msg.get("content") or ""
        flags = dict(content_tools=bool(text.strip() and calls),
                     multi_tool=len(calls) > 1, empty=not text.strip() and not calls)
        violated = any(flags.values())
        row["assistant_decisions"] += 1
        row["tool_rounds"] += bool(calls)
        row["tool_calls"] += len(calls)
        row["violation_union"] += violated
        row["tool_violation_union"] += violated and bool(calls)
        for name, value in flags.items():
            row[name] += value
        results = [{"call": call, "result": outputs.get(call.get("id"))} for call in calls]
        row["tool_errors"] += sum(bool((r["result"] or {}).get("error")) for r in results)
        decisions.append(dict(message_index=msg_index, turn_idx=msg.get("turn_idx"),
                              raw_content=msg.get("content"), tool_count=len(calls),
                              flags=flags, violation_union=violated, results=results))
    row["violation_rate_all_decisions"] = rate(row["violation_union"], row["assistant_decisions"])
    row["violation_rate_tool_rounds"] = rate(row["tool_violation_union"], row["tool_rounds"])
    row["content_tools_rate_tool_rounds"] = rate(row["content_tools"], row["tool_rounds"])
    row["multi_tool_rate_tool_rounds"] = rate(row["multi_tool"], row["tool_rounds"])
    row["empty_rate_all_decisions"] = rate(row["empty"], row["assistant_decisions"])
    row["decisions"] = decisions
    return row


def aggregate(rows):
    """Micro-average observed decisions; trials and repeated source rows stay distinct."""
    scored = [r for r in rows if r["success"] is not None]
    observed = [r for r in rows if r["assistant_decisions"]]
    totals = {key: sum(r[key] for r in rows) for key in (
        "assistant_decisions", "tool_rounds", "content_tools", "multi_tool", "empty",
        "violation_union", "tool_violation_union", "tool_calls", "tool_errors",
        "assistant_recorded_llm_responses", "user_recorded_llm_responses",
        "assistant_responses_with_usage", "user_responses_with_usage",
        "assistant_prompt_tokens", "assistant_completion_tokens",
        "user_prompt_tokens", "user_completion_tokens", "assistant_without_llm_metadata")}
    duplicates = Counter((r["task_id"], r["trial"]) for r in rows)
    return dict(records=len(rows), unique_task_ids=len({r["task_id"] for r in rows}),
                infrastructure_records=sum(r["infrastructure_error"] for r in rows),
                scored_records=len(scored), successful_records=sum(r["success"] for r in scored),
                success_rate_scored=rate(sum(r["success"] for r in scored), len(scored)),
                unscored_noninfra_records=sum(not r["infrastructure_error"] and r["success"] is None for r in rows),
                decision_bearing_records=len(observed),
                records_with_protocol_violation=sum(r["violation_union"] > 0 for r in observed),
                record_violation_rate=rate(sum(r["violation_union"] > 0 for r in observed), len(observed)),
                violation_rate_all_decisions=rate(totals["violation_union"], totals["assistant_decisions"]),
                violation_rate_tool_rounds=rate(totals["tool_violation_union"], totals["tool_rounds"]),
                content_tools_rate_tool_rounds=rate(totals["content_tools"], totals["tool_rounds"]),
                multi_tool_rate_tool_rounds=rate(totals["multi_tool"], totals["tool_rounds"]),
                empty_rate_all_decisions=rate(totals["empty"], totals["assistant_decisions"]),
                duration_seconds_sum=sum(r["duration_seconds"] or 0 for r in rows),
                duplicate_task_trial_groups=[dict(task_id=t, trial=k, records=n)
                                             for (t, k), n in duplicates.items() if n > 1], **totals)


def main():
    """Write <output>.json plus one CSV row per simulation, or JSON to stdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="Results JSON file(s), or run directory")
    parser.add_argument("--output", help="Output filename prefix; writes .json and .csv")
    parser.add_argument("--task-ids", nargs="+", help="Optional exact task IDs")
    parser.add_argument("--group", default="unspecified", help="E.g. development or external-validation")
    args = parser.parse_args()
    rows, sources = [], []
    for supplied in args.results:
        path = native(supplied)
        path = path / "results.json" if path.is_dir() else path
        data = read_json(path)
        source = os.path.abspath(supplied)
        sims = data.get("simulations") or []
        if data.get("format_version") is not None and not sims:
            sims = [read_json(p) for p in sorted((path.parent / "simulations").glob("*.json"))]
        planned = [str(t["id"]) for t in data.get("tasks", [])
                   if args.task_ids is None or str(t["id"]) in args.task_ids]
        sources.append(dict(source=source, planned_task_ids=planned,
                            num_trials=(data.get("info") or {}).get("num_trials")))
        rows.extend(row_for(s, source, i) for i, s in enumerate(sims)
                    if args.task_ids is None or str(s["task_id"]) in args.task_ids)
    report = dict(group=args.group, definitions=__doc__, sources=sources,
                  summary=aggregate(rows), simulations=rows)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if not args.output:
        print(serialized)
        return
    prefix = native(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(serialized, encoding="utf-8")
    csv_rows = [{**{k: v for k, v in row.items() if k != "decisions"},
                 "decision_evidence_json": json.dumps(row["decisions"], ensure_ascii=False)} for row in rows]
    with prefix.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]) if csv_rows else ["source", "task_id"])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(dict(group=args.group, output=args.output, summary=report["summary"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
