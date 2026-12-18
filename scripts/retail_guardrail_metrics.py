"""Offline E0/E1/E2 metrics; never load tau2, dotenv, or contact a model.

E2 initial = first response per audited decision; raw_all = every returned
attempt; final = accepted/executable outputs. Corrections that fail before a
response are requests but not returned attempts. Audit responses plus unmatched
LLM-debug responses form a lower-bound consumption ledger, without counting
accepted messages' cumulative retry usage twice. Fees remain unknown.
Main table permits one scored result per task; only infrastructure retries may
be recovered. Agent-error reward=0 stays in the denominator. All records and
partial consumption remain visible. Keep development and final inputs separate.
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from retail_protocol_stats import flatten, native, rate, read_json, row_for


def protocol(candidates):
    """Union counts a decision once even when mixed and multi both apply."""
    counts = dict(
        decisions=0,
        tool_rounds=0,
        mixed=0,
        multi=0,
        empty=0,
        violation_union=0,
        tool_violation_union=0,
    )
    for candidate in candidates:
        text, tools = (
            (candidate.get("content") or "").strip(),
            candidate.get("tool_calls") or [],
        )
        mixed, multi, empty = (
            bool(text and tools),
            len(tools) > 1,
            not text and not tools,
        )
        bad = bool(mixed or multi or empty)
        for key, value in dict(
            decisions=1,
            tool_rounds=bool(tools),
            mixed=mixed,
            multi=multi,
            empty=empty,
            violation_union=bad,
            tool_violation_union=bad and bool(tools),
        ).items():
            counts[key] += value
    counts["rate_all"] = rate(counts["violation_union"], counts["decisions"])
    counts["rate_tool_rounds"] = rate(
        counts["tool_violation_union"], counts["tool_rounds"]
    )
    return counts


def fingerprint(candidate):
    """Match returned debug responses to their recorded/audited counterpart."""
    return json.dumps(
        {key: candidate.get(key) for key in ("content", "tool_calls", "usage", "cost")},
        ensure_ascii=False,
        sort_keys=True,
    )


def meter(candidates):
    """Sum only observed numeric usage; expose missing metadata rather than assume zero."""
    usages = [
        c.get("usage") or (c.get("raw_data") or {}).get("usage") for c in candidates
    ]
    counts = dict(
        responses=len(candidates),
        responses_with_usage=sum(u is not None for u in usages),
        usage_complete=all(u is not None for u in usages) if usages else None,
        prompt_tokens_known_sum=sum(
            (u or {}).get("prompt_tokens", 0) or 0 for u in usages
        ),
        completion_tokens_known_sum=sum(
            (u or {}).get("completion_tokens", 0) or 0 for u in usages
        ),
    )
    for key in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
        values = [
            ((c.get("raw_data") or {}).get("usage") or c.get("usage") or {}).get(key)
            for c in candidates
        ]
        counts[key + "_known_sum"] = sum(
            v for v in values if isinstance(v, (int, float))
        )
        counts[key + "_reported_responses"] = sum(v is not None for v in values)
    times = [c.get("generation_time_seconds") for c in candidates]
    costs = [c.get("cost") for c in candidates]
    counts.update(
        generation_seconds_known_sum=sum(t for t in times if t is not None),
        generation_time_reported_responses=sum(t is not None for t in times),
        reported_cost_known_sum=sum(c for c in costs if c is not None),
        reported_cost_complete=all(c is not None for c in costs) if costs else None,
        estimated_fee_usd=None,
    )
    return counts


def unmatched_debug(directory, known, role):
    """Include partial responses omitted by Results, without adding matched copies."""
    remaining = Counter(fingerprint(c) for c in known)
    counterparts = defaultdict(list)
    for candidate in known:
        counterparts[fingerprint(candidate)].append(candidate)
    extra, refs = [], []
    for path in sorted(directory.glob("*.json")):
        log = read_json(path)
        name = log.get("call_name")
        wanted = (
            name == "user_simulator_response"
            if role == "user"
            else name in {"agent_response", "policy_guardrail_correction"}
        )
        if not wanted or not isinstance(log.get("response"), dict):
            continue
        response = log["response"]
        key = fingerprint(response)
        if remaining[key]:
            remaining[key] -= 1
            counterpart = counterparts[key].pop()
            if counterpart.get("generation_time_seconds") is None:
                counterpart["generation_time_seconds"] = response.get(
                    "generation_time_seconds"
                )
        else:
            extra.append(response)
            refs.append(str(path))
    return extra, refs


def resolve_artifact(sim, run, claims=None, reserved=None):
    """Resolve only an exact ID or one unambiguous infrastructure artifact."""
    task_dir = run / "artifacts" / f"task_{sim['task_id']}"
    requested = task_dir / f"sim_{sim['id']}" / "llm_debug"
    chosen = requested if requested.is_dir() else None
    status, alternatives = "exact" if chosen else "missing", []
    if chosen is None and sim.get("termination_reason") == "infrastructure_error":
        alternatives = sorted(p for p in task_dir.glob("sim_*/llm_debug") if p.is_dir())
        if len(alternatives) == 1:
            chosen, status = alternatives[0], "single_infrastructure_fallback"
            if os.path.normcase(str(native(chosen))) in (reserved or set()):
                chosen, status = None, "ambiguous_reserved_for_scored_record"
        elif alternatives:
            status = "ambiguous_multiple_artifacts"
    if chosen is not None and claims is not None:
        key = os.path.normcase(str(native(chosen)))
        if key in claims:
            chosen, status = None, "already_accounted_artifact"
        else:
            claims.add(key)
    return chosen or requested / "__unresolved_no_ledger__", dict(
        artifact_resolution=status,
        requested_artifact_source=str(requested),
        resolved_artifact_source=str(chosen) if chosen else None,
        artifact_id_mismatch=bool(chosen and chosen != requested),
        ambiguous_artifact_sources=[str(p) for p in alternatives]
        if chosen is None
        else [],
    )


def analyze(sim, source, index, run, arm, artifact_claims=None, reserved_paths=None):
    """Build one source-preserving result and its raw consumption inputs."""
    base = row_for(sim, source, index)
    messages = [m for _, m in flatten(sim.get("messages"))]
    model_messages = [
        m
        for m in messages
        if m.get("usage") is not None or m.get("raw_data") is not None
    ]
    agent = [m for m in model_messages if m.get("role") == "assistant"]
    user = [m for m in model_messages if m.get("role") == "user"]
    debug, artifact_info = resolve_artifact(sim, run, artifact_claims, reserved_paths)
    events = [
        (path, read_json(path))
        for path in sorted((debug / "policy_guardrail").glob("*.json"))
    ]
    event_refs = [
        dict(
            file=str(p),
            decision_id=e.get("decision_id"),
            status=e.get("status"),
            returned_attempts=len(e.get("attempts", [])),
            failed_phase=e.get("failed_phase"),
        )
        for p, e in events
    ]
    raw, initial, accepted = agent, agent, agent
    triggers = correction_requests = correction_responses = corrected = 0
    if arm == "E2":
        attempts = [e.get("attempts") or [] for _, e in events]
        raw = [a["candidate"] for items in attempts for a in items]
        initial = [items[0]["candidate"] for items in attempts if items]
        accepted = [e["accepted"] for _, e in events if e.get("accepted") is not None]
        triggers = sum(
            bool(items and protocol([items[0]["candidate"]])["violation_union"])
            for items in attempts
        )
        correction_responses = sum(len(items) > 1 for items in attempts)
        correction_requests = sum(
            len(e.get("attempts") or []) > 1 or e.get("failed_phase") == "correction"
            for _, e in events
        )
        corrected = sum(
            len(e.get("attempts") or []) > 1 and e.get("status") == "accepted"
            for _, e in events
        )
    extra_agent, agent_refs = unmatched_debug(debug, raw, "assistant")
    extra_user, user_refs = unmatched_debug(debug, user, "user")
    consumption_agent, consumption_user = raw + extra_agent, user + extra_user
    output = {
        key: value
        for key, value in base.items()
        if key != "decisions" and "tokens" not in key
    }
    output.update(
        arm=arm,
        initial=protocol(initial),
        raw_all=protocol(consumption_agent),
        final_executable=protocol(accepted),
        correction_triggers=triggers,
        correction_requests=correction_requests,
        extra_returned_model_calls=correction_responses,
        correction_accepted=corrected,
        correction_success_rate=rate(corrected, triggers),
        audits=event_refs,
        missing_audit=arm == "E2" and not events,
        protocol_retry_exhausted=bool(
            ((sim.get("info") or {}).get("policy_guardrail_failure") or {}).get(
                "reason"
            )
            == "protocol_retry_exhausted"
            or any(
                e.get("status") == "failed"
                and (
                    e.get("reason") == "protocol_retry_exhausted"
                    or sim.get("termination_reason") == "agent_error"
                )
                for _, e in events
            )
        ),
        accepted_audit_vs_trajectory_match=arm != "E2"
        or len(accepted) == base["assistant_decisions"],
        agent_consumption=meter(consumption_agent),
        user_consumption=meter(consumption_user),
        consumption_visibility="partial_for_infrastructure"
        if base["infrastructure_error"]
        else "recorded_returned_responses_only",
        unmatched_debug_responses=dict(agent=agent_refs, user=user_refs),
        final_message_evidence=base["decisions"],
        **artifact_info,
    )
    return output, consumption_agent, consumption_user


def summarize(records, agents, users):
    """Aggregate weighted decision counts; success denominator includes real agent errors."""
    scored = [r for r in records if r["success"] is not None]
    result = dict(
        records=len(records),
        task_ids=sorted({r["task_id"] for r in records}),
        infrastructure_records=sum(r["infrastructure_error"] for r in records),
        scored_records=len(scored),
        successful_records=sum(r["success"] for r in scored),
        success_rate=rate(sum(r["success"] for r in scored), len(scored)),
        unscored_noninfra_records=sum(
            not r["infrastructure_error"] and r["success"] is None for r in records
        ),
        duration_seconds_known_sum=sum(r["duration_seconds"] or 0 for r in records),
        missing_audit_records=sum(r["missing_audit"] for r in records),
        protocol_retry_exhausted_records=sum(
            r["protocol_retry_exhausted"] for r in records
        ),
        ambiguous_or_unresolved_artifact_records=sum(
            r["artifact_resolution"] not in {"exact", "single_infrastructure_fallback"}
            for r in records
        ),
        agent_consumption=meter(agents),
        user_consumption=meter(users),
    )
    for phase in ("initial", "raw_all", "final_executable"):
        counts = {
            key: sum(r[phase][key] for r in records)
            for key in (
                "decisions",
                "tool_rounds",
                "mixed",
                "multi",
                "empty",
                "violation_union",
                "tool_violation_union",
            )
        }
        counts["rate_all"] = rate(counts["violation_union"], counts["decisions"])
        counts["rate_tool_rounds"] = rate(
            counts["tool_violation_union"], counts["tool_rounds"]
        )
        counts["record_denominator"] = sum(r[phase]["decisions"] > 0 for r in records)
        counts["records_with_violation"] = sum(
            r[phase]["violation_union"] > 0 for r in records
        )
        counts["record_violation_rate"] = rate(
            counts["records_with_violation"], counts["record_denominator"]
        )
        result[phase] = counts
    for field in (
        "correction_triggers",
        "correction_requests",
        "extra_returned_model_calls",
        "correction_accepted",
    ):
        result[field] = sum(r[field] for r in records)
    result["correction_success_rate"] = rate(
        result["correction_accepted"], result["correction_triggers"]
    )
    return result


def main():
    """Read snapshots only; duplicate scored tasks are errors, never best-of selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run directories or results.json paths")
    parser.add_argument("--arm", required=True, choices=["E0", "E1", "E2"])
    parser.add_argument("--group", required=True, choices=["development", "final"])
    parser.add_argument(
        "--output", required=True, help="Prefix for .json and .csv outputs"
    )
    parser.add_argument("--task-ids", nargs="+")
    args = parser.parse_args()
    records, ledger, sources, artifact_claims = [], [], [], set()
    for supplied in args.runs:
        path = native(supplied)
        path = path / "results.json" if path.is_dir() else path
        data = read_json(path)
        implementation = ((data.get("info") or {}).get("agent_info") or {}).get(
            "implementation"
        )
        expected = {
            "E0": "llm_agent",
            "E1": "retail_policy_prompt",
            "E2": "retail_policy_guardrail",
        }[args.arm]
        if implementation is not None and implementation != expected:
            parser.error(
                f"{supplied}: implementation {implementation!r} does not match arm {args.arm} ({expected!r})"
            )
        sims = data.get("simulations") or []
        if data.get("format_version") is not None and not sims:
            sims = [
                read_json(p)
                for p in sorted((path.parent / "simulations").glob("*.json"))
            ]
        sources.append(
            dict(
                path=os.path.abspath(supplied),
                planned_task_ids=[str(t["id"]) for t in data.get("tasks", [])],
            )
        )
        reserved_paths = {
            os.path.normcase(
                str(
                    native(
                        path.parent
                        / "artifacts"
                        / f"task_{s['task_id']}"
                        / f"sim_{s['id']}"
                        / "llm_debug"
                    )
                )
            )
            for s in sims
            if s.get("termination_reason") != "infrastructure_error"
        }
        for index, sim in enumerate(sims):
            if args.task_ids is not None and str(sim["task_id"]) not in args.task_ids:
                continue
            row, agent, user = analyze(
                sim,
                os.path.abspath(supplied),
                index,
                path.parent,
                args.arm,
                artifact_claims,
                reserved_paths,
            )
            records.append(row)
            ledger.append((agent, user))
    by_task = defaultdict(list)
    for index, row in enumerate(records):
        if row["success"] is not None:
            by_task[row["task_id"]].append(index)
    repeated = {task: indexes for task, indexes in by_task.items() if len(indexes) > 1}
    if repeated:
        parser.error(
            f"Multiple scored records for task(s) {repeated}; only infrastructure retries may be recovered"
        )
    blocked = [
        r["task_id"]
        for r in records
        if r["success"] is None
        and not r["infrastructure_error"]
        and r["task_id"] in by_task
    ]
    if blocked:
        parser.error(
            f"Cannot replace unscored non-infrastructure records for task(s) {blocked}"
        )
    selected = {i for indexes in by_task.values() for i in indexes}
    main_rows = []
    for index, row in enumerate(records):
        row["selected_main"] = index in selected
        if index in selected:
            main_rows.append(row)

    def consumption(indices, side):
        return [c for i in indices for c in ledger[i][side]]

    report = dict(
        arm=args.arm,
        group=args.group,
        definitions=__doc__,
        sources=sources,
        unresolved_task_ids=sorted(
            {
                task
                for source in sources
                for task in source["planned_task_ids"]
                if (args.task_ids is None or task in args.task_ids)
                and task not in by_task
            }
        ),
        main_summary=summarize(
            main_rows, consumption(selected, 0), consumption(selected, 1)
        ),
        all_attempts_summary=summarize(
            records,
            consumption(range(len(records)), 0),
            consumption(range(len(records)), 1),
        ),
        all_records=records,
        estimated_fee_usd=None,
        fee_note="Usage is a recorded lower bound; failed requests/probes may be absent. Reported zero is not proof of free service. Reconcile with provider HTTP/billing ledger separately.",
    )
    prefix = native(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_rows = [
        {
            key: json.dumps(value, ensure_ascii=False)
            if isinstance(value, (dict, list))
            else value
            for key, value in row.items()
        }
        for row in records
    ]
    with prefix.with_suffix(".csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(csv_rows[0]) if csv_rows else ["task_id"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    print(
        json.dumps(
            dict(arm=args.arm, group=args.group, main_summary=report["main_summary"]),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
