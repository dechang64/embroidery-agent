#!/usr/bin/env python3
"""Self-contained release verifier. Copied into each repository as release_check.py.

It has no imports outside the standard library and no dependency on the
mcp-eval-platform package, so every repository can recompute its own check.

Usage:  python release_check.py --verify
        python release_check.py --json

Law:    TestSet_i = f(Goal_i, DeclaredContract_i, Version_i)
Global: the principles hash below (and only that) is shared across projects.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sys

RUNNER_VERSION = "repo-release-1.0.0"
PRINCIPLES_SHA256 = "c8ee0966213c14f77108edd0d9af781268477bfc296c910701666c02cbb22edb"
SEED = 20261201
HEX64 = re.compile(r"^[0-9a-f]{64}$")
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
WORD = re.compile(r"[a-z]{4,}")


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def load(path):
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def check_manifest(m: dict, actual_hash: str, principles: dict | None = None):
    """Thirteen meta-gate checks. 4 vetoes, 9 principle checks."""
    p = principles or {"no_grade": True, "no_rank": True,
                       "noise_band_pct": 2.0, "min_judgeable_rate": 0.9,
                       "min_repeats": 3,
                       "meta_gate_checks": {}}
    ga = m.get("goal_anchor") or {}
    ts = m.get("testset") or {}
    layers = m.get("layers") or {}
    ver = m.get("verification") or {}
    hold = ts.get("holdout") or {}
    cb = ts.get("common_baseline") or {}
    comp = m.get("comparability")
    eff = m.get("effort")
    rev = m.get("human_review")
    disc = m.get("disclosures") or []
    nc = ver.get("negative_control") or {}
    names = {str((d or {}).get("name", "")).lower() for d in disc
             if isinstance(d, dict)}

    goal_words = set(WORD.findall(str(ga.get("goal_statement") or "").lower()))
    trace = [str(t) for t in (ts.get("derivation_trace") or [])]
    linked = [t for t in trace if "goal_anchor" in t
              and any(w in t.lower() for w in goal_words)]
    tsh, rh = str(ts.get("sha256") or ""), str(ver.get("recompute_hash") or "")

    checks = [
        ("G01", len(str(ga.get("goal_statement") or "")) >= 8
         and bool(ga.get("source")) and bool(HEX64.match(str(ga.get("source_sha256") or "")))
         and bool(ISO_DATE.match(str(ga.get("frozen_on") or ""))), "VETOED",
         "goal anchor: statement / source / sha256 / frozen date"),
        ("G02", ts.get("generated_from_goal") is True and len(linked) >= 1
         and ts.get("coverage_source") == "goal_anchor", "VETOED",
         "goal-derived: %d trace lines cite goal text" % len(linked)),
        ("G03", ts.get("cross_project_shared") is False
         and ts.get("coverage_source") != "common_baseline"
         and not (cb.get("used") is True and not cb.get("same_goal_family")), "VETOED",
         "no shared question bank"),
        ("G04", bool(HEX64.match(tsh)) and bool(HEX64.match(rh))
         and tsh == rh == actual_hash
         and tsh != str(ga.get("source_sha256") or ""), "VETOED",
         "hash == recompute == file hash, distinct from goal hash"),
        ("M01", layers.get("reported_separately") is True
         and layers.get("combined_score") is None
         and len(layers.get("names") or []) > 0, "UNKNOWN",
         "layers reported separately, no combined score"),
        ("M02", comp is None or comp == {}
         or (comp or {}).get("scope") in ("NOT_APPLICABLE", "same_goal_family_batch"),
         "UNKNOWN", "comparability NOT_APPLICABLE across projects"),
        ("M03", bool(ver.get("command")) and bool(ver.get("runner_version"))
         and ver.get("injects_wall_clock") is False, "UNKNOWN",
         "protocol: command / version / no injected clock"),
        ("M04", isinstance(ts.get("judgeable_rate"), (int, float))
         and ts["judgeable_rate"] >= p["min_judgeable_rate"]
         and ts.get("reference_outputs") in ("STRICT", "PARTIAL")
         and isinstance(ver.get("repeats"), int) and ver["repeats"] >= p["min_repeats"]
         and hold.get("count", 0) >= 1 and hold.get("excluded_from_scoring") is True
         and (ts.get("n_items") or 0) >= 1
         and len(ts.get("item_classes") or []) > 0
         and len(ts.get("risks") or []) > 0, "UNKNOWN",
         "strict verifier, repeats, holdout, coverage"),
        ("M05", ts.get("self_declared_only") is False
         and ts.get("author_independent_probe") is True, "VETOED",
         "not author-self-declared only"),
        ("M06", (all(eff.get(k) is not None for k in ("p95_ms", "tool_calls", "tokens"))
                 if eff and eff.get("measured") is True
                 else any("effort" in n for n in names)), "UNKNOWN",
         "effort measured or disclosed blank, never imputed"),
        ("M07", ((rev.get("losses", 0) == 0 or len(rev.get("loss_notes") or []) > 0)
                 if rev and rev.get("conducted") is True
                 else any("review" in n for n in names)), "UNKNOWN",
         "human-review losses listed or blank disclosed"),
        ("M08", all(isinstance(d, dict) and d.get("name") and d.get("reason")
                    for d in disc) and nc.get("present") is True
         and nc.get("rejected_by_gate") is True, "UNKNOWN",
         "well-formed disclosures; negative control rejected"),
        ("M09", m.get("grade") is None and m.get("rank") is None
         and p.get("no_grade") is True and p.get("no_rank") is True
         and p.get("noise_band_pct") is not None
         and layers.get("combined_score") is None, "VETOED",
         "no grade / no rank / noise band declared"),
    ]
    rows = [{"id": c, "ok": bool(ok), "status": "PASS" if ok else on_fail,
             "detail": d} for c, ok, on_fail, d in checks]
    vetoes = [r["id"] for r in rows if not r["ok"] and r["status"] == "VETOED"]
    unknowns = [r["id"] for r in rows if not r["ok"] and r["status"] == "UNKNOWN"]
    if m.get("project_type") == "snapshot" and m.get("measurement_declared_blank") is True:
        decision = "NOT_EVALUATED"
    elif comp is not None and (comp or {}).get("scope") not in (
            None, "NOT_APPLICABLE", "same_goal_family_batch"):
        decision = "NOT_COMPARABLE"
    elif vetoes:
        decision = "VETOED"
    elif unknowns:
        decision = "UNKNOWN"
    elif disc:
        decision = "NO_VETO_FOUND_PROVISIONAL"
    else:
        decision = "NO_VETO_FOUND"
    return {"decision": decision, "checks": rows, "vetoes": vetoes,
            "unknowns": unknowns}


def negative_controls(m: dict, actual_hash: str) -> list[dict]:
    """Each probe breaks exactly one invariant; the gate must reject it."""
    probes = []
    variants = []
    a = json.loads(json.dumps(m))
    a["testset"]["cross_project_shared"] = True
    variants.append(("shared_question_bank", a, "G03"))
    b = json.loads(json.dumps(m))
    b["testset"]["sha256"] = "0" * 64
    variants.append(("tampered_testset_hash", b, "G04"))
    c = json.loads(json.dumps(m))
    c["grade"] = 88
    variants.append(("injected_grade", c, "M09"))
    for name, variant, expected in variants:
        r = check_manifest(variant, actual_hash)
        probes.append({"probe": name, "expected_veto": expected,
                       "decision": r["decision"],
                       "rejected": r["decision"] == "VETOED"
                       and expected in r["vetoes"]})
    return probes


def verify(root: str) -> dict:
    mp = os.path.join(root, "RELEASE_CHECK.json")
    m = load(mp)
    tp = os.path.join(root, m["testset"]["path"])
    t = load(tp)
    actual = sha256_obj(t)

    # The test set must really describe this repository, not a shared bank.
    item_ok = (t.get("project_id") == m.get("project_id")
               and t.get("principles_sha256") == PRINCIPLES_SHA256
               and t.get("cross_project_shared") is False
               and t.get("seed") == SEED
               and len(t.get("items") or []) == m["testset"]["n_items"]
               and all(i.get("reference_output") for i in t["items"])
               and all(g.get("ok") is True for g in t.get("gates") or []))
    principles_ok = m.get("principles_sha256") == PRINCIPLES_SHA256

    # Three replays must be byte-identical (no wall clock, no OS randomness).
    replays = [sha256_obj(load(tp)) for _ in range(3)]
    idempotent = len(set(replays)) == 1 and replays[0] == actual

    result = check_manifest(m, actual)
    probes = negative_controls(m, actual)
    all_ok = (result["decision"] == "NO_VETO_FOUND_PROVISIONAL"
              and item_ok and principles_ok and idempotent
              and all(p["rejected"] for p in probes))
    return {
        "project_id": m.get("project_id"),
        "runner_version": RUNNER_VERSION,
        "principles_sha256": PRINCIPLES_SHA256,
        "testset_sha256": actual,
        "n_items": m["testset"]["n_items"],
        "item_classes": m["testset"]["item_classes"],
        "gate_decision": result["decision"],
        "gate_checks": result["checks"],
        "testset_binding_ok": item_ok,
        "principles_binding_ok": principles_ok,
        "replays": replays,
        "idempotent": idempotent,
        "negative_controls": probes,
        "disclosed_blanks": [d["name"] for d in m.get("disclosures", [])],
        "verdict": "PASS" if all_ok else "FAIL",
        "model_calls": 0, "network_requests": 0, "database_writes": 0,
        "for_real_release_decision": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    r = verify(a.root)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print("Release check: %s  ->  %s" % (r["project_id"], r["verdict"]))
        print("  gate decision      : %s" % r["gate_decision"])
        print("  test-set sha256    : %s" % r["testset_sha256"])
        print("  principles binding : %s" % r["principles_binding_ok"])
        print("  testset binding    : %s" % r["testset_binding_ok"])
        print("  idempotent (3x)    : %s" % r["idempotent"])
        print("  negative controls  : %s" %
              ", ".join("%s=%s" % (p["probe"], "REJECTED" if p["rejected"] else "MISSED")
                        for p in r["negative_controls"]))
        print("  disclosed blanks   : %d" % len(r["disclosed_blanks"]))
        print("  0 model calls / 0 network requests / 0 database writes")
        print("  This audits the test set, not the product. It is not a certification.")
    return 0 if r["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
