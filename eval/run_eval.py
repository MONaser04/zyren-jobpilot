"""Phase 6 calibration & exclusion evaluation runner against eval/jobs_20.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Final

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

from scripts.common.filters import evaluate_hard_filters
from scripts.common.textnorm import normalize_text
from scripts.score_jobs import (
    DEFAULT_FACTS_PATH,
    DEFAULT_SETTINGS_PATH,
    apply_stage4_tiering,
    build_profile_query,
    compute_bm25_scores,
    load_confirmed_facts,
    load_settings,
    rrf_fuse_jobs,
)

DEFAULT_EVAL_PATH: Final[Path] = _ROOT_DIR / "eval" / "jobs_20.json"
DEFAULT_EXAMPLE_FACTS_PATH: Final[Path] = _ROOT_DIR / "data" / "facts.example.json"


def _deterministic_domain_cosine_proxy(
    query_text: str, jobs: list[dict[str, Any]]
) -> dict[int, float]:
    """Offline lexical-set overlap proxy used solely inside synthetic eval calibration."""
    q_terms = {t for t in normalize_text(query_text).lower().split() if len(t) >= 3}
    out: dict[int, float] = {}
    for idx, job in enumerate(jobs):
        doc = normalize_text(
            f"{job.get('title', '')} {job.get('skills', '')} {job.get('description', '')}"
        ).lower()
        d_terms = {t.strip(".,;:!?()[]/") for t in doc.split() if len(t) >= 3}
        inter = len(q_terms & d_terms)
        out[idx] = inter / max(1.0, (len(d_terms) ** 0.5))
    return out


def evaluate_dataset(
    eval_path: Path = DEFAULT_EVAL_PATH,
    settings_path: Path | None = None,
    facts_path: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic Stage 0 filters + hybrid scoring & Stage 4 tiering across eval/jobs_20.json."""
    eval_payload = json.loads(eval_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = list(eval_payload.get("jobs", []))

    if settings_path is not None and settings_path.exists():
        settings = load_settings(settings_path)
    elif eval_payload.get("eval_settings"):
        settings = dict(eval_payload["eval_settings"])
    else:
        settings = load_settings(DEFAULT_SETTINGS_PATH)

    eff_facts_path = facts_path
    if eff_facts_path is None:
        eff_facts_path = DEFAULT_FACTS_PATH if DEFAULT_FACTS_PATH.exists() else DEFAULT_EXAMPLE_FACTS_PATH
    facts_version, facts = load_confirmed_facts(None, facts_path=eff_facts_path)
    query_text, rank_fingerprint = build_profile_query(
        facts, settings, facts_version=facts_version
    )

    errors: list[dict[str, Any]] = []
    false_positives = 0
    missed_exclusions = 0
    reason_mismatches = 0
    priority_mismatches = 0
    location_mismatches = 0

    eligible_rows: list[dict[str, Any]] = []
    per_job_results: list[dict[str, Any]] = []

    for idx, job in enumerate(jobs):
        res = evaluate_hard_filters(job, settings=settings)
        exp_elig = bool(job["expected_eligible"])
        exp_reasons = list(job.get("expected_exclusion_reasons", []))
        exp_prio = int(job.get("expected_priority_tier", 0))
        exp_loc = str(job.get("expected_location_mode", ""))

        job_errors: list[str] = []
        if res.passed != exp_elig:
            if res.passed and not exp_elig:
                missed_exclusions += 1
                job_errors.append(
                    f"missed_exclusion: expected INELIGIBLE ({exp_reasons}), got ELIGIBLE"
                )
            else:
                false_positives += 1
                job_errors.append(
                    f"false_negative_exclusion: expected ELIGIBLE, got INELIGIBLE ({list(res.exclusion_reasons)})"
                )

        if exp_loc and res.location_mode != exp_loc:
            location_mismatches += 1
            job_errors.append(
                f"location_mismatch: expected {exp_loc!r}, got {res.location_mode!r}"
            )

        if not exp_elig:
            if set(res.exclusion_reasons) != set(exp_reasons):
                reason_mismatches += 1
                job_errors.append(
                    f"reason_mismatch: expected {exp_reasons}, got {list(res.exclusion_reasons)}"
                )
        else:
            if res.priority_tier != exp_prio:
                priority_mismatches += 1
                job_errors.append(
                    f"priority_mismatch: expected P{exp_prio}, got P{res.priority_tier}"
                )

        if res.passed:
            eligible_rows.append(
                {
                    "eval_idx": idx,
                    "job_id": idx,
                    "id": job["id"],
                    "domain": job.get("domain", ""),
                    "company": job["company"],
                    "title": job["title"],
                    "priority_tier": res.priority_tier,
                    "location_mode": res.location_mode,
                    "employment_kind": res.employment_kind,
                    "first_seen_at": f"2026-11-13T10:{idx:02d}:00+00:00",
                    "text": normalize_text(
                        f"{job['title']} {job['company']} {job.get('skills', '')} {job['description']}"
                    ),
                }
            )

        row_summary = {
            "id": job["id"],
            "domain": job.get("domain", ""),
            "expected_eligible": exp_elig,
            "actual_eligible": res.passed,
            "priority_tier": res.priority_tier,
            "location_mode": res.location_mode,
            "exclusion_reasons": list(res.exclusion_reasons),
            "disqualifier_quote": res.disqualifier_quote,
            "errors": job_errors,
        }
        per_job_results.append(row_summary)
        if job_errors:
            errors.append({"id": job["id"], "errors": job_errors})

    tiered_summary: list[dict[str, Any]] = []
    if eligible_rows:
        el_ids = [r["job_id"] for r in eligible_rows]
        bm25_list = compute_bm25_scores(query_text, [r["text"] for r in eligible_rows])
        bm25_map = {r["job_id"]: s for r, s in zip(eligible_rows, bm25_list)}
        cos_raw = _deterministic_domain_cosine_proxy(query_text, jobs)
        cos_map = {r["job_id"]: cos_raw[r["eval_idx"]] for r in eligible_rows}
        first_seen_map = {r["job_id"]: r["first_seen_at"] for r in eligible_rows}

        fused = rrf_fuse_jobs(el_ids, cos_map, bm25_map, first_seen_map, rrf_k=60, rank_window_size=200)
        scoring_cfg = settings.get("scoring", {})
        stage4_in = [
            {
                "job_id": r["job_id"],
                "id": r["id"],
                "domain": r["domain"],
                "title": r["title"],
                "priority_tier": r["priority_tier"],
                "raw_score": fused[r["job_id"]]["rrf_score"],
                "bm25_score": round(bm25_map[r["job_id"]], 4),
                "rrf_score": round(fused[r["job_id"]]["rrf_score"], 6),
                "first_seen_at": r["first_seen_at"],
            }
            for r in eligible_rows
        ]
        tiered = apply_stage4_tiering(
            stage4_in,
            priority_1_boost=float(scoring_cfg.get("priority1Boost", 0.25)),
            tier_a_delta=float(scoring_cfg.get("tierADeltaFromTop", 0.25)),
            tier_b_delta=float(scoring_cfg.get("tierBDeltaFromTop", 0.60)),
        )
        tiered_summary = tiered

        p1_scores = [t["composite_score"] for t in tiered if t["priority_tier"] == 1]
        p2_scores = [t["composite_score"] for t in tiered if t["priority_tier"] == 2]
        if p1_scores and p2_scores:
            if (sum(p1_scores) / len(p1_scores)) <= (sum(p2_scores) / len(p2_scores)):
                errors.append(
                    {
                        "id": "GLOBAL_PRIORITY_CALIBRATION",
                        "errors": [
                            f"Priority 1 mean composite ({sum(p1_scores)/len(p1_scores):.4f}) "
                            f"did not exceed Priority 2 ({sum(p2_scores)/len(p2_scores):.4f})"
                        ],
                    }
                )

        matched_domains = {t["domain"] for t in tiered}
        expected_domains = {
            str(j.get("domain"))
            for j in jobs
            if j.get("expected_eligible") and j.get("domain")
        }
        missing_domains = sorted(expected_domains - matched_domains)
        if missing_domains:
            errors.append(
                {
                    "id": "GLOBAL_DOMAIN_COVERAGE",
                    "errors": [f"Missing multi-domain matches: {missing_domains}"],
                }
            )

    return {
        "eval_path": str(eval_path),
        "total_jobs": len(jobs),
        "expected_eligible": sum(1 for j in jobs if j["expected_eligible"]),
        "expected_excluded": sum(1 for j in jobs if not j["expected_eligible"]),
        "facts_version": facts_version,
        "rank_fingerprint": rank_fingerprint,
        "missed_exclusions": missed_exclusions,
        "false_positives": false_positives,
        "reason_mismatches": reason_mismatches,
        "priority_mismatches": priority_mismatches,
        "location_mismatches": location_mismatches,
        "error_count": len(errors),
        "errors": errors,
        "per_job": per_job_results,
        "eligible_ranked_tiers": [
            {
                "id": t["id"],
                "domain": t["domain"],
                "title": t["title"],
                "priority_tier": t["priority_tier"],
                "bm25_score": t["bm25_score"],
                "rrf_score": t["rrf_score"],
                "composite_score": t["composite_score"],
                "tier": t["tier"],
            }
            for t in tiered_summary
        ],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint; exits non-zero whenever any evaluation error occurs."""
    parser = argparse.ArgumentParser(description="Run calibration evaluation suite on jobs_20.json.")
    parser.add_argument("--eval-path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--settings-path", type=Path, default=None)
    parser.add_argument("--facts-path", type=Path, default=None)
    args = parser.parse_args(argv)

    report = evaluate_dataset(
        eval_path=args.eval_path,
        settings_path=args.settings_path,
        facts_path=args.facts_path,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
