"""Optional development diagnostic review in the existing Results view."""
import sqlite3

import streamlit as st

from benchmark.failure_atlas import DEFINITIONS
from dashboard.data_access import atlas_preview_receipt, db_path
from dashboard.detail_views import localization_preview
from orchestrator.failure_atlas_registry import load_reports
from orchestrator.state_store import StateStore


def _label(model):
    seed = model["learning_seed"]
    return f"Seed {seed} · {model['run_id'][:8]}" if seed is not None else model["run_id"]


def _metric(slice_row, name):
    if name in slice_row["metrics"]:
        return slice_row["metrics"][name]["mean"]
    return None


def failure_atlas_view(incumbent_run_id):
    if not db_path().is_file():
        return
    try:
        reports = load_reports(StateStore(db_path(), read_only=True))
    except sqlite3.OperationalError:
        return
    if not reports:
        return
    with st.expander("Failure Atlas"):
        st.caption(reports[0]["label"])
        by_id = {row["report_id"]: row for row in reports}
        report_id = st.selectbox(
            "Diagnostic report", list(by_id), key="atlas_report",
            format_func=lambda value: f"Revision {by_id[value]['incumbent_revision']} · {value[:12]}",
        )
        report = by_id[report_id]
        models = {row["diagnostic_id"]: row for row in report["models"]}
        baseline = report["models"][0]
        st.caption(f"Recorded incumbent {_label(baseline)} · Cohort {report['identity']['cohort_id'][:12]}")
        if incumbent_run_id and baseline["run_id"] != incumbent_run_id:
            st.warning("This report uses an earlier incumbent or a different cohort. Its comparisons remain linked to the recorded cohort.")
        model_id = st.selectbox("Diagnostic model", list(models), format_func=lambda value: _label(models[value]),
                                key="atlas_model_" + report_id)
        model = models[model_id]
        archived = model["artifact_status"] != "FULL"
        if archived:
            st.warning("Metrics-only history. The model's case-level artifacts are unavailable under retention.")
        st.dataframe([
            {"Slice": name, "Images": row["n_images"], "Regions": row["n_regions"],
             "Coverage": _metric(row, "coverage"), "Success rate": _metric(row, "success"),
             "Pixel AP": _metric(row, "pixel_ap"), "Spill": _metric(row, "spill"),
             "Normal alarm rate": _metric(row, "normal_alarm"),
             "Coverage 95% interval": "–".join(f"{point:.3f}" for point in
                 (row["metrics"].get("coverage", {}).get("image_bootstrap_95") or []))}
            for name, row in model["slices"].items()
        ], hide_index=True)
        st.caption("Slices overlap. Blank metrics indicate an unavailable measurement or fewer than five valid images. "
                   "The fragmented slice measures annotation-region coverage on images containing a disconnected annotation.")
        pairs = [pair for pair in report["pairs"] if model_id in (pair["a"], pair["b"])]
        if pairs:
            labels = [f"{_label(models[pair['a']])} vs. {_label(models[pair['b']])}" for pair in pairs]
            index = st.selectbox("Matched comparison", range(len(pairs)), format_func=lambda i: labels[i],
                                 key="atlas_pair_" + model_id)
            pair = pairs[index]
            st.dataframe([
                {"Slice": name, "Matched images": row["n_common_images"], "A only": cells.get("a_only"),
                 "B only": cells.get("b_only"), "Both": cells.get("both"), "Neither": cells.get("neither"),
                 "Coverage Δ (B−A)": row["b_minus_a"].get("coverage", {}).get("mean"),
                 "Coverage Δ 95% interval": "–".join(f"{point:.3f}" for point in
                     (row["b_minus_a"].get("coverage", {}).get("image_bootstrap_95") or []))}
                for name, row in pair["slices"].items() for cells in [row["success_counts"] or {}]
            ], hide_index=True)
            st.caption(DEFINITIONS["uncertainty"])
        st.subheader(f"Cause hypotheses for {_label(baseline)}")
        for card in report["hypotheses"]:
            st.markdown(f"**{card['status']} · {card['confidence']} confidence.** {card['candidate_cause']}")
            st.write(card["proposed_test"])
            st.caption(card["falsification"])
        if not report["hypotheses"]:
            st.caption("No cause hypotheses recorded for this report.")
        control = report.get("frozen_control")
        if control:
            st.subheader("Frozen control outcome")
            calibration = control["calibration"]
            if calibration["status"] == "COMPLETE":
                alarms = calibration["normal_alarms"]
                development = calibration["development_normal_alarms"]
                delta = calibration["fragmented_coverage_delta"]
                if delta["mean"] is None:
                    st.write("Fragment coverage change unavailable.")
                else:
                    st.write(f"Fragment coverage change {delta['mean']:+.1%}.")
                st.caption(f"Normal assessment alarms {alarms['baseline']} → {alarms['alternative']} "
                           f"of {calibration['n_assessment']}. Development normal alarms "
                           f"{development['baseline']} → {development['alternative']} "
                           f"of {calibration['n_development_normals']}.")
                st.caption(calibration["readout"].replace("_", " ").capitalize())
            else:
                st.warning(
                    f"Calibration arm unavailable. The archive has counts for {calibration['n_original_calibration']} "
                    f"calibration and {calibration['n_original_assessment']} assessment normals, without the per-image scores."
                )
            ranking = control["ranking"]
            st.caption(f"{ranking['n_fragmented_images']} fragmented logical images · Source-image bootstrap")
            st.dataframe([
                {"Measure": label, "Images": metric["n_valid_images"], "Mean": metric["mean"],
                 "95% interval": "–".join(f"{value:.3f}" for value in (metric["image_bootstrap_95"] or []))}
                for key, label in (("worst_fragment_auroc", "Worst fragment AUROC"),
                                   ("within_annotation_rank_gap", "Within-annotation ranking gap"),
                                   ("area_matched_rank_gap", "Area-matched ranking gap"))
                for metric in [ranking["fragmented"][key]]
            ], hide_index=True)
            st.caption("The fragment-ranking readout is observational.")
            st.caption(" · ".join(f"{item['mechanism'].replace('_', ' ').capitalize()} {item['status'].lower()}"
                                  for item in control["hypotheses"]))
        if not archived:
            try:
                receipt = atlas_preview_receipt(model, report)
            except (ValueError, KeyError, TypeError):
                st.warning("The saved case preview differs from the verified diagnostic.")
            else:
                if receipt:
                    localization_preview(receipt, key="atlas_preview_" + model_id, show_normal_alarms=True)
                else:
                    st.caption("Case preview receipt unavailable.")
