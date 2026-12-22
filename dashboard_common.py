"""Shared adapters for notebook and both dashboard options."""
import os
import io
from pathlib import Path
from datetime import datetime
import pandas as pd
import copilot_core as core
from sensor_simulation import simulate, simulation_summary

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.chart import BarChart, Reference

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_project():
    kb = core.load_knowledge_base(DATA_DIR / "troubleshooting_knowledge_base.csv")
    impedance = core.load_impedance_table(DATA_DIR / "acoustic_impedance_reference.csv")
    rules = core.load_blindzone_rules(DATA_DIR / "blindzone_rules.csv")
    scenarios = pd.read_csv(DATA_DIR / "problem_scenarios.csv")
    return kb, impedance, rules, scenarios, core.build_search_index(kb)


def model_ready():
    try:
        import requests
        url = os.environ.get("MODEL_SERVER_URL", "http://127.0.0.1:8765")
        resp = requests.get(url + "/health", timeout=2)
        return resp.ok and resp.json().get("status") == "ready"
    except Exception:
        return False


def classification_evaluation(scenarios, index):
    result = scenarios[["scenario_id", "description", "expected_category"]].copy()
    result["predicted_category"] = result["description"].map(lambda text: core.classify_problem(text, index))
    result["correct"] = result["expected_category"] == result["predicted_category"]
    return result


def diagnose_simulation(problem, settings, project, medium=None, target=None, manual=None, measured_context=None):
    if not model_ready():
        raise RuntimeError("Qwen is not ready. Start the mandatory model server for AI diagnosis; simulation is independent.")
    _, impedance, rules, _, index = project
    extra = dict(manual or {})
    if measured_context:
        extra["measured_context"] = str(measured_context)
    if settings is not None:
        r = simulate(**settings)
        extra.update({"temperature_c": settings["temperature_c"],
                 "nominal_temp_c": settings["nominal_c"],
                 "echo_time_s": r["tof_ms"]/1000,
                 "pulse_count": int(settings["pulse_count"]),
                 "simulation_context": simulation_summary(r)})
    if medium is not None and target is not None:
        extra.update(medium=medium, target_material=target)
    return core.diagnose(problem, index, impedance, rules, extra_params=extra or None)


def format_report(r):
    evidence = "\n\n".join(
        f"- {e['doc_id']} | section {e['section']} | page {e['page']} (similarity {e['similarity']:.3f})\n  {e['text']}"
        for e in r["evidence"])
    return (f"# Ultrasonic diagnostic report\n\n"
            f"Problem: {r['problem_text']}\n\n"
            f"Category: {r['category']}\n\n"
            f"Retrieval support: {r['decision']['confidence']} (heuristic, not validated confidence)\n\n"
            f"## Root-cause hypothesis\n{r['root_cause_text']}\n\n"
            f"## AI-suggested actions\n{r['actions_text']}\n\n"
            f"## Engineering checklist\n" + "\n".join("- " + a for a in r["recommended_actions"]) +
            f"\n\n## First action\n{r['decision']['rationale']}\n\n"
            f"## Input parameters\n{r['parameters']}\n\n"
            f"## Calculations\n{r['calculations']}\n\n"
            f"## Retrieved reference entries (citations not independently verified)\n{evidence}\n\n"
            "This report is decision support, not proof of a hardware fault. Physics-simulated values are not measurements. TUS-Echo signal features are measured-derived; replay settings are offline and do not establish a hardware fault or physical ToF.")


# ============================================================================
# Excel export — accumulated multi-scenario diagnostic workbook
# ============================================================================

_HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
_HEADER_FONT = Font(color="FFFFFF", bold=True, size=11)
_TITLE_FONT = Font(bold=True, size=14, color="1F4E78")
_SUBHEAD_FONT = Font(bold=True, size=11, color="1F4E78")
_WRAP = Alignment(wrap_text=True, vertical="top")
_THIN = Side(style="thin", color="B7B7B7")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)


def _style_header_row(ws, row, n_cols):
    for col in range(1, n_cols + 1):
        c = ws.cell(row=row, column=col)
        c.fill = _HEADER_FILL
        c.font = _HEADER_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = _BORDER


def _autosize(ws, widths):
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _kv_table(ws, start_row, title, data: dict):
    ws.cell(row=start_row, column=1, value=title).font = _SUBHEAD_FONT
    r = start_row + 1
    for k, v in data.items():
        ws.cell(row=r, column=1, value=str(k)).font = Font(bold=True)
        ws.cell(row=r, column=2, value=str(v)).alignment = _WRAP
        r += 1
    return r + 1


def _flatten_calculations(calculations: dict) -> dict:
    """Flattens nested calculation dicts (speed_of_sound, ideal_reflection,
    blind_zone, etc.) into simple key/value pairs for a two-column table."""
    flat = {}
    for key, value in (calculations or {}).items():
        if isinstance(value, dict):
            for k2, v2 in value.items():
                flat[f"{key}.{k2}"] = v2
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, dict):
                    flat[f"{key}[{idx}]"] = "; ".join(f"{k}={v}" for k, v in item.items())
                else:
                    flat[f"{key}[{idx}]"] = item
        else:
            flat[key] = value
    return flat


def build_excel_workbook(reports: list) -> bytes:
    """Builds one formatted, multi-sheet Excel workbook from a list of
    diagnosis report dicts. Sheet 1 is a Summary with a category chart;
    one detail sheet per scenario follows, each with an evidence-similarity
    chart. Returns raw .xlsx bytes, ready for st.download_button."""
    if not reports:
        raise ValueError("No diagnosis runs to export yet. Run at least one diagnosis first.")

    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"

    headers = ["#", "Timestamp", "Problem description", "Predicted category",
               "Confidence", "Suggested first action"]
    summary.append(headers)
    _style_header_row(summary, 1, len(headers))

    category_counts = {}
    for i, r in enumerate(reports, start=1):
        row = [i, r.get("_timestamp", ""), r["problem_text"], r["category"],
               r["decision"]["confidence"], r["decision"]["rationale"][:300]]
        summary.append(row)
        cell_row = summary.max_row
        for col in range(1, len(headers) + 1):
            cell = summary.cell(row=cell_row, column=col)
            cell.alignment = _WRAP
            cell.border = _BORDER
        category_counts[r["category"]] = category_counts.get(r["category"], 0) + 1

    _autosize(summary, [4, 16, 45, 24, 12, 45])
    summary.freeze_panes = "A2"
    summary.row_dimensions[1].height = 30

    cat_row = summary.max_row + 3
    summary.cell(row=cat_row, column=1, value="Category").font = _SUBHEAD_FONT
    summary.cell(row=cat_row, column=2, value="Count").font = _SUBHEAD_FONT
    for j, (cat, cnt) in enumerate(category_counts.items(), start=1):
        summary.cell(row=cat_row + j, column=1, value=cat)
        summary.cell(row=cat_row + j, column=2, value=cnt)

    chart = BarChart()
    chart.title = "Scenarios by predicted category"
    chart.y_axis.title = "Count"
    chart.x_axis.title = "Category"
    data_ref = Reference(summary, min_col=2, min_row=cat_row, max_row=cat_row + len(category_counts))
    cats_ref = Reference(summary, min_col=1, min_row=cat_row + 1, max_row=cat_row + len(category_counts))
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.width, chart.height = 18, 10
    summary.add_chart(chart, "H2")

    for i, r in enumerate(reports, start=1):
        ws = wb.create_sheet(f"Scenario {i}"[:31])
        ws.column_dimensions["A"].width = 26
        ws.column_dimensions["B"].width = 90

        ws.cell(row=1, column=1, value=f"Scenario {i} — {r['category']}").font = _TITLE_FONT
        ws.merge_cells("A1:B1")

        row = 3
        ws.cell(row=row, column=1, value="Problem description").font = Font(bold=True)
        ws.cell(row=row, column=2, value=r["problem_text"]).alignment = _WRAP
        ws.row_dimensions[row].height = 40
        row += 2

        ws.cell(row=row, column=1, value="Predicted category").font = Font(bold=True)
        ws.cell(row=row, column=2, value=r["category"])
        row += 1
        ws.cell(row=row, column=1, value="Retrieval confidence").font = Font(bold=True)
        ws.cell(row=row, column=2, value=r["decision"]["confidence"])
        row += 2

        for label, key in [("Root-cause hypothesis", "root_cause_text"),
                            ("AI-suggested actions", "actions_text"),
                            ("Suggested first action", None)]:
            ws.cell(row=row, column=1, value=label).font = _SUBHEAD_FONT
            row += 1
            text = r[key] if key else r["decision"]["rationale"]
            ws.cell(row=row, column=1, value=text).alignment = _WRAP
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=2)
            ws.row_dimensions[row].height = 60
            row += 2

        ws.cell(row=row, column=1, value="Engineering checklist").font = _SUBHEAD_FONT
        row += 1
        for action in r["recommended_actions"]:
            ws.cell(row=row, column=1, value="•")
            ws.cell(row=row, column=2, value=action).alignment = _WRAP
            row += 1
        row += 1

        row = _kv_table(ws, row, "Input parameters", r["parameters"])
        row = _kv_table(ws, row, "Calculations", _flatten_calculations(r["calculations"]))

        ws.cell(row=row, column=1, value="Retrieved knowledge-base evidence").font = _SUBHEAD_FONT
        row += 1
        ev_header_row = row
        for col, h in enumerate(["doc_id", "section", "page", "similarity", "text"], start=1):
            ws.cell(row=ev_header_row, column=col, value=h).font = Font(bold=True)
        row += 1
        ev_start_row = row
        for e in r["evidence"]:
            ws.cell(row=row, column=1, value=e["doc_id"])
            ws.cell(row=row, column=2, value=e["section"])
            ws.cell(row=row, column=3, value=e["page"])
            ws.cell(row=row, column=4, value=e["similarity"])
            ws.cell(row=row, column=5, value=e["text"]).alignment = _WRAP
            row += 1
        ev_end_row = row - 1

        if r["evidence"]:
            ev_chart = BarChart()
            ev_chart.title = "Evidence similarity scores"
            ev_chart.y_axis.title = "Similarity"
            data_ref = Reference(ws, min_col=4, min_row=ev_header_row, max_row=ev_end_row)
            cats_ref = Reference(ws, min_col=1, min_row=ev_start_row, max_row=ev_end_row)
            ev_chart.add_data(data_ref, titles_from_data=True)
            ev_chart.set_categories(cats_ref)
            ev_chart.width, ev_chart.height = 16, 8
            ws.add_chart(ev_chart, f"G{ev_header_row}")

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
