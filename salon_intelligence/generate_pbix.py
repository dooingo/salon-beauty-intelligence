"""
generate_pbix.py
Builds salon_intelligence.pbix — a real Power BI Desktop file.

The .pbix is a ZIP archive containing:
  [Content_Types].xml  — MIME registry
  Version              — PBI Desktop build string
  Settings / Metadata  — report metadata
  SecurityBindings     — (empty)
  DataModelSchema      — TMSL tabular model with M-expression embedded data
  Report/Layout        — page + visual definitions (JSON)
  DiagramLayout        — model diagram positions

Usage:
    python -m salon_intelligence.generate_pbix
"""

import json
import os
import uuid
import zipfile

import pandas as pd

from salon_intelligence import config

OUT = config.OUTPUT_DIR


# ── helpers ───────────────────────────────────────────────────────────────────

def _g() -> str:
    return str(uuid.uuid4()).replace("-", "")[:16]


# ── M-expression builder ──────────────────────────────────────────────────────

def _m_from_dataframe(df: pd.DataFrame) -> str:
    """Embed a DataFrame as a Power Query M Table.FromRows expression."""
    rows = []
    for _, row in df.iterrows():
        vals = []
        for col in df.columns:
            v = row[col]
            if pd.isna(v) if not isinstance(v, str) else False:
                vals.append("null")
            elif isinstance(v, bool):
                vals.append("true" if v else "false")
            elif isinstance(v, (int, float)):
                vals.append(repr(float(v)))
            else:
                escaped = str(v).replace('"', '""')
                vals.append(f'"{escaped}"')
        rows.append("        {" + ", ".join(vals) + "}")

    col_names = ", ".join(f'"{c}"' for c in df.columns)
    rows_str  = ",\n".join(rows)

    return (
        "let\n"
        "    Source = Table.FromRows(\n"
        "        {\n"
        f"{rows_str}\n"
        "        },\n"
        f"        type table [{col_names}]\n"
        "    )\n"
        "in\n"
        "    Source"
    )


# ── DataModelSchema (TMSL) ────────────────────────────────────────────────────

_DTYPE_MAP = {
    "object":          "string",
    "float64":         "double",
    "float32":         "double",
    "int64":           "int64",
    "int32":           "int64",
    "bool":            "boolean",
    "datetime64[ns]":  "dateTime",
}


def _bim_table(name: str, df: pd.DataFrame) -> dict:
    columns = []
    for col in df.columns:
        dtype    = str(df[col].dtype)
        pbi_type = _DTYPE_MAP.get(dtype, "string")
        columns.append({
            "name":        col,
            "dataType":    pbi_type,
            "sourceColumn": col,
            "summarizeBy": "sum" if pbi_type in ("double", "int64") else "none",
        })

    return {
        "name":    name,
        "columns": columns,
        "partitions": [{
            "name":     "Partition",
            "dataView": "full",
            "source": {
                "type":       "m",
                "expression": _m_from_dataframe(df),
            },
        }],
    }


def _data_model_schema(tables: dict) -> str:
    bim_tables = [_bim_table(n, df) for n, df in tables.items() if not df.empty]
    schema = {
        "name": "Model",
        "compatibilityLevel": 1550,
        "model": {
            "culture": "en-US",
            "tables":  bim_tables,
            "annotations": [
                {"name": "PBIDesktopVersion",             "value": "2.130.1131.0"},
                {"name": "__PBI_TimeIntelligenceEnabled",  "value": "0"},
            ],
        },
    }
    return json.dumps(schema, ensure_ascii=False, indent=2)


# ── Report/Layout helpers ─────────────────────────────────────────────────────

def _vc(x, y, w, h, cfg: dict, z: int = 100) -> dict:
    cfg.setdefault("name", _g())
    cfg["layouts"] = [{"id": 0, "position": {
        "x": x, "y": y, "z": z,
        "width": w, "height": h,
        "tabOrder": z + 1000,
    }}]
    return {
        "x": x, "y": y, "z": z,
        "width": w, "height": h,
        "config": json.dumps(cfg),
        "filters": "[]",
        "query":   "{}",
        "dataTransforms": "{}",
    }


def _textbox(x, y, w, h, text: str, size: int = 16, bold: bool = True,
             color: str = "#1B3A6B") -> dict:
    para = [{
        "hangingIndent": 0,
        "horizontalTextAlignment": "left",
        "textRuns": [{
            "value": text,
            "textStyle": {
                "fontFamily": "Segoe UI",
                "fontSize":   f"{size}pt",
                "fontWeight": "bold" if bold else "normal",
                "color":      color,
            },
        }],
    }]
    cfg = {
        "singleVisual": {
            "visualType": "textbox",
            "objects": {"general": [{"properties": {
                "paragraphs": {"expr": {"Literal": {"Value": json.dumps(para)}}}
            }}]},
        }
    }
    return _vc(x, y, w, h, cfg, z=0)


def _table(x, y, w, h, table: str, cols: list, z: int = 100) -> dict:
    frm    = [{"Name": "t", "Entity": table, "Type": 0}]
    select = []
    proj   = {"Values": []}
    for col in cols:
        ref = f"{table}.{col}"
        select.append({
            "Column": {
                "Expression": {"SourceRef": {"Source": "t"}},
                "Property":   col,
            },
            "Name": ref,
        })
        proj["Values"].append({"queryRef": ref, "active": True})

    cfg = {
        "singleVisual": {
            "visualType": "tableEx",
            "projectionSchema": proj,
            "prototypeQuery": {
                "Version": 2,
                "From":    frm,
                "Select":  select,
            },
        }
    }
    return _vc(x, y, w, h, cfg, z=z)


def _bar(x, y, w, h, table: str, cat: str, val: str, z: int = 100) -> dict:
    frm = [{"Name": "t", "Entity": table, "Type": 0}]
    cfg = {
        "singleVisual": {
            "visualType": "barChart",
            "projectionSchema": {
                "Y":        [{"queryRef": f"{table}.{val}", "active": True}],
                "Category": [{"queryRef": f"{table}.{cat}", "active": True}],
            },
            "prototypeQuery": {
                "Version": 2,
                "From":    frm,
                "Select": [
                    {
                        "Column": {
                            "Expression": {"SourceRef": {"Source": "t"}},
                            "Property":   cat,
                        },
                        "Name": f"{table}.{cat}",
                    },
                    {
                        "Column": {
                            "Expression": {"SourceRef": {"Source": "t"}},
                            "Property":   val,
                        },
                        "Name": f"{table}.{val}",
                    },
                ],
                "OrderBy": [{
                    "Direction": 2,
                    "Expression": {
                        "Column": {
                            "Expression": {"SourceRef": {"Source": "t"}},
                            "Property":   val,
                        }
                    },
                }],
            },
        }
    }
    return _vc(x, y, w, h, cfg, z=z)


def _page(pid: int, name: str, label: str, visuals: list,
          w: int = 1280, h: int = 720) -> dict:
    page_cfg = {
        "relationships": [],
        "objects": {
            "page": [{
                "properties": {
                    "background": {
                        "expr": {"ThemeDataColor": {"ColorExpressionValue": 7, "Percent": -5}}
                    }
                }
            }]
        },
    }
    return {
        "id":              pid,
        "name":            name,
        "displayName":     label,
        "visualContainers": visuals,
        "width":  w,
        "height": h,
        "config": json.dumps(page_cfg),
    }


# ── Report layout ─────────────────────────────────────────────────────────────

def _report_layout(master: pd.DataFrame, momentum: pd.DataFrame,
                   corr: pd.DataFrame,   recs: pd.DataFrame) -> dict:

    # ── page 1 · Overview ────────────────────────────────────────────────────
    MASTER_COLS = [c for c in ["keyword", "trend_score", "tier",
                               "momentum_pct", "classification",
                               "confidence_rating", "confidence_score"]
                   if c in master.columns]
    p1 = [
        _textbox(20, 14, 720, 44, "Salon Trend Intelligence — Overview", size=18),
        _bar  (20,  70, 760, 600, "TrendMaster", "keyword", "trend_score"),
        _table(800, 70, 460, 600, "TrendMaster", MASTER_COLS),
    ]

    # ── page 2 · Momentum ───────────────────────────────────────────────────
    MOM_COLS = [c for c in ["keyword", "momentum_pct", "classification",
                             "prev_score", "current_score"]
                if c in momentum.columns]
    p2 = [
        _textbox(20, 14, 600, 44, "Trend Momentum Analysis", size=18),
        _bar  (20,  70, 760, 600, "Momentum", "keyword", "momentum_pct"),
        _table(800, 70, 460, 600, "Momentum", MOM_COLS),
    ]

    # ── page 3 · KPI Correlations ────────────────────────────────────────────
    CORR_COLS = [c for c in ["keyword", "kpi_metric", "pearson_r",
                              "correlation_strength", "significance",
                              "direction", "n_observations"]
                 if c in corr.columns]
    p3 = [
        _textbox(20, 14, 700, 44, "KPI Correlation Analysis", size=18),
        _table(20, 70, 1240, 600, "KPICorrelation", CORR_COLS),
    ]

    # ── page 4 · Recommendations ─────────────────────────────────────────────
    REC_COLS = [c for c in ["priority", "action_type", "keyword",
                             "recommendation", "trend_score",
                             "momentum_class", "confidence"]
                if c in recs.columns]
    p4 = [
        _textbox(20, 14, 700, 44, "Business Recommendations", size=18),
        _table(20, 70, 1240, 600, "Recommendations", REC_COLS),
    ]

    report_cfg = {
        "version": "5.37",
        "themeCollection": {
            "baseTheme": {"name": "CY19SU09", "version": "0", "type": 2}
        },
        "activeSectionIndex": 0,
    }

    return {
        "id": 0,
        "resourcePackages": [],
        "sections": [
            _page(0, "PageOverview",  "Overview",         p1),
            _page(1, "PageMomentum",  "Momentum",         p2),
            _page(2, "PageKPI",       "KPI Correlations", p3),
            _page(3, "PageRecs",      "Recommendations",  p4),
        ],
        "config":  json.dumps(report_cfg),
        "filters": "[]",
    }


# ── ZIP assembly ──────────────────────────────────────────────────────────────

_CONTENT_TYPES = """\
<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="json" ContentType="application/json" />
  <Default Extension="xml"  ContentType="application/xml"  />
  <Override PartName="/DataModelSchema"  ContentType="application/x-ms-bim" />
  <Override PartName="/DiagramLayout"   ContentType="application/json" />
  <Override PartName="/Report/Layout"   ContentType="application/json" />
  <Override PartName="/SecurityBindings" ContentType="application/octet-stream" />
  <Override PartName="/Settings"        ContentType="application/json" />
  <Override PartName="/Metadata"        ContentType="application/json" />
  <Override PartName="/Version"         ContentType="application/octet-stream" />
</Types>"""


def build_pbix(open_after: bool = True) -> str:
    def load(fname: str) -> pd.DataFrame:
        p = os.path.join(OUT, fname)
        return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

    master   = load("powerbi_master.csv")
    momentum = load("momentum_analysis.csv")
    corr     = load("kpi_correlation.csv")
    recs     = load("recommendations.csv")

    tables = {
        "TrendMaster":    master,
        "Momentum":       momentum,
        "KPICorrelation": corr,
        "Recommendations": recs,
    }

    dms    = _data_model_schema(tables)
    layout = _report_layout(master, momentum, corr, recs)

    out_path = os.path.join(OUT, "salon_intelligence.pbix")
    os.makedirs(OUT, exist_ok=True)

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("Version",             "2.128.751.0")
        zf.writestr("Settings",            json.dumps({"Version": 2, "AutoRefreshPageDuration": 0}))
        zf.writestr("Metadata",            json.dumps({"version": "1.0", "createdFrom": "Desktop"}))
        zf.writestr("SecurityBindings",    b"")
        zf.writestr("DataModelSchema",     dms)
        zf.writestr("Report/Layout",       json.dumps(layout, ensure_ascii=False))
        zf.writestr("DiagramLayout",       json.dumps({"version": "0", "pinned": False}))

    size_kb = os.path.getsize(out_path) // 1024
    print(f"[PBIX] Saved → {out_path}  ({size_kb} KB)")

    if open_after:
        import subprocess
        pbi = r"C:\Program Files\Microsoft Power BI Desktop\bin\PBIDesktop.exe"
        if os.path.exists(pbi):
            subprocess.Popen([pbi, out_path])
            print("[PBIX] Launched Power BI Desktop.")
        else:
            print("[PBIX] Power BI Desktop not found at expected path — open the file manually.")

    return out_path


if __name__ == "__main__":
    build_pbix(open_after=True)
