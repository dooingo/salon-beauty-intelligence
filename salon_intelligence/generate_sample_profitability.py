"""
generate_sample_profitability.py
Generates realistic cost-structure data for each salon service type.

Column schema
─────────────
  service_type          — matches KPI data service_type values
  labor_cost_pct        — labour as % of revenue  (decimal, e.g. 0.42)
  material_cost_pct     — products/materials as % of revenue
  avg_duration_min      — average chair/treatment time per appointment
  technician_level      — junior | senior | specialist
  monthly_fixed_cost    — KRW fixed cost allocated to this service (rent, utilities)
  target_utilisation    — ideal booking-slot fill rate (0–1)

Derived fields added by profitability.py
─────────────────────────────────────────
  gross_margin_pct, contribution_margin_per_booking,
  revenue_per_hour, contribution_margin_per_hour

Run once:
    python -m salon_intelligence.generate_sample_profitability
Produces: salon_intelligence/sample_profitability_data.csv
"""

import os
import numpy as np
import pandas as pd


# ── Service cost structure (based on Korean salon industry norms) ─────────────

_SERVICES = {
    #             labor   mat   dur_min  level      fixed_KRW   util
    "hair_coloring":    (0.38, 0.14,  90, "junior",      450_000, 0.78),
    "balayage":         (0.44, 0.09, 150, "senior",      380_000, 0.72),
    "scalp_treatment":  (0.35, 0.18,  60, "specialist",  420_000, 0.82),
    "mens_perm":        (0.37, 0.20, 120, "junior",      350_000, 0.75),
    "keratin":          (0.32, 0.28, 180, "specialist",  390_000, 0.60),
    "korean_style":     (0.42, 0.11, 120, "specialist",  400_000, 0.70),
    "premium_package":  (0.42, 0.10, 240, "senior",      500_000, 0.55),
    "damage_treatment": (0.35, 0.22,  75, "junior",      320_000, 0.68),
}


def generate(seed: int = 42) -> pd.DataFrame:
    rng  = np.random.default_rng(seed)
    rows = []

    for svc, (labor, mat, dur, level, fixed, util) in _SERVICES.items():
        # Add small noise so repeated runs can show variation
        labor_n = float(np.clip(labor + rng.normal(0, 0.005), 0.25, 0.60))
        mat_n   = float(np.clip(mat   + rng.normal(0, 0.005), 0.05, 0.35))
        rows.append({
            "service_type":         svc,
            "labor_cost_pct":       round(labor_n, 4),
            "material_cost_pct":    round(mat_n,   4),
            "avg_duration_min":     dur,
            "technician_level":     level,
            "monthly_fixed_cost":   fixed,
            "target_utilisation":   util,
        })

    return pd.DataFrame(rows)


def main():
    df  = generate()
    out = "salon_intelligence/sample_profitability_data.csv"
    os.makedirs("salon_intelligence", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} rows → {out}\n")

    # Quick-check derived margins
    df["gross_margin_pct"] = 1 - df["labor_cost_pct"] - df["material_cost_pct"]
    print(df[["service_type", "labor_cost_pct", "material_cost_pct",
              "gross_margin_pct", "avg_duration_min",
              "technician_level"]].to_string(index=False))


if __name__ == "__main__":
    main()
