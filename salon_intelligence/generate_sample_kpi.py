"""
generate_sample_kpi.py
Generates realistic sample KPI data for testing the pipeline.

Run once before your first pipeline run:
    python -m salon_intelligence.generate_sample_kpi

Produces:  salon_intelligence/sample_kpi_data.csv
"""

import os
import numpy as np
import pandas as pd


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    dates = pd.date_range("2025-05-01", periods=12, freq="MS")

    services = {
        "hair_coloring":   {"base_rev": 4_000_000, "growth": 0.030, "bookings": 40, "ticket": 100_000, "ret": 0.70, "t_base": 65},
        "balayage":        {"base_rev": 3_500_000, "growth": 0.050, "bookings": 20, "ticket": 175_000, "ret": 0.68, "t_base": 80},
        "scalp_treatment": {"base_rev": 2_800_000, "growth": 0.080, "bookings": 32, "ticket":  87_500, "ret": 0.72, "t_base": 68},
        "mens_perm":       {"base_rev": 2_200_000, "growth": 0.100, "bookings": 25, "ticket":  88_000, "ret": 0.60, "t_base": 53},
        "keratin":         {"base_rev": 2_000_000, "growth": 0.010, "bookings": 14, "ticket": 142_857, "ret": 0.65, "t_base": 67},
        "korean_style":    {"base_rev": 1_500_000, "growth": 0.150, "bookings": 15, "ticket": 100_000, "ret": 0.62, "t_base": 84},
        "premium_package": {"base_rev": 3_000_000, "growth": 0.040, "bookings": 10, "ticket": 300_000, "ret": 0.75, "t_base": 61},
        "damage_treatment":{"base_rev": 1_800_000, "growth": 0.020, "bookings": 18, "ticket": 100_000, "ret": 0.63, "t_base": 56},
    }

    rows = []
    for svc, p in services.items():
        for i, date in enumerate(dates):
            gf    = (1 + p["growth"]) ** i
            noise = rng.normal(1.0, 0.05)

            rev      = int(p["base_rev"] * gf * noise)
            bookings = max(4, int(p["bookings"] * gf * rng.normal(1.0, 0.08)))
            avg_tkt  = rev // max(bookings, 1)
            ret      = float(np.clip(p["ret"] + rng.normal(0, 0.025), 0.40, 0.92))
            returning = int(bookings * ret)
            new_c    = max(0, bookings - returning)

            # trend_score_at_time: grows with service-specific trend base + noise
            t_score = float(np.clip(
                p["t_base"] + i * p["growth"] * 45 + rng.normal(0, 5),
                0, 100,
            ))

            rows.append({
                "date":                     date.strftime("%Y-%m-%d"),
                "service_type":             svc,
                "revenue":                  rev,
                "booking_count":            bookings,
                "avg_ticket_size":          avg_tkt,
                "customer_retention_rate":  round(ret, 3),
                "new_customers":            new_c,
                "returning_customers":      returning,
                "trend_score_at_time":      round(t_score, 1),
            })

    return pd.DataFrame(rows)


def main():
    df = generate()
    out = "salon_intelligence/sample_kpi_data.csv"
    os.makedirs("salon_intelligence", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Generated {len(df)} rows → {out}")
    print("\nSample (first 3 rows per service):")
    print(df.groupby("service_type").head(1).to_string(index=False))


if __name__ == "__main__":
    main()
