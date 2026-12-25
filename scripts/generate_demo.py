"""Generate the reproducible synthetic coconut market price dataset.

This dataset is explicitly synthetic and built for the ModelReplay MVP so that
chronological splits, supply/quality price relationships, and controlled data
incidents (missing values, quintal/kg unit mismatches, numeric spikes) can be
demonstrated locally with zero external dependencies.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "coconut_market_demo.csv"

MARKETS = {
    "Tiptur": {"price_offset": 340.0, "arrivals_mean": 22000.0, "nut_weight": 595.0},
    "Arsikere": {"price_offset": 270.0, "arrivals_mean": 18500.0, "nut_weight": 580.0},
    "Pollachi": {"price_offset": 130.0, "arrivals_mean": 15000.0, "nut_weight": 560.0},
    "Kangayam": {"price_offset": 40.0, "arrivals_mean": 11500.0, "nut_weight": 545.0},
    "Kozhikode": {"price_offset": -160.0, "arrivals_mean": 7800.0, "nut_weight": 515.0},
}

VARIETIES = {
    "Tall": {"price_offset": 180.0, "weight_offset": 25.0, "moisture_offset": -0.6},
    "Hybrid": {"price_offset": 85.0, "weight_offset": 10.0, "moisture_offset": 0.0},
    "Dwarf": {"price_offset": -150.0, "weight_offset": -30.0, "moisture_offset": 0.8},
}

GRADES = {
    "Grade-A": {"price_offset": 310.0, "weight_offset": 22.0, "moisture_offset": -1.4},
    "FAQ": {"price_offset": 0.0, "weight_offset": 0.0, "moisture_offset": 0.0},
    "Milling": {"price_offset": -320.0, "weight_offset": -24.0, "moisture_offset": 2.1},
}


def generate_coconut_market_dataset(
    n_rows: int = 1200,
    seed: int = 42,
    start_date: str = "2022-01-01",
) -> pd.DataFrame:
    """Create a deterministic, explicitly synthetic coconut market CSV DataFrame."""
    if n_rows < 60:
        raise ValueError("n_rows must be at least 60 to support train/val/test splits.")

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_rows, freq="D")

    market_names = list(MARKETS.keys())
    variety_names = list(VARIETIES.keys())
    grade_names = list(GRADES.keys())

    market_probs = [0.24, 0.22, 0.22, 0.17, 0.15]
    variety_probs = [0.45, 0.35, 0.20]
    grade_probs = [0.30, 0.45, 0.25]

    rows = []
    market_price_history: dict[str, list[float]] = {m: [] for m in market_names}

    for idx, dt in enumerate(dates):
        market = str(rng.choice(market_names, p=market_probs))
        variety = str(rng.choice(variety_names, p=variety_probs))
        grade = str(rng.choice(grade_names, p=grade_probs))

        m_cfg = MARKETS[market]
        v_cfg = VARIETIES[variety]
        g_cfg = GRADES[grade]

        doy = dt.day_of_year
        # Monsoon / seasonal cycle (Jun-Sep higher rainfall, Dec-Mar dry harvest)
        monsoon_wave = 0.5 * (1.0 + np.sin(2.0 * np.pi * (doy - 140) / 365.25))
        rainfall_base = 8.0 + 75.0 * (monsoon_wave ** 2)
        rainfall_7d_mm = float(
            np.clip(rng.gamma(shape=1.8, scale=rainfall_base / 1.8), 0.0, 260.0)
        )

        # Arrivals rise in post-monsoon harvest and vary strongly by market
        harvest_factor = 1.0 + 0.25 * np.cos(2.0 * np.pi * (doy - 45) / 365.25)
        arrivals_kg = float(
            np.clip(
                m_cfg["arrivals_mean"] * harvest_factor * rng.lognormal(mean=0.0, sigma=0.38),
                1000.0,
                85000.0,
            )
        )

        avg_nut_weight_g = float(
            np.clip(
                m_cfg["nut_weight"]
                + v_cfg["weight_offset"]
                + g_cfg["weight_offset"]
                + rng.normal(0.0, 48.0),
                340.0,
                860.0,
            )
        )

        copra_moisture_pct = float(
            np.clip(
                11.0
                + v_cfg["moisture_offset"]
                + g_cfg["moisture_offset"]
                + 0.036 * rainfall_7d_mm
                + rng.normal(0.0, 2.2),
                4.5,
                28.0,
            )
        )

        # Strictly past-known trailing 7-day average modal price for the market
        hist = market_price_history[market]
        if hist:
            prev_7d_avg_price = float(np.mean(hist[-7:]))
        else:
            prev_7d_avg_price = float(3400.0 + m_cfg["price_offset"])

        # True price mechanics (INR / quintal), observable from seasonal calendar & physical attributes
        seasonal_price = 220.0 * np.sin(2.0 * np.pi * (doy - 220) / 365.25)
        supply_effect = -740.0 * np.log(arrivals_kg / 14500.0)
        weight_effect = 2.6 * (avg_nut_weight_g - 560.0)
        moisture_effect = -75.0 * (copra_moisture_pct - 11.5)
        rain_effect = -1.2 * rainfall_7d_mm
        momentum_effect = 0.08 * (prev_7d_avg_price - (3400.0 + m_cfg["price_offset"]))

        modal_price = (
            3450.0
            + m_cfg["price_offset"]
            + v_cfg["price_offset"]
            + g_cfg["price_offset"]
            + seasonal_price
            + supply_effect
            + weight_effect
            + moisture_effect
            + rain_effect
            + momentum_effect
            + float(rng.normal(0.0, 65.0))
        )
        modal_price = float(np.clip(round(modal_price, 2), 1400.0, 7800.0))

        market_price_history[market].append(modal_price)

        rows.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "market": market,
                "variety": variety,
                "grade": grade,
                "arrivals_kg": round(arrivals_kg, 2),
                "avg_nut_weight_g": round(avg_nut_weight_g, 2),
                "copra_moisture_pct": round(copra_moisture_pct, 2),
                "rainfall_7d_mm": round(rainfall_7d_mm, 2),
                "prev_7d_avg_price": round(prev_7d_avg_price, 2),
                "modal_price": modal_price,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic coconut market CSV.")
    parser.add_argument("--rows", type=int, default=1200, help="Number of daily rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path.")
    args = parser.parse_args()

    df = generate_coconut_market_dataset(n_rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated synthetic dataset: {args.output} ({len(df)} rows, seed={args.seed})")


if __name__ == "__main__":
    main()
