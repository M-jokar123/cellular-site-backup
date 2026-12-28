"""Small synthetic experiment using the multisite dispatch kernel."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "model" / "daylong"))
import kernel as k
import numpy as np
import pandas as pd


def main():
    cfg = k.Config()
    events = pd.DataFrame(
        {
            "start_hour": np.arange(24, dtype=float),
            "duration_h": np.tile([1.0, 3.0, 5.0, 8.0], 6),
            "day": "2000-01-01",
        }
    )
    hour = np.arange(96) / 4
    profiles = np.array([1.5 + 0.25 * np.cos((hour - 14) * np.pi / 12)])
    bank = k.make_bank(cfg, "residential", events, profiles, 128, 90210)
    forecasts = (*k.forecast_tables(cfg), *k.survival_model(events))
    print("Synthetic example | 128 outages | 6 kWh | five enrolled EVs")
    for policy, name in [
        (1, "Immediate"),
        (8, "75% threshold"),
        (11, "Reserve deadline"),
    ]:
        result = k.replay(
            *(bank[x] for x in ("times", "loads", "books", "meta")),
            6.0,
            5,
            3,
            k.policies()[policy],
            *forecasts,
            k.phys_vector(cfg),
            0.25,
        )
        if (
            not np.isfinite(result).all()
            or np.max(abs(result[:, 7])) > 1e-6
            or not np.array_equal(result[:, 0] > 0, result[:, 10] > 0)
        ):
            raise ValueError("Invalid event output or power balance")
        print(
            f"{name:17s}  requests/outage {result[:, 2].mean():.3f}  interruption fraction {result[:, 0].mean():.3f}"
        )


if __name__ == "__main__":
    main()
