"""Real data, step 1: download the public files and roll them up with Spark SQL."""

from __future__ import annotations

import json

from bstr.aggregate import prepare_binned_views, run_aggregation
from bstr.config import ROOT, RealConfig
from bstr.real_data import COUNTIES, QUARTERS, REAL_DIR, build, download


def main() -> None:
    download()
    meta = build()
    cfg = RealConfig(meta["zip_areas"], len(QUARTERS), len(COUNTIES))
    result = run_aggregation(
        cfg, REAL_DIR, REAL_DIR, verbose=False, prepare=prepare_binned_views, cell_table="cells.parquet"
    )
    stats = result["stats"]
    meta["table_rows"] = stats["output_rows"]
    meta["table_crashes"] = stats["total_events"]
    meta["rows_dropped_under_one_mile"] = stats["dropped_pairs"]
    out = ROOT / "results" / "real"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
