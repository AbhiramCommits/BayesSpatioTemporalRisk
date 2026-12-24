"""Real data, step 3: county decisions, figures and reports/risk_readout.md."""

from __future__ import annotations

from bstr.real_readout import build_readout

if __name__ == "__main__":
    for name, table in build_readout().items():
        print(f"\n{name}\n{table.head(10).round(3).to_string(index=False)}")
