from __future__ import annotations

from pathlib import Path
import sys

import altair as alt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services import export_analysis_run


def main() -> None:
    table = pd.DataFrame(
        {
            "pres": [0.0, 10.0, 20.0],
            "temp": [16.2, 15.1, 13.9],
            "psal": [35.1, 35.2, 35.4],
        }
    )
    chart = (
        alt.Chart(table)
        .mark_line(color="#1F5A94")
        .encode(
            x=alt.X("temp:Q", title="Temperature"),
            y=alt.Y("pres:Q", title="Pressure", scale=alt.Scale(reverse=True)),
        )
    )

    result = export_analysis_run(
        run_kind="smoke_test",
        source_name="smoke_test.csv",
        profile_id="profile_demo",
        tables={"profile_table": table},
        charts={"temperature_profile": chart},
        summary={"status": "ok", "row_count": len(table)},
    )

    assert result.run_dir.exists()
    assert result.summary_path.exists()
    assert result.manifest_path.exists()
    assert any(path.suffix == ".csv" for path in result.csv_paths)
    assert any(path.suffix == ".html" for path in result.chart_paths)

    print("Run export smoke-test passed.")
    print(f"Run directory: {result.run_dir}")


if __name__ == "__main__":
    main()
