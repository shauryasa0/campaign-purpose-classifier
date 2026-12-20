"""Command-line entry point: `campaign-insights {generate,train,tag,report,all}`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import model as M
from .data import generate_assets
from .report import build_report


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["posted_at"])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="campaign-insights")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="create a synthetic asset export")
    g.add_argument("--n", type=int, default=4700)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--out", type=Path, default=Path("data/assets.csv"))

    t = sub.add_parser("train", help="train and evaluate the purpose classifier")
    t.add_argument("--data", type=Path, default=Path("data/assets.csv"))
    t.add_argument("--out", type=Path, default=Path("artifacts"))

    tg = sub.add_parser("tag", help="add predicted purpose tags to an export")
    tg.add_argument("--data", type=Path, default=Path("data/assets.csv"))
    tg.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    tg.add_argument("--out", type=Path, default=Path("data/assets_tagged.csv"))

    r = sub.add_parser("report", help="build the weekly KPI HTML report")
    r.add_argument("--data", type=Path, default=Path("data/assets_tagged.csv"))
    r.add_argument("--out", type=Path, default=Path("reports/kpi_report.html"))

    sub.add_parser("all", help="generate -> train -> tag -> report with defaults")
    a = p.parse_args(argv)

    if a.cmd in ("generate", "all"):
        out = getattr(a, "out", Path("data/assets.csv")) if a.cmd == "generate" else Path("data/assets.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        generate_assets(getattr(a, "n", 4700), getattr(a, "seed", 42)).to_csv(out, index=False)
        print(f"wrote {out}")
    if a.cmd in ("train", "all"):
        data, out = (a.data, a.out) if a.cmd == "train" else (Path("data/assets.csv"), Path("artifacts"))
        res = M.train_and_evaluate(_read(data))
        M.save(res, out)
        keys = ["cv_accuracy_mean", "test_accuracy", "test_macro_f1"]
        print(json.dumps({k: round(res.metrics[k], 4) for k in keys}))
    if a.cmd in ("tag", "all"):
        data, mp, out = ((a.data, a.model, a.out) if a.cmd == "tag" else
                         (Path("data/assets.csv"), Path("artifacts/model.joblib"), Path("data/assets_tagged.csv")))
        M.tag_assets(M.load(mp), _read(data)).to_csv(out, index=False)
        print(f"wrote {out}")
    if a.cmd in ("report", "all"):
        data, out = (a.data, a.out) if a.cmd == "report" else (Path("data/assets_tagged.csv"),
                                                              Path("reports/kpi_report.html"))
        df = _read(data)
        col = "predicted_purpose" if "predicted_purpose" in df else "purpose"
        print(f"wrote {build_report(df, out, purpose_col=col)}")


if __name__ == "__main__":
    main()
