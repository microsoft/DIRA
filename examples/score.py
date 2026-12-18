# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.warp import Resampling, reproject
from shapely.ops import transform

from dira import labels as lab
from dira.agents.runner import saved_result
from dira.export import NODATA
from dira.layout import transformer
from dira.run import is_run
from dira.view import pick_square
from examples.cases import Case


def jobs(run_root: Path) -> list[dict]:
    if not is_run(run_root):
        return []
    out = []
    for job in sorted(run_root.glob("iterations/*/runs/*/*")):
        d = saved_result(job)
        err = job / "cc.err"
        tail = err.read_text(errors="replace", encoding="utf-8").strip() if err.exists() else ""
        out.append(
            {
                "job": f"{run_root.name}/{job.parents[2].name}/{job.name}",
                "ok": d.ok,
                "note": d.note,
                "cost_usd": d.cost_usd or 0.0,
                "premium_requests": d.premium_requests,
                "stderr_tail": "\n".join(tail.splitlines()[-3:]),
            }
        )
    return out


def truth_on_map(truth_path: Path, map_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with rasterio.open(map_path) as m, rasterio.open(truth_path) as t:
        pred = m.read(1)
        truth = np.full(pred.shape, NODATA, np.uint8)
        reproject(
            t.read(1),
            truth,
            src_transform=t.transform,
            src_crs=t.crs,
            src_nodata=NODATA,
            dst_transform=m.transform,
            dst_crs=m.crs,
            dst_nodata=NODATA,
            resampling=Resampling.mode,
        )
    return pred, truth


def map_score(info: dict, folder: Path, out_dir: Path) -> dict:
    pred, truth = truth_on_map(folder / info["groups"][0]["truth"], out_dir / "map.tif")
    ok = (pred != NODATA) & (truth != NODATA)
    y, p = truth[ok], pred[ok]
    classes = info["classes"]
    if info["kind"] == "buildings":
        b = classes.index("building")
        union = ((y == b) | (p == b)).sum()
        return {
            "building_iou": round(float(((y == b) & (p == b)).sum() / union), 3) if union else 0.0
        }
    per = {}
    for name in info["scored"]:
        k = classes.index(name)
        if (y == k).any():
            tp = ((y == k) & (p == k)).sum()
            per[name] = round(float(2 * tp / ((y == k).sum() + (p == k).sum())), 3)
    f1 = round(float(np.mean(list(per.values()))), 3) if per else 0.0
    return {"macro_f1": f1, "per_class_f1": per}


def features(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def site_accuracy(info: dict, folder: Path, labels: dict) -> dict:
    groups = {}
    for g in info["groups"]:
        rows = lab.labeled(labels[g["name"]], info["classes"])
        with rasterio.open(folder / g["imagery"][0]) as src:
            crs = src.crs
        right: dict[str, list[bool]] = {}
        for f in features(folder / g["sites"]):
            lon, lat = f["geometry"]["coordinates"][:2]
            square = pick_square(lon, lat, info["unit_m"], crs)
            truth = f["properties"]["truth"]
            got = [c for c, x in zip(rows["label"], rows["geometry"]) if lab.covers_pick(x, square)]
            right.setdefault(truth, []).append(bool(got) and got[-1] == truth)
        groups[g["name"]] = round(float(np.mean([np.mean(v) for v in right.values()])), 3)
    return {"accuracy": round(float(np.mean(list(groups.values()))), 3), "groups": groups}


def outline_f1(info: dict, folder: Path, labels: dict) -> dict:
    tp = fp = fn = 0
    for g in info["groups"]:
        with rasterio.open(folder / g["imagery"][0]) as src:
            to_m = transformer("EPSG:4326", src.crs).transform
        ref = [
            transform(to_m, shapely.geometry.shape(f["geometry"]))
            for f in features(folder / g["truth"])
        ]
        rows = lab.labeled(labels[g["name"]], info["classes"])
        outlines = rows.loc[rows["label"].isin(info["scored"]), "geometry"]
        drawn = [transform(to_m, x) for x in outlines if x.geom_type != "Point"]
        tree = shapely.STRtree(ref)
        free = set(range(len(ref)))
        for d in drawn:
            near = free.intersection(tree.query(d).tolist())
            iou, i = max(
                ((d.intersection(ref[i]).area / d.union(ref[i]).area, i) for i in near),
                default=(0.0, -1),
            )
            if iou >= 0.5:
                free.discard(i)
                tp += 1
            else:
                fp += 1
        fn += len(free)
    f1 = round(2 * tp / (2 * tp + fp + fn), 3) if tp + fp + fn else 0.0
    return {"f1_iou50": f1, "tp": tp, "fp": fp, "fn": fn}


def write(
    case: Case, info: dict, folder: Path, runs: dict[str, dict], out: Path, meta: dict
) -> dict:
    errors = [
        f"{name}: " + (r.get("error") or f"the run did not finish (stage {r.get('stage')})")
        for name, r in runs.items()
        if r.get("error") or not r.get("finished")
    ]
    js = [j for r in runs.values() for j in jobs(r["root"])]
    errors += [
        f"job {j['job']} failed: {j['note'] or j['stderr_tail'] or 'no answer'}"
        for j in js
        if not j["ok"]
    ]
    wanted = ("labels.parquet", "map.tif") if info["kind"] != "sites" else ("labels.parquet",)
    errors += [
        f"{name}: missing {f}"
        for name, r in runs.items()
        for f in wanted
        if not (r["out"] / f).exists()
    ]
    scores: dict = {}
    if not errors:
        labels = {name: lab.load(r["out"] / "labels.parquet") for name, r in runs.items()}
        if info["kind"] != "sites":
            scores = map_score(info, folder, next(iter(runs.values()))["out"])
        elif case.metric == "f1_iou50":
            scores = outline_f1(info, folder, labels)
        else:
            scores = site_accuracy(info, folder, labels)
    summary = {
        **meta,
        "case": case.name,
        "ok": not errors,
        "metric": case.metric,
        "score": scores.get(case.metric),
        "paper": case.paper,
        "scores": scores,
        "errors": errors,
        "jobs": {
            "n": len(js),
            "failed": sum(not j["ok"] for j in js),
            "cost_usd": round(sum(j["cost_usd"] for j in js), 2),
            "premium_requests": sum(j["premium_requests"] for j in js),
        },
        "job_list": js,
    }
    rep = out / "report"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    (rep / "summary.md").write_text(markdown(summary), encoding="utf-8")
    return summary


def markdown(s: dict) -> str:
    score = "-" if s["score"] is None else f"{s['score']:.3f}"
    lines = [
        f"# {s['case']} · seed {s['seed']}",
        "",
        f"{s['runner']} {s['model']} {s['effort']} · {s['size']}",
        "",
        "| Score | Got | Paper |",
        "|---|---|---|",
        f"| {s['metric']} | {score} | {s['paper']:.3f} |",
        "",
        f"Failed jobs: {s['jobs']['failed']} of {s['jobs']['n']}",
        "",
        f"Cost ${s['jobs']['cost_usd']:.2f} · {s['jobs']['premium_requests']} premium requests · "
        f"{s['minutes']:.0f} min",
        "",
        "## Scores",
        "",
        "```json",
        json.dumps(s["scores"], indent=1),
        "```",
        "",
        "## Errors",
        "",
    ]
    lines += [f"- {e}" for e in s["errors"]] or ["None."]
    return "\n".join(lines) + "\n"
