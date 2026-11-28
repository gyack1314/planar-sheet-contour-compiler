#!/usr/bin/env python3
"""命令行：编译纸样、预览轮廓、模拟路径、追踪来源、批量对照。

示例：

    python3 sheetc.py preview inputs/designs/tray.sheet --set shift=1.5
    python3 sheetc.py path inputs/designs/tray.sheet --set shift=0 --target loose \
        --targets inputs/mock-targets.json
    python3 sheetc.py trace inputs/designs/tray.sheet --target rigid \
        --targets inputs/mock-targets.json --segment 3
    python3 sheetc.py query inputs/designs/tray.sheet --layout reinforced keep bottom
    python3 sheetc.py query inputs/designs/tray.sheet path 12 6
    python3 sheetc.py trials inputs/designs/tray.sheet --requests inputs/requests.json \
        --targets inputs/mock-targets.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sheetlib import (SheetError, Target, analyze_topology, compile_source,
                      format_diagnostics, format_path, format_point, format_preview,
                      format_trace, generate_path, parse_source, trial_json)
from sheetlib.pathing import trace_segment
from sheetlib.report import _tag_short


def _read_source(path: Path):
    text = path.read_text(encoding="utf-8")
    return parse_source(text, path.name)


def _parse_sets(pairs: list[str]) -> dict:
    out = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"--set 需要 key=value，得到 {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _load_targets(path: str | None) -> dict[str, Target]:
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for name, spec in data.items():
        if name == "points_of_interest":
            continue
        out[name] = Target.from_dict(name, spec)
    return out


def _target_from_args(args) -> Target:
    targets = _load_targets(args.targets)
    if args.target and args.target in targets:
        return targets[args.target]
    if args.target and args.target not in targets and not args.targets:
        known = {"loose": Target("loose", 0.05, 0.5, 100.0),
                 "rigid": Target("rigid", 0.02, 2.4, 75.0)}
        if args.target in known:
            return known[args.target]
    if args.target and args.targets:
        raise SystemExit(f"目标 {args.target!r} 不在 {args.targets} 中")
    snap = args.snap if args.snap is not None else 0.05
    return Target.from_dict("custom", {"snap_mm": snap,
                                       "min_segment_mm": args.min_segment or 0.0,
                                       "max_turn_deg": args.max_turn or 180.0})


def _compile(args):
    sheet = _read_source(Path(args.file))
    return compile_source(sheet=sheet, name=Path(args.file).name,
                          params=_parse_sets(args.set), layout=args.layout,
                          snap=args.snap if args.snap is not None else 0.05,
                          tol=args.tol)


def cmd_preview(args):
    compiled = _compile(args)
    print(format_preview(compiled, canvas=not args.no_canvas))
    return 0


def cmd_path(args):
    compiled = _compile(args)
    target = _target_from_args(args)
    result = generate_path(compiled, target)
    if args.json:
        print(json.dumps(trial_json(result), ensure_ascii=False, indent=2))
    else:
        print(format_path(result))
    return 0 if result.feasible else 3


def cmd_trace(args):
    compiled = _compile(args)
    target = _target_from_args(args)
    result = generate_path(compiled, target)
    if args.segment is None and args.at:
        seg = result.segment_near(tuple(args.at), eps=max(args.eps, 1e-2))
        if seg is None:
            print(f"目标 {args.at} 附近没有模拟路径段", file=sys.stderr)
            return 2
        args.segment = seg.index
    if args.segment is None:
        print("需要 --segment 编号或 --at x,y", file=sys.stderr)
        return 2
    if args.json:
        traced = trace_segment(result, args.segment)
        seg = traced["segment"]
        print(json.dumps({
            "index": traced["index"],
            "segment": [list(seg.a), list(seg.b)],
            "loop": traced["loop"].index,
            "loop_orientation": traced["loop"].orientation,
            "sources": traced["sources"],
            "notes": traced["notes"],
        }, ensure_ascii=False, indent=2))
    else:
        print(format_trace(result, args.segment))
    return 0


def cmd_point(args):
    compiled = _compile(args)
    print(format_point(compiled, args.x, args.y))
    return 0


def cmd_topology(args):
    sheet = _read_source(Path(args.file))
    report = analyze_topology(sheet, args.layout or list(sheet.layouts)[-1])
    print(f"布局 {args.layout or list(sheet.layouts)[-1]}，分析模式 {report.mode}，"
          f"样本 {report.sample_count}")
    for bucket, title in ((report.invariants, "参数域内恒成立"),
                          (report.regions, "开区域成立"),
                          (report.degeneracies, "拓扑退化"),
                          (report.uncertainties, "位置不确定")):
        if bucket:
            print(f"{title}：")
            for item in bucket:
                if isinstance(item, str):
                    print(f"  · {item}")
                else:
                    print(f"  · {item['kind']} @ {item['at']}"
                          + (f"（声明行 {item['lines']}）" if item.get("lines") else ""))
    if report.sensitivity:
        print("参数敏感（只改一个参数就会改变结论）：")
        for item in report.sensitivity:
            if abs(item["from"] - item["to"]) <= 1e-9:
                where = f"在 {item['param']}={G_fmt_num(item['from'])} 处"
            else:
                where = (f"{item['param']} 从 {G_fmt_num(item['from'])} "
                         f"到 {G_fmt_num(item['to'])} 之间")
            print(f"  ~ {where}{item['detail']}（声明行 {item['lines']}）")
    return 0


def cmd_query(args):
    compiled = _compile(args)
    kind = args.query[0]
    if kind == "keep":
        side = args.query[1] if len(args.query) > 1 else None
        rows = [ls for ls in compiled.labels if side in (None, ls.side)]
        print(f"布局 {compiled.layout_name} 的保留边：")
        for ls in rows:
            print(f"  {ls.describe()}（声明行 {ls.line}）")
            for key in ls.fragment_keys:
                for bp in compiled.boundary:
                    if bp.key == key:
                        print(f"    片段 {G_fmt(bp.a)}->{G_fmt(bp.b)} 来源 {_tag_short(bp.tags)}")
        if not rows:
            print("  （没有匹配的保留边）")
        return 0
    if kind == "path":
        x, y = float(args.query[1]), float(args.query[2])
        target = _target_from_args(args)
        result = generate_path(compiled, target)
        segs = result.segments_at((x, y), eps=args.eps)
        print(f"点 ({x},{y}) 附近的模拟路径段（目标 {target.name}）：")
        if not segs:
            seg = result.segment_near((x, y), eps=max(args.eps, 1e-2))
            if seg:
                print(f"  最近段 [{seg.index}] {G_fmt(seg.a)}->{G_fmt(seg.b)}，"
                      f"距离 {_dist((x, y), seg.a, seg.b):.4f} mm")
                print("  " + format_trace(result, seg.index).replace("\n", "\n  "))
            else:
                print("  （没有路径经过该点）")
            return 0
        for seg in segs:
            print(f"  [{seg.index}] {G_fmt(seg.a)}->{G_fmt(seg.b)} 来源 {_tag_short(seg.tags)}")
        print("  追踪最近一段：")
        print("  " + format_trace(result, segs[0].index).replace("\n", "\n  "))
        return 0
    if kind == "component_count":
        print(f"布局 {compiled.layout_name}：连通区域 {compiled.component_count()}，"
              f"闭合环 {compiled.loop_count()}，面积 {G_fmt_num(compiled.area)} mm²")
        for i, comp in enumerate(compiled.components):
            print(f"  区域 {i}：面积 {G_fmt_num(comp.area)} mm²，范围 {comp.bbox()}")
        return 0
    if kind == "point":
        x, y = float(args.query[1]), float(args.query[2])
        print(format_point(compiled, x, y))
        return 0
    raise SystemExit(f"未知查询 {kind!r}")


def cmd_trials(args):
    sheet = _read_source(Path(args.file))
    requests = json.loads(Path(args.requests).read_text(encoding="utf-8"))
    targets = _load_targets(args.targets)
    rows = []
    failed = 0
    for trial in requests.get("trials", []):
        params = {k: v for k, v in trial.items() if k not in ("id", "target")}
        target = targets.get(trial["target"]) if trial.get("target") else None
        if trial.get("target") and target is None:
            print(f"未知目标 {trial['target']!r}", file=sys.stderr)
            return 2
        try:
            compiled = compile_source(sheet=sheet, name=Path(args.file).name, params=params,
                                      layout=args.layout,
                                      snap=args.snap if args.snap is not None else 0.05)
        except SheetError as exc:
            failed += 1
            rows.append({"id": trial["id"], "params": params, "status": "compile-error",
                         "errors": [d.render(Path(args.file).name) for d in exc.diagnostics]})
            continue
        if target is None:
            target = Target.from_dict("default", {"snap_mm": compiled.snap})
        result = generate_path(compiled, target)
        summary = trial_json(result)
        summary["id"] = trial["id"]
        summary["params"] = params
        summary["components"] = compiled.component_count()
        summary["degeneracies"] = [d["kind"] for d in compiled.topology.degeneracies]
        summary["remedies"] = [r.render() for r in result.remedies]
        rows.append(summary)
        if not result.feasible:
            failed += 1
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            if row["status"] == "compile-error":
                print(f"[{row['id']}] 参数 {row['params']} -> 编译失败")
                for err in row["errors"]:
                    print(f"    {err}")
                continue
            print(f"[{row['id']}] 参数 {row['params']} 目标 {row['target']} -> {row['status']}")
            print(f"    连通区域 {row['components']}，路径 {row['segments']} 段，"
                  f"切割 {G_fmt_num(row['cut_length'])} mm，保留 {G_fmt_num(row['kept_length'])} mm")
            if row["degeneracies"]:
                print(f"    拓扑退化：{'；'.join(row['degeneracies'])}")
            for v in row["violations"]:
                who = "、".join(v["instances"])
                print(f"    ! [{v['kind']}] {v['message']}（{v['at']}；实例 {who}；"
                      f"声明行 {v['lines']}）")
            for item in row["remedies"]:
                print(f"    → {item}")
    # 查询
    for query in requests.get("queries", []):
        if not query:
            continue
        layout, kind, *rest = query
        try:
            compiled = compile_source(sheet=sheet, name=Path(args.file).name, layout=layout,
                                      snap=args.snap if args.snap is not None else 0.05)
        except SheetError as exc:
            print(f"[查询] {layout} {kind}: 编译失败 —— "
                  + "；".join(d.render(Path(args.file).name) for d in exc.diagnostics))
            continue
        if kind == "keep":
            side = rest[0] if rest else None
            print(f"[查询] {layout} 保留边 {side}: "
                  + "；".join(ls.describe() for ls in compiled.labels
                             if side in (None, ls.side)))
        elif kind == "path":
            x, y = float(rest[0]), float(rest[1])
            target = targets.get(args.target or "loose") or Target("loose", 0.05, 0.5, 100)
            result = generate_path(compiled, target)
            segs = result.segments_at((x, y), eps=args.eps)
            print(f"[查询] {layout} 点 ({x},{y}) 的路径段："
                  + ("；".join(f"[{s.index}] {G_fmt(s.a)}->{G_fmt(s.b)} ({_tag_short(s.tags)})"
                               for s in segs) if segs else "无"))
        elif kind == "component_count":
            print(f"[查询] {layout} 连通区域 = {compiled.component_count()}")
        else:
            print(f"[查询] 未知 {kind}")
    return 3 if failed else 0


def cmd_compare(args):
    sheet = _read_source(Path(args.file))
    layouts = args.layouts or list(sheet.layouts)
    for spec in args.params:
        params = _parse_sets([spec])
        print(f"=== 参数 {params} ===")
        for layout in layouts:
            compiled = compile_source(sheet=sheet, name=Path(args.file).name,
                                      params=params, layout=layout,
                                      snap=args.snap if args.snap is not None else 0.05)
            target = _target_from_args(args)
            result = generate_path(compiled, target)
            print(f"  布局 {layout}：面积 {G_fmt_num(compiled.area)} mm²，"
                  f"连通 {compiled.component_count()}，环 {compiled.loop_count()}，"
                  f"保留 {sum(1 for ls in compiled.labels if ls.retained)}/{len(compiled.labels)}；"
                  f"路径 {result.status}（{len(result.segments)} 段）")
            for v in result.violations[:4]:
                print(f"      ! {v.kind} {v.message} 实例 {'、'.join(v.instances)}")
    return 0


def G_fmt(p):
    from sheetlib.geometry import fmt_pt
    return fmt_pt(p)


def G_fmt_num(v):
    from sheetlib.geometry import fnum
    return fnum(v)


def _dist(p, a, b):
    from sheetlib.pathing import _point_seg_distance
    return _point_seg_distance(p, a, b)


def build_parser():
    parser = argparse.ArgumentParser(description="平板纸样的编译、预览与路径模拟")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("file", help="纸样源文件")
        p.add_argument("--layout", default=None)
        p.add_argument("--set", action="append", metavar="K=V", default=[])
        p.add_argument("--snap", type=float, default=None)
        p.add_argument("--tol", type=float, default=1e-7)
        p.add_argument("--json", action="store_true")

    def target_args(p):
        p.add_argument("--target", default=None)
        p.add_argument("--targets", default=None)
        p.add_argument("--min-segment", type=float, default=None)
        p.add_argument("--max-turn", type=float, default=None)
        p.add_argument("--eps", type=float, default=1e-6)

    p = sub.add_parser("preview", help="输出可核对的轮廓")
    common(p)
    p.add_argument("--no-canvas", action="store_true")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("path", help="生成并核对模拟路径")
    common(p)
    target_args(p)
    p.set_defaults(func=cmd_path)

    p = sub.add_parser("trace", help="追踪路径段的源边")
    common(p)
    target_args(p)
    p.add_argument("--segment", type=int, default=None)
    p.add_argument("--at", nargs=2, type=float, default=None)
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("point", help="解释某坐标处的几何")
    common(p)
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.set_defaults(func=cmd_point)

    p = sub.add_parser("topology", help="参数域拓扑分析")
    common(p)
    p.set_defaults(func=cmd_topology)

    p = sub.add_parser("query", help="回答 requests.json 里的查询")
    common(p)
    p.add_argument("query", nargs="+")
    target_args(p)
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("trials", help="批量运行请求文件")
    common(p)
    p.add_argument("--requests", required=True)
    p.add_argument("--targets", required=True)
    p.add_argument("--target", default=None)
    p.add_argument("--eps", type=float, default=1e-6)
    p.set_defaults(func=cmd_trials)

    p = sub.add_parser("compare", help="对照多组尺寸 / 布局")
    common(p)
    p.add_argument("--params", action="append", default=[])
    p.add_argument("--layouts", nargs="+", default=None)
    target_args(p)
    p.set_defaults(func=cmd_compare)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except SheetError as exc:
        print(format_diagnostics(exc.diagnostics, Path(args.file).name), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
