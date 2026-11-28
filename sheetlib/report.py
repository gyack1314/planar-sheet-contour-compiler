"""可核对的文本输出：轮廓预览、路径清单、追踪与差异。"""
from __future__ import annotations

import json
import math

from . import geometry as G
from .compiler import CompiledSheet, TopologyReport, describe_point as _describe_point
from .pathing import PathResult, build_loops, trace_segment
from .errors import Diagnostic


def _header(compiled: CompiledSheet) -> list[str]:
    sheet = compiled.sheet
    env = "，".join(f"{k}={G.fnum(v)}" for k, v in compiled.env.items()) or "（无参数）"
    ranges = "；".join(f"{k} ∈ [{G.fnum(p.lo)},{G.fnum(p.hi)}]"
                      for k, p in sheet.params.items())
    tol_text = f"{compiled.tol:.1e}" if compiled.tol < 1e-4 else G.fnum(compiled.tol)
    lines = [f"纸样 {compiled.source_name} / 布局 {compiled.layout_name}",
             f"参数 {env}" + (f"（{ranges}）" if ranges else ""),
             f"坐标容差 {tol_text} mm，吸附 {G.fnum(compiled.snap)} mm",
             f"面积 {G.fnum(compiled.area)} mm²，连通区域 {compiled.component_count()}，"
             f"闭合环 {compiled.loop_count()}，可见边界 {len(compiled.boundary)} 段"]
    return lines


def _topology_lines(report: TopologyReport, mark_here: bool = True) -> list[str]:
    lines = []
    if report.invariants:
        lines.append("参数域内恒成立：")
        lines += [f"  · {item}" for item in report.invariants]
    if report.regions:
        lines.append("只在部分尺寸成立（开区域）：")
        for item in report.regions:
            lines.append(f"  · {item['kind']} @ {item['at']}")
    if report.degeneracies:
        lines.append("拓扑退化（仅这些尺寸）：")
        for item in report.degeneracies:
            detail = f" —— {item['detail']}" if item["detail"] else ""
            refs = f"（声明行 {item['lines']}）" if item["lines"] else ""
            lines.append(f"  ! {item['kind']} @ {item['at']}{refs}{detail}")
    if report.sensitivity:
        lines.append("参数敏感（只改一个参数就会改变结论）：")
        for item in report.sensitivity:
            if abs(item["from"] - item["to"]) <= 1e-9:
                where = f"在 {item['param']}={G.fnum(item['from'])} 处"
            else:
                where = f"{item['param']} 从 {G.fnum(item['from'])} 到 {G.fnum(item['to'])} 之间"
            lines.append(f"  ~ {where}{item['detail']}（声明行 {item['lines']}）")
    if report.uncertainties:
        lines.append("位置不确定（采样不足）：")
        for item in report.uncertainties:
            lines.append(f"  ? {item['kind']} @ {item['at']}")
    if report.notes:
        lines += [f"  （{note}）" for note in report.notes]
    return lines


def _tag_short(tags) -> str:
    parts = []
    for t in tags:
        base = f"{t.instance}.{t.side}"
        if t.kind == "cut":
            base += "〔切〕"
        elif t.kind == "cut-same":
            base += "〔切·同向〕"
        elif t.kind == "reversed":
            base += "〔反向〕"
        if t.label:
            base += "〔保留〕"
        parts.append(f"{base} L{t.line}")
    return "；".join(parts) if parts else "无来源"


def _loop_order(compiled: CompiledSheet):
    loops = build_loops(compiled, compiled.snap)
    return loops


def _canvas(compiled: CompiledSheet, width: int = 70) -> list[str]:
    box = compiled.bbox()
    if box is None:
        return ["（空纸样）"]
    x0, y0, x1, y1 = box
    dx = max(x1 - x0, 1e-9)
    dy = max(y1 - y0, 1e-9)
    aspect = dy / dx
    height = max(4, min(30, int(round(width * aspect / 2.1))))
    boundary = compiled.boundary
    grid = []
    for row in range(height):
        y = y1 - (row + 0.5) / height * dy
        line = []
        for col in range(width):
            x = x0 + (col + 0.5) / width * dx
            inside = G.point_location((x, y), compiled.cells) != "outside"
            near = None
            best = min(dx / width, dy / height) * 0.75
            for bp in boundary:
                d = _dist_point_seg((x, y), bp.a, bp.b)
                if d <= best:
                    near = bp
                    break
            if near is not None:
                line.append("K" if near.kept else "#")
            elif inside:
                line.append("·")
            else:
                line.append(" ")
        grid.append("".join(line))
    return ["+" + "-" * width + "+"] + ["|" + row + "|" for row in grid] + \
           ["+" + "-" * width + "+",
            f"  范围 x[{G.fnum(x0)},{G.fnum(x1)}] y[{G.fnum(y0)},{G.fnum(y1)}]；"
            "# 边界，K 保留边，· 材料"]


def _dist_point_seg(p, a, b) -> float:
    if math.dist(a, b) <= 1e-12:
        return math.dist(p, a)
    t = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / \
        ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
    t = max(0.0, min(1.0, t))
    return math.dist(p, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))


def format_preview(compiled: CompiledSheet, *, canvas: bool = True,
                   show_topology: bool = True) -> str:
    lines = _header(compiled)
    lines.append("")
    loops = _loop_order(compiled)
    lines.append("轮廓（外环逆时针、孔环顺时针；材料在行进方向左侧）：")
    piece_no = 0
    for loop in loops:
        kind = "外环" if loop.orientation == "outer" else "孔环"
        left = "材料在左" if loop.material_left else "材料方向异常"
        lines.append(f"  环 {loop.index} {kind} 有向面积 {G.fnum(loop.signed_area)} mm²，{left}")
        for bp in loop.pieces:
            mark = " 保留" if bp.kept else ""
            lines.append(f"    [{piece_no:02d}] {G.fmt_pt(bp.a)}->{G.fmt_pt(bp.b)} "
                         f"长 {G.fnum(bp.length)}{mark}  来源 {_tag_short(bp.tags)}")
            piece_no += 1
    if not loops:
        lines.append("  （没有可见边界）")
    lines.append("")
    lines.append("保留边状态：")
    for ls in compiled.labels:
        lines.append(f"  {ls.describe()}（声明行 {ls.line}）")
        if ls.crossed_by:
            lines.append(f"    被切口穿过：{'；'.join(ls.crossed_by)}")
    if not compiled.labels:
        lines.append("  （没有声明保留边）")
    if show_topology:
        lines.append("")
        lines.append("拓扑：")
        lines += _topology_lines(compiled.topology)
    notes = [d for d in compiled.diagnostics if d.severity != "error"]
    if notes:
        lines.append("")
        lines.append("说明：")
        lines += ["  " + d.render(compiled.source_name) for d in notes]
    if canvas:
        lines.append("")
        lines.append("位置图：")
        lines += _canvas(compiled)
    return "\n".join(lines)


def format_path(result: PathResult, *, show_preview_header: bool = True) -> str:
    compiled = result.compiled
    lines = []
    if show_preview_header:
        lines.append(_header(compiled)[0])
        lines.append(_header(compiled)[1])
        lines.append(f"模拟目标 {result.target.name}：吸附 {G.fnum(result.target.snap_mm)} mm，"
                     f"最小线段 {G.fnum(result.target.min_segment_mm)} mm，"
                     f"最大转角 {G.fnum(result.target.max_turn_deg)}°")
        lines.append(f"结果 {result.status}：路径 {len(result.chains)} 条链，"
                     f"{len(result.segments)} 段，切割长度 {G.fnum(result.cut_length())} mm，"
                     f"保留长度 {G.fnum(result.kept_length())} mm")
        lines.append("")
    for loop in result.loops:
        kind = "外环" if loop.orientation == "outer" else "孔环"
        lines.append(f"环 {loop.index} {kind} 有向面积 {G.fnum(loop.signed_area)} mm²，"
                     f"材料在左={loop.material_left}，保留长度 {G.fnum(loop.keep_length)} mm")
        for chain in loop.chains:
            state = "闭合" if chain.closed else "开链（保留边断开）"
            lines.append(f"  链 {chain.index} {state}，{len(chain.segments)} 段，"
                         f"长 {G.fnum(chain.length)} mm")
            for seg in chain.segments:
                approx = "（近似）" if seg.approximated else ""
                lines.append(f"    [{seg.index:02d}] {G.fmt_pt(seg.a)}->{G.fmt_pt(seg.b)} "
                             f"长 {G.fnum(seg.length)}{approx}  来源 {_tag_short(seg.tags)}")
    lines.append("")
    lines.append("交付检查：")
    for check in result.checks:
        mark = "通过" if check.passed else "不通过"
        lines.append(f"  [{mark}] {check.name}：{check.detail}")
    if result.violations:
        lines.append("")
        lines.append("无法按当前轮廓与目标生成可交付路径；以下要求不成立：")
        for v in result.violations:
            lines.append("  " + v.render())
    if result.remedies:
        lines.append("")
        lines.append("判断建议：")
        for item in result.remedies:
            lines.append("  · " + item.render())
    if result.notes:
        lines.append("")
        lines.append("说明：")
        for note in result.notes:
            lines.append("  " + note)
    lines.append("")
    lines.append("整理后的纸样与预览差异：")
    for row in result.diff():
        lines.append("  " + row)
    return "\n".join(lines)


def _trial_summary(result: PathResult) -> dict:
    return {
        "status": result.status,
        "target": result.target.name,
        "segments": len(result.segments),
        "chains": len(result.chains),
        "cut_length": round(result.cut_length(), 6),
        "kept_length": round(result.kept_length(), 6),
        "loops": [{"orientation": loop.orientation,
                   "signed_area": round(loop.signed_area, 6),
                   "material_left": loop.material_left} for loop in result.loops],
        "violations": [{"kind": v.kind, "message": v.message, "instances": v.instances,
                        "lines": v.lines, "primary": v.primary,
                        "at": v.at} for v in result.violations],
        "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail}
                   for c in result.checks],
        "diff": result.diff(),
    }


def format_trace(result: PathResult, index: int) -> str:
    traced = trace_segment(result, index)
    seg = traced["segment"]
    loop = traced["loop"]
    lines = [f"路径段 {index}: {G.fmt_pt(seg.a)}->{G.fmt_pt(seg.b)}，"
             f"长 {G.fnum(seg.length)} mm",
             f"所属环 {loop.index}（{'外环' if loop.orientation == 'outer' else '孔环'}），"
             f"链 {seg.chain}",
             "源边贡献："]
    for row in traced["sources"]:
        lines.append(f"  · {row['kind']} {row['instance']}.{row['side']} "
                     f"（形状 {row['shape']}，声明行 {row['line']}）")
        if row["label"]:
            lines.append(f"      保留标记 {row['label']}")
        lines.append(f"      含义：{row['meaning']}")
    if not traced["sources"]:
        lines.append("  （无来源：该段不由任何已声明源边覆盖）")
    lines.append("位置关系：")
    lines += [f"  · {note}" for note in traced["notes"]]
    return "\n".join(lines)


def format_point(compiled: CompiledSheet, x: float, y: float) -> str:
    info = _describe_point(compiled, x, y)
    names = {"interior": "材料内部", "edge": "材料边界上", "vertex": "轮廓顶点",
             "outside": "材料之外"}
    lines = [f"点 {G.fmt_pt((x, y))}：{names.get(info['location'], info['location'])}"]
    comp = info["component"]
    if comp is None:
        lines.append("  不属于任何连通区域")
    else:
        lines.append(f"  位于连通区域 {comp}")
    if info["pieces"]:
        lines.append("  经过该点的边界段：")
        for bp in info["pieces"]:
            lines.append(f"    {G.fmt_pt(bp.a)}->{G.fmt_pt(bp.b)} 来源 {_tag_short(bp.tags)}")
    else:
        lines.append("  没有边界段经过该点")
    if info["labels"]:
        lines.append("  该点落在保留边内：")
        for ls in info["labels"]:
            lines.append(f"    {ls.describe()}")
    return "\n".join(lines)


def format_diagnostics(diagnostics: list[Diagnostic], name: str = "") -> str:
    return "\n".join(d.render(name) for d in diagnostics)


def trial_json(result: PathResult) -> dict:
    return _trial_summary(result)
