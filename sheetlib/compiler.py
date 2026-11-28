"""编译：把声明式纸样解析成精确的边界片段、标签、拓扑结论与诊断。

编译分三层：

1. 实例化：每个 shape / place 在给定参数下展开为一组矩形原子。
2. 布尔：布局表达式在矩形网格上逐格求值，结果仍然精确。
3. 边界归属：把最终边界按源边端点、标签端点切开，每一小段都保留
   「来自哪个实例的哪条边、方向是否一致、是否由差集切出」这类证据。

拓扑分析在参数域上采样：先由所有坐标的线性表达式求出临界点（两条边对齐、
相切、穿过的尺寸），再分别检查临界点本身与相邻开区域。于是可以区分
「参数域内恒成立」与「只在某组尺寸发生的退化」，并把每个结论指回声明行。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import geometry as G
from .errors import Diagnostic, SheetError
from .language import (_coord_exprs_local, Expr, InstanceDecl, Sheet, ShapeDecl,
                       all_instances, parse_source, resolve_instance)

Point = G.Point
Seg = G.Seg
TOL = 1e-7


# --------------------------------------------------------------------------- layout tree

@dataclass
class Node:
    kind: str                   # "inst" | "op"
    name: str = ""
    op: str = ""
    left: "Node | None" = None
    right: "Node | None" = None


def build_layout_tree(sheet: Sheet, name: str, stack=()) -> Node:
    if name in stack:
        raise SheetError([Diagnostic("LAYOUT_CYCLE", f"布局 {name} 递归引用", sheet.layouts[name].line)])
    layout = sheet.layouts[name]
    node = _ref_node(sheet, layout.refs[0], stack + (name,))
    for op, ref in zip(layout.ops, layout.refs[1:]):
        node = Node("op", op=op, left=node, right=_ref_node(sheet, ref, stack + (name,)))
    return node


def _ref_node(sheet: Sheet, ref: str, stack) -> Node:
    if ref in sheet.layouts:
        return build_layout_tree(sheet, ref, stack)
    if ref in sheet.instances or ref in sheet.shapes:
        return Node("inst", name=ref)
    raise SheetError([Diagnostic("REF_UNKNOWN", f"布局引用未知名称 {ref!r}", None)])


def tree_roles(node: Node, role: str = "add", out: dict | None = None) -> dict:
    out = {} if out is None else out
    if node.kind == "inst":
        out.setdefault(node.name, set()).add(role)
        return out
    if node.op == "difference":
        tree_roles(node.left, role, out)
        tree_roles(node.right, "cut", out)
    elif node.op == "intersect":
        tree_roles(node.left, role, out)
        tree_roles(node.right, role, out)
    else:
        tree_roles(node.left, role, out)
        tree_roles(node.right, role, out)
    return out


def tree_refs(node: Node) -> list[str]:
    """按声明顺序列出实例名。"""
    if node.kind == "inst":
        return [node.name]
    return tree_refs(node.left) + tree_refs(node.right)


# --------------------------------------------------------------------------- data

@dataclass
class Tag:
    kind: str               # source / cut / reversed / keep
    instance: str
    shape: str
    side: str
    line: int
    label: str = ""
    detail: str = ""

    def describe(self) -> str:
        base = f"{self.instance}.{self.side}"
        if self.shape and self.shape != self.instance:
            base += f"（{self.shape}）"
        if self.label:
            base += f" 保留段 {self.label}"
        if self.detail:
            base += f" [{self.detail}]"
        return f"{self.kind}:{base} L{self.line}"


@dataclass
class BoundaryPiece:
    a: Point
    b: Point
    tags: list[Tag] = field(default_factory=list)

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def midpoint(self) -> Point:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)

    @property
    def seg(self) -> Seg:
        return (self.a, self.b)

    @property
    def key(self):
        return G._seg_key(self.seg)

    def has(self, kind: str) -> bool:
        return any(t.kind == kind for t in self.tags)

    @property
    def kept(self) -> bool:
        return any(t.kind == "keep" for t in self.tags)

    def sources(self) -> list[Tag]:
        return [t for t in self.tags if t.kind in ("source", "cut")]


@dataclass
class LabelState:
    name: str
    instance: str
    shape: str
    side: str
    a: Point
    b: Point
    line: int
    status: str
    covered: float
    total: float
    fragment_keys: list = field(default_factory=list)
    crossed_by: list = field(default_factory=list)

    @property
    def retained(self) -> bool:
        return self.status == "on-boundary"

    def describe(self) -> str:
        return (f"{self.instance}.{self.side} {G.fmt_pt(self.a)}->{G.fmt_pt(self.b)} "
                f"{self.status} 覆盖 {G.fnum(self.covered)}/{G.fnum(self.total)} mm")


@dataclass
class TopologyReport:
    mode: str
    invariants: list[str] = field(default_factory=list)
    degeneracies: list[dict] = field(default_factory=list)
    regions: list[dict] = field(default_factory=list)
    uncertainties: list[dict] = field(default_factory=list)
    sensitivity: list[dict] = field(default_factory=list)
    sample_count: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class CompiledSheet:
    sheet: Sheet
    source_name: str
    layout_name: str
    env: dict
    tol: float
    snap: float
    instances: dict[str, object]
    roles: dict[str, set]
    cells: list[G.Rect]
    components: list[G.Component]
    boundary: list[BoundaryPiece]
    labels: list[LabelState]
    diagnostics: list[Diagnostic]
    topology: TopologyReport
    tree: Node
    differences: list[str] = field(default_factory=list)
    touch_groups: list[list[Point]] = field(default_factory=list)

    # -- convenience -------------------------------------------------------
    @property
    def area(self) -> float:
        return sum(c.area for c in self.cells)

    def component_count(self) -> int:
        return len(self.components)

    def bbox(self):
        return G.bbox(self.cells)

    def contact_points(self) -> list[Point]:
        """所有被容差合并的点接触位置。"""
        return [p for group in self.touch_groups for p in group]

    def pieces_at(self, p: Point, eps: float = 1e-6) -> list[BoundaryPiece]:
        return [bp for bp in self.boundary
                if G.point_on_seg(p, bp.a, bp.b, eps) or math.dist(p, bp.a) <= eps
                or math.dist(p, bp.b) <= eps]

    def label_by_name(self, side: str, layout_only: bool = True) -> list[LabelState]:
        return [ls for ls in self.labels if ls.side == side]

    def loop_count(self) -> int:
        # 精确拓扑：端点是否重合由几何决定，不受吸附容差影响。
        return loop_count(self.boundary, 0.0)

    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]

    def summary(self) -> str:
        return (f"面积 {G.fnum(self.area)} mm²，{len(self.components)} 个连通区域，"
                f"{self.loop_count()} 个闭合环，{len(self.boundary)} 段边界")


def _piece_key(bp: BoundaryPiece):
    return (round(bp.a[0], 9), round(bp.a[1], 9), round(bp.b[0], 9), round(bp.b[1], 9))


# --------------------------------------------------------------------------- boundary extraction

def split_boundary_segments(boundary: list[Seg], extra: list[Seg]) -> list[Seg]:
    """按同一直线上的端点（来自标签、源边）切分边界段。"""
    lines: dict[tuple, set[float]] = {}
    for a, b in boundary + extra:
        if G.is_horiz((a, b)):
            key = ("H", G._r(a[1]))
            lines.setdefault(key, set()).update((G._r(a[0]), G._r(b[0])))
        elif G.is_vert((a, b)):
            key = ("V", G._r(a[0]))
            lines.setdefault(key, set()).update((G._r(a[1]), G._r(b[1])))
    out: list[Seg] = []
    for seg in boundary:
        a, b = seg
        if G.is_horiz(seg):
            lo, hi = sorted((a[0], b[0]))
            cuts = sorted(x for x in lines.get(("H", G._r(a[1])), set())
                          if lo - 1e-9 <= x <= hi + 1e-9)
            pieces = _ordered_subsegments(cuts, a, b)
            for u, v in pieces:
                out.append(((u, a[1]), (v, a[1])))
        elif G.is_vert(seg):
            lo, hi = sorted((a[1], b[1]))
            cuts = sorted(y for y in lines.get(("V", G._r(a[0])), set())
                          if lo - 1e-9 <= y <= hi + 1e-9)
            pieces = _ordered_subsegments(cuts, a, b)
            for u, v in pieces:
                out.append(((a[0], u), (a[0], v)))
        else:
            out.append(seg)
    return out


def _ordered_subsegments(cuts: list[float], a: Point, b: Point):
    """按 a→b 的行进方向给出子段（保持边界定向）。"""
    forward = (b[0] > a[0]) or (b[1] > a[1])
    for u, v in zip(cuts, cuts[1:]):
        if v - u <= 1e-9:
            continue
        yield (u, v) if forward else (v, u)


def merge_directed(segments: list[Seg]) -> list[Seg]:
    """合并首尾相接、方向相同的共线边界段。按直线与方向分组，再合并区间。"""
    groups: dict[tuple, list[tuple[float, float, Seg]]] = {}
    rest: list[Seg] = []
    for seg in segments:
        a, b = seg
        if G.is_horiz(seg) and abs(a[1] - b[1]) < 1e-12:
            sign = 1 if b[0] > a[0] else -1
            lo, hi = sorted((a[0], b[0]))
            groups.setdefault(("H", round(a[1], 9), sign), []).append((lo, hi, seg))
        elif G.is_vert(seg) and abs(a[0] - b[0]) < 1e-12:
            sign = 1 if b[1] > a[1] else -1
            lo, hi = sorted((a[1], b[1]))
            groups.setdefault(("V", round(a[0], 9), sign), []).append((lo, hi, seg))
        else:
            rest.append(seg)
    out: list[Seg] = []
    for (axis, fixed, sign), items in groups.items():
        items.sort()
        cur_lo, cur_hi, _ = items[0]
        for lo, hi, _ in items[1:]:
            if lo <= cur_hi + 1e-9:
                cur_hi = max(cur_hi, hi)
            else:
                out.append(_make(axis, fixed, cur_lo, cur_hi, sign))
                cur_lo, cur_hi = lo, hi
        out.append(_make(axis, fixed, cur_lo, cur_hi, sign))
    return out + rest


def _make(axis, fixed, lo, hi, sign) -> Seg:
    if axis == "H":
        p, q = (lo, fixed), (hi, fixed)
    else:
        p, q = (fixed, lo), (fixed, hi)
    return (p, q) if sign > 0 else (q, p)


def _tag_pieces(sheet: Sheet, layout_name: str, pieces: list[Seg],
                instances: dict, roles: dict[str, set], labels_by_inst: dict) -> list[BoundaryPiece]:
    out: list[BoundaryPiece] = []
    for a, b in pieces:
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        tags: list[Tag] = []
        for iname, inst in instances.items():
            inst_roles = roles.get(iname, {"add"})
            for se in inst.source_edges:
                if not G.point_on_seg(mid, se.a, se.b, 1e-7):
                    continue
                if not G.is_collinear((a, b), (se.a, se.b), 1e-7):
                    continue
                same = G.same_orientation((a, b), (se.a, se.b))
                if "cut" in inst_roles:
                    kind = "cut" if not same else "cut-same"
                else:
                    kind = "source" if same else "reversed"
                if kind == "reversed" and "cut" not in inst_roles:
                    # 方向相反的重合：通常意味着该段在并集里被抵消；仅在可见时才记录
                    pass
                tags.append(Tag(kind, iname, inst.shape, se.side, se.line))
            for lab in labels_by_inst.get(iname, []):
                if not G.point_on_seg(mid, lab.a, lab.b, 1e-7):
                    continue
                if not G.is_collinear((a, b), (lab.a, lab.b), 1e-7):
                    continue
                if not G.same_orientation((a, b), (lab.a, lab.b)):
                    continue
                tags.append(Tag("keep", iname, inst.shape, lab.side, lab.line,
                                label=f"{iname}.{lab.side}"))
        # 去重
        uniq = []
        seen = set()
        for t in tags:
            sig = (t.kind, t.instance, t.side, t.line, t.label)
            if sig in seen:
                continue
            seen.add(sig)
            uniq.append(t)
        out.append(BoundaryPiece(a, b, uniq))
    return out


def _label_states(label_decls: list, instances: dict, roles: dict, pieces: list[BoundaryPiece],
                  snap: float) -> list[LabelState]:
    states: list[LabelState] = []
    for iname, inst in instances.items():
        for lab in inst.labels:
            total = math.dist(lab.a, lab.b)
            covered = 0.0
            frags = []
            for bp in pieces:
                clip = _collinear_overlap_len(bp.seg, (lab.a, lab.b))
                if clip is not None and clip > 1e-9:
                    covered += clip
                    frags.append(bp.key)
            crossed = _crossed_by_boundary((lab.a, lab.b), pieces)
            if total <= 1e-9:
                status = "empty"
            elif abs(covered - total) <= max(1e-6, snap * 0.5):
                status = "on-boundary"
            elif covered <= 1e-9:
                status = "not-on-boundary"
            else:
                status = "partially-on-boundary"
            if crossed:
                status = "crossed-by-cut" if status != "on-boundary" else status
            states.append(LabelState(f"{iname}.{lab.side}", iname, inst.shape, lab.side,
                                     lab.a, lab.b, lab.line, status, covered, total,
                                     frags, crossed))
    return states


def _collinear_overlap_len(s1: Seg, s2: Seg) -> float | None:
    if G.is_horiz(s1) and G.is_horiz(s2):
        if abs(s1[0][1] - s2[0][1]) > 1e-7:
            return None
        lo = max(min(s1[0][0], s1[1][0]), min(s2[0][0], s2[1][0]))
        hi = min(max(s1[0][0], s1[1][0]), max(s2[0][0], s2[1][0]))
        return max(0.0, hi - lo)
    if G.is_vert(s1) and G.is_vert(s2):
        if abs(s1[0][0] - s2[0][0]) > 1e-7:
            return None
        lo = max(min(s1[0][1], s1[1][1]), min(s2[0][1], s2[1][1]))
        hi = min(max(s1[0][1], s1[1][1]), max(s2[0][1], s2[1][1]))
        return max(0.0, hi - lo)
    return None


def _crossed_by_boundary(label: Seg, pieces: list[BoundaryPiece]) -> list[str]:
    out = []
    for bp in pieces:
        if G.is_collinear(label, bp.seg, 1e-7):
            continue
        if G.seg_relation(label, bp.seg, 1e-7) == "cross":
            out.append(f"{G.fmt_pt(bp.a)}->{G.fmt_pt(bp.b)}")
    return out


def loop_count(pieces: list[BoundaryPiece], snap: float = 0.0) -> int:
    """E - V + C（把边界段当成图），即独立闭合环数。

    默认按精确端点；snap 仅供诊断时研究「若把相近端点视为重合」会怎样。
    """
    verts: list[Point] = []
    edges = []
    tol = max(1e-7, snap)

    def vid(p: Point):
        for i, q in enumerate(verts):
            if math.dist(p, q) <= tol:
                return i
        verts.append(p)
        return len(verts) - 1

    for bp in pieces:
        edges.append((vid(bp.a), vid(bp.b)))
    if not edges:
        return 0
    parent = list(range(len(verts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
    comps = len({find(i) for i in range(len(verts))})
    return len(edges) - len(verts) + comps


# --------------------------------------------------------------------------- compile

def compile_source(text: str = "", *, name: str = "<源>", sheet: Sheet | None = None,
                   params: dict | None = None, layout: str | None = None,
                   snap: float = 0.05, tol: float = TOL,
                   analyze: bool = True, auto_layout: bool = True) -> CompiledSheet:
    """编译纸样。params 省略时取每个参数范围的下界（可通过 CLI --set 覆盖）。"""
    if sheet is None:
        if not text:
            raise ValueError("需要源码文本或已解析的 Sheet")
        sheet = parse_source(text, name)
    diagnostics: list[Diagnostic] = []
    env = sheet.parse_env(params)
    layout_name = layout or (list(sheet.layouts)[-1] if auto_layout and sheet.layouts else None)
    if layout_name is None and auto_layout and sheet.layouts:
        layout_name = list(sheet.layouts)[-1]
    if layout_name is None:
        additional = [d for d in _validate_only(sheet, env)]
        raise SheetError(additional or [Diagnostic("NO_LAYOUT", "没有可编译的 layout", None)])
    if layout_name not in sheet.layouts:
        raise SheetError([Diagnostic("LAYOUT_UNKNOWN", f"未声明布局 {layout_name!r}", None)])

    tree = build_layout_tree(sheet, layout_name)
    names = list(dict.fromkeys(tree_refs(tree)))
    roles = tree_roles(tree)
    insts = all_instances(sheet)
    resolved = {}
    for iname in names:
        if iname not in insts:
            diagnostics.append(Diagnostic("SHAPE_UNKNOWN", f"布局引用了未声明实例 {iname!r}", None))
            continue
        try:
            resolved[iname] = resolve_instance(sheet, insts[iname], env)
        except SheetError as exc:
            diagnostics.extend(exc.diagnostics)

    errors = [d for d in diagnostics if d.severity == "error"]
    if errors:
        raise SheetError(diagnostics)

    cells = _layout_cells(resolved, tree, tol)
    # 连通性只按「共享一条正长度边」判定；容差不参与，绝不把点接触吸成一块。
    comps = G.components(cells, snap=0.0)
    raw = G.perimeter_directed(cells)
    merged = merge_directed(raw)
    extras: list[Seg] = []
    labels_by_inst: dict[str, list] = {}
    for iname, inst in resolved.items():
        for se in inst.source_edges:
            extras.append((se.a, se.b))
        for lab in inst.labels:
            extras.append((lab.a, lab.b))
            labels_by_inst.setdefault(iname, []).append(lab)
    split = split_boundary_segments(merged, extras)
    pieces = _tag_pieces(sheet, layout_name, split, resolved, roles, labels_by_inst)
    labels = _label_states([], resolved, roles, pieces, snap)
    # 容差只影响「点接触是否算连通」。这里明确标出接触点：精确几何仍保持
    # 它们的坐标，连通区域数按共享边判定；是否允许路径从接触点跨过由目标决定，
    # 不会把两个区域直接吸成一个。
    touch_groups = tolerance_groups(comps, snap)
    for group in touch_groups:
        diagnostics.append(Diagnostic(
            "POINT_CONTACT",
            "两个部分仅在点处相接；精确几何里仍是分开的区域",
            None, severity="note",
            detail={"points": "；".join(G.fmt_pt(p) for p in group),
                    "snap": G.fnum(snap)}))
        if _cross_axis_zones(group):
            diagnostics.append(Diagnostic(
                "TOLERANCE_AXIS",
                "接触点在横纵两个方向都有窄缝；只靠容差吸附无法确认应算同一区域，"
                "预览保留精确坐标，不合并面积",
                None, severity="warning",
                detail={"points": "；".join(G.fmt_pt(p) for p in group)}))

    differences = _differences(resolved, roles, pieces, labels)

    topology = TopologyReport(mode="none")
    if analyze:
        topology = analyze_topology(sheet, layout_name, params, tol=tol, snap=snap)

    diagnostics += _uncertainty_diagnostics(pieces, resolved, snap)

    return CompiledSheet(sheet, name, layout_name, env, tol, snap, resolved, roles,
                         cells, comps, pieces, labels, diagnostics, topology, tree,
                         differences, touch_groups)


# --------------------------------------------------------------------------- tolerance contacts

def tolerance_groups(comps: list[G.Component], snap: float) -> list[list[Point]]:
    """找出「没有被共享边连通、但角点间距 <= snap」的接触点。

    这些点按容差视为连通，但几何上仍各自独立；预览保留精确坐标，
    只在报告里说明它们是被容差连起来的。
    """
    if snap <= 1e-12 or len(comps) < 2:
        return []
    groups: list[list[Point]] = []
    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            for point in _component_touch_points(comps[i], comps[j], snap):
                placed = False
                for g in groups:
                    if any(math.dist(point, q) <= snap for q in g):
                        g.append(point)
                        placed = True
                        break
                if not placed:
                    groups.append([point])
    return groups


def _component_touch_points(a: G.Component, b: G.Component, snap: float) -> list[Point]:
    out = []
    for ra in a.cells:
        for rb in b.cells:
            gap_x = max(ra.x0, rb.x0) - min(ra.x1, rb.x1)
            gap_y = max(ra.y0, rb.y0) - min(ra.y1, rb.y1)
            if gap_x > snap + 1e-9 or gap_y > snap + 1e-9:
                continue
            for p in ra.corners():
                for q in rb.corners():
                    if math.dist(p, q) <= snap + 1e-9:
                        out.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))
    return out


def _cross_axis_zones(group: list[Point]) -> list[Point]:
    """接触点是否同时分布在横纵两个方向（对角线式接触）。"""
    if len(group) < 2:
        return []
    xs = sorted({round(p[0], 9) for p in group})
    ys = sorted({round(p[1], 9) for p in group})
    return group if len(xs) >= 2 and len(ys) >= 2 else []


def _layout_cells(resolved: dict, tree: Node, tol: float) -> list[G.Rect]:
    all_rects = [r for inst in resolved.values() for r in inst.rects]
    xs, ys = G.cell_axis_breaks(all_rects)
    if len(xs) < 2 or len(ys) < 2:
        return []
    cache: dict[str, list[G.Rect]] = {k: v.rects for k, v in resolved.items()}

    def inside(name: str, p: Point) -> bool:
        for r in cache[name]:
            if r.contains_pt(p, 1e-9):
                return True
        return False

    def ev(node: Node, p: Point) -> bool:
        if node.kind == "inst":
            return inside(node.name, p)
        a = ev(node.left, p)
        if node.op == "union":
            return a or ev(node.right, p)
        if node.op == "intersect":
            return a and ev(node.right, p)
        if node.op == "difference":
            return a and not ev(node.right, p)
        raise ValueError(node.op)

    out = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
            if x1 - x0 <= 1e-9 or y1 - y0 <= 1e-9:
                continue
            if ev(tree, ((x0 + x1) / 2, (y0 + y1) / 2)):
                out.append(G.Rect(x0, y0, x1, y1))
    return out


def _validate_only(sheet: Sheet, env) -> list[Diagnostic]:
    out = []
    for decl in all_instances(sheet).values():
        try:
            resolve_instance(sheet, decl, env)
        except SheetError as exc:
            out.extend(exc.diagnostics)
    if not sheet.layouts:
        out.append(Diagnostic("NO_LAYOUT", "没有 layout 声明", None))
    return out


def _differences(resolved, roles, pieces, labels) -> list[str]:
    lines = []
    by_kind: dict[str, list[Tag]] = {}
    for bp in pieces:
        for t in bp.tags:
            by_kind.setdefault(t.kind, []).append(t)
    source_edges = sum(len(inst.source_edges) for inst in resolved.values())
    cut_edges = sum(1 for bp in pieces if bp.has("cut"))
    lines.append(f"源边界 {source_edges} 条；整理的纸样含 {len(pieces)} 段可见边界，"
                 f"其中 {cut_edges} 段由差集切出。")
    lost = [ls for ls in labels if not ls.retained]
    for ls in lost:
        lines.append(f"保留边 {ls.instance}.{ls.side} 未完整落在边界上（{ls.status}）。")
    for name, inst in resolved.items():
        if "cut" in roles.get(name, set()):
            lines.append(f"{name} 在差集中被移除，其轮廓只在切口处留下反向重合。")
    return lines


# --------------------------------------------------------------------------- geometry helpers for analysis

def _instance_cells_by_inst(resolved) -> dict[str, list[G.Rect]]:
    return {k: v.rects for k, v in resolved.items()}


def pair_relation(ra: list[G.Rect], rb: list[G.Rect], tol: float = TOL) -> tuple[str, dict]:
    inter = G.rasterize_groups([ra, rb], ["intersect"])
    overlap = sum(c.area for c in inter)
    cls = G.classify_overlaps(ra, rb)
    shared_len = 0.0
    reversed_len = 0.0
    seen = set()
    for same_dir, pairs in ((True, cls["same_direction"] + cls["shared"]),
                            (False, cls["reversed"])):
        for ea, eb in pairs:
            key = (G._seg_key(ea), G._seg_key(eb))
            if key in seen:
                continue
            seen.add(key)
            length = _collinear_overlap_len(ea, eb)
            if length is None or length <= tol:
                continue
            if same_dir:
                shared_len += length
            else:
                reversed_len += length
    touches = set()
    for ea, eb in cls["touch_points"]:
        for p in (ea[0], ea[1]):
            if G.point_on_seg(p, eb[0], eb[1], 1e-7):
                touches.add((round(p[0], 7), round(p[1], 7)))
    area_a = sum(c.area for c in ra)
    area_b = sum(c.area for c in rb)
    detail = {"overlap_area": overlap, "shared_len": shared_len,
              "reversed_len": reversed_len, "touch_points": sorted(touches)}
    if overlap > tol:
        if abs(overlap - area_a) <= 1e-6:
            return "contained", detail
        if abs(overlap - area_b) <= 1e-6:
            return "contains", detail
        return "overlap", detail
    if shared_len > tol:
        return "share-edge", detail
    if reversed_len > tol:
        return "reversed-edge", detail
    if touches:
        return "point-contact", detail
    return "disjoint", detail


def _label_state_key(ls: LabelState) -> str:
    return f"{ls.instance}.{ls.side}"


def snapshot(sheet: Sheet, layout_name: str, env: dict, tol: float = TOL,
             snap: float = 0.0) -> dict:
    """在给定参数下取拓扑快照。返回特征与诊断；不生成路径。

    snap 与编译时一致：容差只影响点接触是否算连通。
    """
    try:
        tree = build_layout_tree(sheet, layout_name)
        names = list(dict.fromkeys(tree_refs(tree)))
        insts = all_instances(sheet)
        resolved = {}
        diags = []
        for iname in names:
            try:
                resolved[iname] = resolve_instance(sheet, insts[iname], env)
            except SheetError as exc:
                diags.extend(exc.diagnostics)
        if diags:
            return {"ok": False, "diagnostics": diags, "features": None, "env": dict(env)}
        cells = _layout_cells(resolved, tree, tol)
        comps = G.components(cells, snap=0.0)
        pieces = _make_pieces(sheet, layout_name, resolved, tree)
        labels = _label_states([], resolved, tree_roles(tree), pieces, 0.0)
        pairs = {}
        names2 = list(resolved)
        for i in range(len(names2)):
            for j in range(i + 1, len(names2)):
                rel, det = pair_relation(resolved[names2[i]].rects, resolved[names2[j]].rects, tol)
                if rel != "disjoint":
                    pairs[(names2[i], names2[j])] = (rel, det)
        features = {
            "area": round(sum(c.area for c in cells), 6),
            "components": len(comps),
            "loops": loop_count(pieces, 0.0),
            "pairs": {k: v[0] for k, v in pairs.items()},
            "pair_detail": pairs,
            "labels": {_label_state_key(ls): ls.status for ls in labels},
            "boundary": len(pieces),
        }
        return {"ok": True, "features": features, "pieces": pieces, "labels": labels,
                "resolved": resolved, "cells": cells, "env": dict(env)}
    except SheetError as exc:
        return {"ok": False, "diagnostics": exc.diagnostics, "features": None, "env": dict(env)}


def _make_pieces(sheet, layout_name, resolved, tree) -> list[BoundaryPiece]:
    cells = _layout_cells(resolved, tree, TOL)
    raw = merge_directed(G.perimeter_directed(cells))
    extras = []
    labels_by_inst = {}
    for iname, inst in resolved.items():
        for se in inst.source_edges:
            extras.append((se.a, se.b))
        for lab in inst.labels:
            extras.append((lab.a, lab.b))
            labels_by_inst.setdefault(iname, []).append(lab)
    split = split_boundary_segments(raw, extras)
    return _tag_pieces(sheet, layout_name, split, resolved, tree_roles(tree), labels_by_inst)


# --------------------------------------------------------------------------- symbolic sampling

def _linear(expr: Expr):
    try:
        return expr.linear()
    except Exception:
        return None


def _coord_exprs(shape: ShapeDecl, inst: InstanceDecl):
    return _coord_exprs_local(shape, inst)


def _collect_forms(sheet: Sheet, layout_name: str) -> list[dict]:
    """收集所有坐标与标签端点的线性表达式。"""
    tree = build_layout_tree(sheet, layout_name)
    names = list(dict.fromkeys(tree_refs(tree)))
    insts = all_instances(sheet)
    forms = []

    def add_form(label, expr, line, iname):
        lin = _linear(expr)
        if lin is not None:
            forms.append({"name": label, "coeff": lin[0], "const": lin[1],
                          "line": line, "instance": iname})

    for iname in names:
        inst = insts.get(iname)
        if inst is None:
            continue
        shape = sheet.shapes.get(inst.shape)
        if shape is None:
            continue
        points = _coord_exprs_local(shape, inst)
        if points is None:
            continue
        for label, px, py in points:
            add_form(f"{iname}.{label}.x", px, shape.line, iname)
            add_form(f"{iname}.{label}.y", py, shape.line, iname)
        for keep in shape.keeps:
            for which, ex in (("lo", keep.lo), ("hi", keep.hi)):
                add_form(f"{iname}.label.{keep.side}.{which}", ex, keep.line, iname)
    # 只比较「可能落在同一水平线 / 竖直线」的表达式：x 与 x、y 与 y。
    # 同时丢掉同一个表达式的自比较，结论里不会出现 v1.x 与 v1.x 对齐这种噪音。
    uniq = {}
    for f in forms:
        key = (tuple(sorted(f["coeff"].items())), round(f["const"], 12), f["name"][-1])
        uniq.setdefault(key, f)
    return list(uniq.values())


def _solve_breakpoints(forms: list[dict], param: str) -> list[tuple[float, list[dict]]]:
    """一维：所有 f_i - f_j = 0 的解；只比较同一坐标轴内的表达式。"""
    out = {}
    for i in range(len(forms)):
        for j in range(i + 1, len(forms)):
            fa, fb = forms[i], forms[j]
            if fa["name"][-1] != fb["name"][-1]:
                continue
            ca = fa["coeff"].get(param, 0.0)
            cb = fb["coeff"].get(param, 0.0)
            ka, kb = fa["const"], fb["const"]
            denom = ca - cb
            if abs(denom) < 1e-15:
                continue
            val = (kb - ka) / denom
            key = round(val, 12)
            out.setdefault(key, []).append({
                "a": fa["name"], "b": fb["name"],
                "lines": sorted({fa["line"], fb["line"]}),
                "value": val,
            })
    return sorted(out.items())


def parameter_samples(sheet: Sheet, layout_name: str) -> tuple[list[dict], list[dict], str]:
    """返回 (样本列表, 临界方程列表, 模式)。

    样本带 `critical` 布尔：表示它恰好落在某个临界尺寸上。
    """
    params = list(sheet.params)
    forms = _collect_forms(sheet, layout_name)
    if not params:
        return [{"env": {}, "critical": False, "active": []}], [], "exhaustive"
    mode = "exhaustive" if len(params) <= 2 else "sampled"
    bounds = {p: (sheet.params[p].lo, sheet.params[p].hi) for p in params}
    breakpoints: dict[str, list[tuple[float, list[dict]]]] = {}
    for p in params:
        breakpoints[p] = [(v, info) for v, info in _solve_breakpoints(forms, p)
                          if bounds[p][0] - 1e-12 <= v <= bounds[p][1] + 1e-12]
    critical_info: list[dict] = []
    samples: list[dict] = []
    seen = set()

    def add(env, critical, active):
        key = tuple(round(env[p], 12) for p in params)
        if key in seen:
            return
        seen.add(key)
        samples.append({"env": dict(env), "critical": critical, "active": list(active)})

    if len(params) == 1:
        p = params[0]
        lo, hi = bounds[p]
        pts = [lo] + [v for v, _ in breakpoints[p]] + [hi]
        for v, info in breakpoints[p]:
            critical_info.extend(info)
        pts_sorted = sorted(set(round(v, 12) for v in pts))
        for v in pts_sorted:
            active = [x for bp, info in breakpoints[p] if abs(bp - v) <= 1e-12 for x in info]
            add({p: v}, bool(active), active)
        # 开区域中点与临界点邻域
        for a, b in zip(pts_sorted, pts_sorted[1:]):
            if b - a > 1e-12:
                add({p: (a + b) / 2}, False, [])
                delta = min((b - a) / 4, 1e-3 * (hi - lo) + 1e-9)
                for v in (a + delta, b - delta):
                    if lo - 1e-12 <= v <= hi + 1e-12:
                        add({p: v}, False, [])
        for v, info in breakpoints[p]:
            if lo + 1e-12 < v < hi - 1e-12:
                span = max(1e-6, 1e-4 * (hi - lo))
                for eps in (-span, span):
                    if lo <= v + eps <= hi:
                        add({p: v + eps}, False, [])
    elif len(params) == 2:
        p, q = params
        (plo, phi), (qlo, qhi) = bounds[p], bounds[q]
        crit_p: dict[float, list[dict]] = {}
        crit_q: dict[float, list[dict]] = {}
        for v, info in breakpoints[p]:
            crit_p.setdefault(round(v, 12), []).extend(info)
        for v, info in breakpoints[q]:
            crit_q.setdefault(round(v, 12), []).extend(info)
        # 参数域的角点与网格
        for i in range(5):
            for j in range(5):
                px = plo + (phi - plo) * i / 4
                qy = qlo + (qhi - qlo) * j / 4
                active = []
                key_p = round(px, 12)
                key_q = round(qy, 12)
                if key_p in crit_p:
                    active.extend(crit_p[key_p])
                if key_q in crit_q:
                    active.extend(crit_q[key_q])
                add({p: px, q: qy}, bool(active), active)
        # 每条临界线上的若干点（另一点取非网格值，避免碰撞）
        for v, info in breakpoints[p]:
            for frac in (0.13, 0.37, 0.61, 0.89):
                qy = qlo + (qhi - qlo) * frac
                add({p: v, q: qy}, True, info)
        for v, info in breakpoints[q]:
            for frac in (0.13, 0.37, 0.61, 0.89):
                px = plo + (phi - plo) * frac
                add({p: px, q: v}, True, info)
        critical_info.extend(item for _, items in breakpoints[p] for item in items)
        critical_info.extend(item for _, items in breakpoints[q] for item in items)
    else:
        # 三个以上参数：规则网格 + 说明
        grid = [sheet.params[p] for p in params]
        def rec(idx, env):
            if idx == len(params):
                add(dict(env), False, [])
                return
            prm = grid[idx]
            for frac in (0.0, 0.5, 1.0):
                env[prm.name] = prm.lo + (prm.hi - prm.lo) * frac
                rec(idx + 1, env)
        rec(0, {})
    # 去重临界信息
    uniq = []
    seen_info = set()
    for item in critical_info:
        key = (item["a"], item["b"], tuple(item["lines"]))
        if key in seen_info:
            continue
        seen_info.add(key)
        uniq.append(item)
    return samples, uniq, mode


def analyze_topology(sheet: Sheet, layout_name: str, overrides: dict | None = None,
                     tol: float = TOL, snap: float = 0.05) -> TopologyReport:
    samples, critical_info, mode = parameter_samples(sheet, layout_name)
    if overrides:
        # 用户给定的具体值也纳入；若它正好是临界样本，保留其 critical 标记，
        # 否则会把「只在某组尺寸发生的退化」错当成开区域结论。
        base = sheet.parse_env(overrides)
        key = tuple(round(base[p], 12) for p in sheet.params)
        existing = [s for s in samples
                    if tuple(round(s["env"][p], 12) for p in sheet.params) == key]
        if not existing:
            samples = samples + [{"env": base, "critical": False, "active": []}]
    snapshots = []
    for s in samples:
        snap_shot = snapshot(sheet, layout_name, s["env"], tol, snap)
        snapshots.append((s, snap_shot))

    report = TopologyReport(mode=mode, sample_count=len(snapshots))
    if mode != "exhaustive":
        report.notes.append("参数多于两个，分析使用规则网格采样；临界结论可能不完整。")

    ok_shots = [(s, sh) for s, sh in snapshots if sh["ok"]]
    bad_shots = [(s, sh) for s, sh in snapshots if not sh["ok"]]
    for s, sh in bad_shots:
        for d in sh["diagnostics"]:
            if d.severity != "error":
                continue
            report.degeneracies.append({
                "kind": "无效形状",
                "at": _env_text(s["env"]),
                "detail": d.message,
                "lines": [d.line],
            })

    if not ok_shots:
        return report

    def feature_values(key):
        grouped: dict = {}
        for s, sh in ok_shots:
            v = sh["features"].get(key)
            h = _hashable(v)
            grouped.setdefault(h, [v, []])[1].append(s)
        return {v: ss for v, ss in grouped.values()}

    def line_refs_for_pair(pair):
        lines = set()
        for iname in pair:
            shape = sheet.shapes.get(all_instances(sheet)[iname].shape)
            if shape:
                lines.add(shape.line)
        return sorted(lines)

    def active_lines(ss):
        lines = set()
        for s in ss:
            for item in s["active"]:
                lines.update(item["lines"])
        return sorted(lines)

    def classify(vals, label_fn, pair_lines=None, pair_names_ctx=None):
        """把「一个特征的不同取值」分成：恒成立、开区域、临界退化。

        - 所有样本（含临界）取值相同：参数域内恒成立。
        - 开区域样本出现多个取值：参数域被临界尺寸分成多个区域，分别列出。
        - 只在临界样本上出现的取值：该组尺寸才发生的退化。
        """
        if len(vals) == 1:
            report.invariants.append(label_fn(next(iter(vals))))
            return
        open_vals = {v for v, ss in vals.items() if any(not s["critical"] for s in ss)}
        if len(open_vals) >= 1:
            # 开区域里同一取值可能出现在被临界线隔开的不同一侧；
            # 按「该取值在哪些样本上出现」给出代表点即可。
            for v in sorted(open_vals, key=str):
                ss = [s for s in vals[v] if not s["critical"]]
                if not ss:
                    continue
                at = _env_text(ss[0]["env"]) if ss[0]["env"] else "（无参数）"
                lines = active_lines(ss) or list(pair_lines or [])
                report.regions.append({
                    "kind": label_fn(v),
                    "at": at,
                    "detail": ("该取值出现在参数域的开区域" if len(open_vals) == 1
                               else "该取值出现在参数域的某个开区域"),
                    "lines": lines,
                })
        for v in sorted(vals, key=str):
            ss = vals[v]
            if not ss or any(not s["critical"] for s in ss):
                continue
            active = [item for s in ss for item in s["active"]]
            if pair_names_ctx:
                active = [item for item in active
                          if any(str(item.get("a", "")).startswith(name + ".")
                                 or str(item.get("b", "")).startswith(name + ".")
                                 for name in pair_names_ctx)]
            lines = sorted({ln for item in active for ln in item.get("lines", [])})
            report.degeneracies.append({
                "kind": label_fn(v),
                "at": _env_text(ss[0]["env"]),
                "detail": _describe_critical(active),
                "lines": lines or (active_lines(ss) or sorted(pair_lines or [])),
            })

    def emit_feature(key, label_fn):
        classify(feature_values(key), label_fn)

    emit_feature("components", lambda v: f"连通区域数 = {v}")
    emit_feature("loops", lambda v: f"闭合环数 = {v}")

    # 参数敏感度：沿每个参数轴，开区域样本是否给出不同特征值
    _parameter_sensitivity(report, sheet, ok_shots, layout_name, snap)

    # 每个退化 / 区域条目补上「哪个参数在什么尺寸取值」的对照，
    # 便于把不确定的位置指回实际声明。
    _annotate_parameter_values(report, sheet, ok_shots)

    # 成对关系
    pair_names = set()
    for _, sh in ok_shots:
        pair_names |= set(sh["features"]["pairs"])
    for pair in sorted(pair_names):
        def pair_val(sh, pair=pair):
            return sh["features"]["pairs"].get(pair, "disjoint")
        vals = {}
        for s, sh in ok_shots:
            vals.setdefault(pair_val(sh), []).append(s)
        classify(vals, lambda v, pair=pair: f"{pair[0]} 与 {pair[1]} {_rel_cn(v)}",
                 pair_lines=line_refs_for_pair(pair), pair_names_ctx=list(pair))

    # 标签
    label_keys = set()
    for _, sh in ok_shots:
        label_keys |= set(sh["features"]["labels"])
    for lk in sorted(label_keys):
        vals = {}
        for s, sh in ok_shots:
            vals.setdefault(sh["features"]["labels"].get(lk, "absent"), []).append(s)
        classify(vals, lambda v, lk=lk: f"保留边 {lk} {_status_cn(v)}")

    # 面积恒定也算一个结论
    areas = {sh["features"]["area"] for _, sh in ok_shots}
    if len(areas) == 1:
        report.invariants.append(f"面积恒为 {G.fnum(next(iter(areas)))} mm²")

    # 去重
    report.invariants = list(dict.fromkeys(report.invariants))
    report.degeneracies = _dedupe_entries(report.degeneracies)
    report.regions = _dedupe_entries(report.regions)
    _annotate_parameter_values(report, sheet, ok_shots)
    return report


def _hashable(v):
    if isinstance(v, dict):
        return tuple(sorted((k, _hashable(x)) for k, x in v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    return v


def _parameter_sensitivity(report: TopologyReport, sheet: Sheet, ok_shots,
                           layout_name: str, snap: float = 0.0):
    """沿每个参数轴，用临界尺寸切分参数域，报告结论发生变化的那个尺寸。

    其他参数固定在一个实际会用的取值上；每个开区间取中点测量，
    相邻区间结论不同时，把变化归到它们之间的临界尺寸（来自声明表达式）。
    """
    if not sheet.params:
        return
    names = ("components", "loops")
    labels = ("连通区域数", "闭合环数")
    for param in sheet.params:
        lo, hi = sheet.params[param].lo, sheet.params[param].hi
        others = [p for p in sheet.params if p != param]
        fixed = {p: sheet.params[p].lo for p in others}
        for s, _ in ok_shots:
            if not s["critical"] and all(p in s["env"] for p in others):
                fixed = {p: s["env"][p] for p in others}
                break
        forms = _collect_forms(sheet, layout_name)
        cuts = sorted({lo, hi} | {round(v, 9) for v, _ in _solve_breakpoints(forms, param)
                                  if lo - 1e-12 <= v <= hi + 1e-12})
        measured = []
        for a, b in zip(cuts, cuts[1:]):
            if b - a <= 1e-12:
                continue
            value = round((a + b) / 2, 9)
            env = dict(fixed)
            env[param] = value
            sh = snapshot(sheet, layout_name, env, TOL, snap)
            if sh["ok"]:
                measured.append((a, b, tuple(sh["features"][k] for k in names)))
        for (a1, b1, sig1), (a2, b2, sig2) in zip(measured, measured[1:]):
            if sig1 == sig2:
                continue
            detail = "，".join(f"{labels[k]} {sig1[k]}→{sig2[k]}"
                              for k in range(len(names)) if sig1[k] != sig2[k])
            report.sensitivity.append({
                "param": param,
                "from": b1,
                "to": a2,
                "detail": detail,
                "lines": [sheet.params[param].line],
            })


def _dedupe_entries(entries):
    out = []
    seen = set()
    for e in entries:
        key = (e["kind"], e["at"], tuple(e["lines"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(e)
    return out


def _env_text(env: dict) -> str:
    if not env:
        return "（无参数）"
    return "，".join(f"{k}={G.fnum(v)}" for k, v in env.items())


def _describe_critical(active: list[dict]) -> str:
    if not active:
        return ""
    parts = []
    seen = set()
    for item in active:
        a, b = item.get("a", ""), item.get("b", "")
        if a and b and a[-1] != b[-1]:
            # 只有 x 与 x、y 与 y 的比较才有几何意义
            continue
        if a == b:
            continue
        key = (a, b)
        if key in seen:
            continue
        seen.add(key)
        if item.get("value") is None:
            parts.append(f"{a} 与 {b} 对齐")
        else:
            parts.append(f"{a} 与 {b} 对齐（{G.fnum(item['value'])}）")
    return "；".join(parts)


_REL_CN = {
    "disjoint": "不相交",
    "point-contact": "仅点接触",
    "share-edge": "共享边",
    "reversed-edge": "同位置反向重合",
    "overlap": "部分重叠",
    "contained": "被包含",
    "contains": "包含对方",
}

_STATUS_CN = {
    "on-boundary": "完整落在边界上",
    "not-on-boundary": "不在边界上",
    "partially-on-boundary": "只有部分落在边界上",
    "crossed-by-cut": "被切口穿过",
    "empty": "长度为零",
    "absent": "不存在",
}


def _rel_cn(rel: str) -> str:
    return _REL_CN.get(rel, rel)


def _status_cn(status: str) -> str:
    return _STATUS_CN.get(status, status)


# --------------------------------------------------------------------------- uncertainty

def _uncertainty_diagnostics(pieces: list[BoundaryPiece], resolved, snap: float) -> list[Diagnostic]:
    """端点彼此接近但不完全相等的边界，用容差衔接时要明确指出来源。"""
    diags: list[Diagnostic] = []
    if snap <= 0:
        return diags
    # 只在同一线上、端点相距 <= snap 且不相等时报告
    for i, bp1 in enumerate(pieces):
        for bp2 in pieces[i + 1:]:
            for p in (bp1.a, bp1.b):
                for q in (bp2.a, bp2.b):
                    d = math.dist(p, q)
                    if 1e-9 < d <= snap:
                        lines = sorted({t.line for t in bp1.tags + bp2.tags})
                        diags.append(Diagnostic(
                            "TOLERANCE_MERGE",
                            f"路径在 {G.fmt_pt(p)} 与 {G.fmt_pt(q)} 处按容差 {G.fnum(snap)} mm 衔接；"
                            "预览仍保留精确坐标",
                            lines[0] if lines else None, severity="note",
                            detail={"distance": G.fnum(d)}))
    return diags


# --------------------------------------------------------------------------- queries

def describe_point(compiled: CompiledSheet, x: float, y: float) -> dict:
    p = (x, y)
    location = G.point_location(p, compiled.cells)
    pieces = compiled.pieces_at(p)
    labels = [ls for ls in compiled.labels
              if G.point_on_seg(p, ls.a, ls.b, 1e-6)]
    return {"point": p, "location": location,
            "pieces": pieces, "labels": labels,
            "component": _component_of(compiled, p)}


def _component_of(compiled: CompiledSheet, p: Point):
    for i, comp in enumerate(compiled.components):
        if any(c.contains_pt(p, 1e-9) for c in comp.cells):
            return i
    return None


def _annotate_parameter_values(report: TopologyReport, sheet: Sheet, ok_shots):
    """给每个条目附上实际参数取值，方便把结论对回声明。

    条目已经带 `at`（环境文本）；这里补充 `params` 字典，
    便于程序化对照，也便于换算成别的尺寸组合。
    """
    if not sheet.params:
        return
    for bucket in (report.degeneracies, report.regions):
        for item in bucket:
            at = item["at"]
            values = {}
            for part in at.replace("（无参数）", "").split("，"):
                if "=" in part:
                    k, v = part.split("=", 1)
                    try:
                        values[k.strip()] = float(v)
                    except ValueError:
                        pass
            item["params"] = values
