"""路径模拟：沿整理后的边界生成可交付的切割路径，并逐项核对限制。

模拟路径只走纸样边界，因此：

* 不会切断内部材料，先切的段不会改变后续片段与纸样的连接；
* 保留边（keep）一律不切，相当于桥接；
* 每段边界最多使用一次，共享边不会被重复经过；
* 闭合环按有向面积区分外环与孔，并抽样确认材料确实在行进方向左侧。

目标（最小线段、最大转角）可以由调用者给出；近似只允许在目标容差内移动
顶点或倒角，绝不允许吞掉保留边或合并互不连通的区域。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import geometry as G
from .compiler import CompiledSheet

Point = G.Point


@dataclass(frozen=True)
class Target:
    name: str
    snap_mm: float
    min_segment_mm: float
    max_turn_deg: float

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "Target":
        return cls(name,
                   float(data.get("snap_mm", 0.05)),
                   float(data.get("min_segment_mm", 0.0)),
                   float(data.get("max_turn_deg", 180.0)))


@dataclass
class PathSegment:
    a: Point
    b: Point
    loop: int
    chain: int
    index: int
    tags: list = field(default_factory=list)
    approximated: bool = False

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def midpoint(self) -> Point:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)

    @property
    def direction(self) -> Point:
        dx, dy = self.b[0] - self.a[0], self.b[1] - self.a[1]
        n = math.hypot(dx, dy) or 1.0
        return (dx / n, dy / n)

    def sources(self) -> list:
        return self.tags


@dataclass
class PathChain:
    loop: int
    index: int
    segments: list[PathSegment]
    closed: bool
    keep_ends: tuple = ("", "")

    @property
    def start(self) -> Point:
        return self.segments[0].a

    @property
    def end(self) -> Point:
        return self.segments[-1].b

    @property
    def length(self) -> float:
        return sum(s.length for s in self.segments)


@dataclass
class PathLoop:
    index: int
    orientation: str            # "outer" / "hole"
    signed_area: float
    material_left: bool
    pieces: list
    chains: list[PathChain] = field(default_factory=list)
    keep_length: float = 0.0

    @property
    def is_closed_cut(self) -> bool:
        return any(c.closed for c in self.chains)

    @property
    def perimeter(self) -> float:
        return sum(p.length for p in self.pieces)


@dataclass
class Violation:
    kind: str
    message: str
    at: str
    length: float = 0.0
    angle: float = 0.0
    instances: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    primary: str = ""
    detail: dict = field(default_factory=dict)

    def render(self) -> str:
        who = ""
        if self.instances:
            who = "；涉及实例 " + "、".join(self.instances)
        ref = f"；声明行 {self.lines}" if self.lines else ""
        return f"[{self.kind}] {self.message}（{self.at}{ref}）{who}"


@dataclass
class Remedy:
    """无法交付时的一条可执行建议。"""
    action: str             # "resize" | "tolerance" | "target"
    because: str
    instances: list = field(default_factory=list)
    params: list = field(default_factory=list)
    evidence: list = field(default_factory=list)

    def render(self) -> str:
        head = {"resize": "调尺寸", "tolerance": "调容差", "target": "调目标条件"}.get(
            self.action, self.action)
        parts = [f"{head}：{self.because}"]
        if self.instances:
            parts.append("受影响实例 " + "、".join(self.instances))
        if self.params:
            parts.append("可调参数 " + "、".join(self.params))
        return "；".join(parts)


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class PathResult:
    compiled: CompiledSheet
    target: Target
    loops: list[PathLoop]
    chains: list[PathChain]
    violations: list[Violation]
    checks: list[Check]
    notes: list[str] = field(default_factory=list)
    remedies: list[Remedy] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return not self.violations and all(c.passed for c in self.checks)

    @property
    def status(self) -> str:
        return "ok" if self.feasible else "infeasible"

    @property
    def segments(self) -> list[PathSegment]:
        out = []
        for chain in self.chains:
            out.extend(chain.segments)
        return out

    def segment(self, index: int) -> PathSegment:
        segs = self.segments
        if not 0 <= index < len(segs):
            raise IndexError(f"路径段编号超出范围：{index}（共 {len(segs)} 段）")
        return segs[index]

    def segments_at(self, p: Point, eps: float = 1e-6) -> list[PathSegment]:
        return [s for s in self.segments if G.point_on_seg(p, s.a, s.b, eps)]

    def segment_near(self, p: Point, eps: float = 1e-3) -> PathSegment | None:
        best = None
        best_d = eps
        for s in self.segments:
            d = _point_seg_distance(p, s.a, s.b)
            if d < best_d:
                best, best_d = s, d
        return best

    def loop_of(self, seg: PathSegment) -> PathLoop:
        return self.loops[seg.loop]

    def cut_length(self) -> float:
        return sum(s.length for s in self.segments)

    def kept_length(self) -> float:
        return sum(loop.keep_length for loop in self.loops)

    def diff(self) -> list[str]:
        """整理后的纸样（预览）与模拟路径之间的差异。"""
        rows = []
        approx = [s for s in self.segments if s.approximated]
        for s in approx:
            rows.append(f"近似段 {s.index}: {G.fmt_pt(s.a)}->{G.fmt_pt(s.b)} "
                        f"偏离轮廓不超过 {G.fnum(self.target.snap_mm)} mm")
        for loop in self.loops:
            for piece in loop.pieces:
                if piece.kept:
                    rows.append(f"未切保留边：{G.fmt_pt(piece.a)}->{G.fmt_pt(piece.b)} "
                                f"（{_tag_text(piece.tags)}）")
        for loop in self.loops:
            for piece in loop.pieces:
                if piece.kept:
                    continue
                if _piece_covered(piece, [s for s in self.segments]):
                    continue
                rows.append(f"轮廓段未出现在路径中：{G.fmt_pt(piece.a)}->{G.fmt_pt(piece.b)} "
                            f"（{_tag_text(piece.tags)}）")
        if not rows:
            rows.append("路径与整理后的纸样一致：所有非保留边界均已覆盖，保留边未切。")
        return rows


def s_key(seg: PathSegment):
    return tuple(sorted(((round(seg.a[0], 9), round(seg.a[1], 9)),
                         (round(seg.b[0], 9), round(seg.b[1], 9)))))


def _tag_text(tags) -> str:
    if not tags:
        return "无来源"
    return "，".join(t.describe() for t in tags)


def _point_seg_distance(p: Point, a: Point, b: Point) -> float:
    if math.dist(a, b) <= 1e-12:
        return math.dist(p, a)
    t = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / \
        ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
    t = max(0.0, min(1.0, t))
    return math.dist(p, (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))


def _piece_covered(piece, segments) -> bool:
    """piece 是否被若干路径段按同一条直线完全覆盖（按区间并集，不重复计数）。"""
    if piece.length <= 1e-9:
        return True
    intervals = []
    for s in segments:
        if not G.is_collinear((s.a, s.b), (piece.a, piece.b), 1e-7):
            continue
        if G.is_horiz((piece.a, piece.b)):
            if abs(s.a[1] - piece.a[1]) > 1e-7:
                continue
            lo = max(min(s.a[0], s.b[0]), min(piece.a[0], piece.b[0]))
            hi = min(max(s.a[0], s.b[0]), max(piece.a[0], piece.b[0]))
        else:
            if abs(s.a[0] - piece.a[0]) > 1e-7:
                continue
            lo = max(min(s.a[1], s.b[1]), min(piece.a[1], piece.b[1]))
            hi = min(max(s.a[1], s.b[1]), max(piece.a[1], piece.b[1]))
        if hi - lo > 1e-9:
            intervals.append((lo, hi))
    if not intervals:
        return False
    intervals.sort()
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi + 1e-9:
            cur_hi = max(cur_hi, hi)
        else:
            break
    return cur_hi - cur_lo + 1e-9 >= piece.length


# --------------------------------------------------------------------------- loops

def build_loops(compiled: CompiledSheet, snap: float = 0.0) -> list[PathLoop]:
    """把有向边界段串成闭合环；点接触处按最逆时针转向分开。

    串接用精确端点（1e-7），不用吸附容差：容差只用于报告「这里衔接得勉勉强强」，
    不能把相距一个容差的两条边接成一条路径，否则会出现 180° 折返或跨过真实缝隙。
    """
    pieces = compiled.boundary
    tol = 1e-7
    unused = list(range(len(pieces)))
    loops: list[PathLoop] = []
    while unused:
        start_idx = unused[0]
        ordered = [pieces[start_idx]]
        unused.remove(start_idx)
        start = pieces[start_idx].a
        cur = pieces[start_idx].b
        guard = 0
        while math.dist(cur, start) > tol and guard <= len(pieces):
            guard += 1
            incoming = ordered[-1]
            candidates = [i for i in unused
                          if math.dist(pieces[i].a, cur) <= tol]
            if not candidates:
                break
            best = max(candidates, key=lambda i: _turn_deg(incoming, pieces[i]))
            nxt = pieces[best]
            unused.remove(best)
            ordered.append(nxt)
            cur = nxt.b
        idx = len(loops)
        area = _signed_area(ordered)
        orientation = "outer" if area > 0 else "hole"
        material_left = _material_left(compiled, ordered)
        keep_len = sum(p.length for p in ordered if p.kept)
        loops.append(PathLoop(idx, orientation, area, material_left, ordered, [], keep_len))
    return loops


def _turn_deg(a, b) -> float:
    d1 = (a.b[0] - a.a[0], a.b[1] - a.a[1])
    d2 = (b.b[0] - b.a[0], b.b[1] - b.a[1])
    ang = math.degrees(math.atan2(d1[0] * d2[1] - d1[1] * d2[0],
                                  d1[0] * d2[0] + d1[1] * d2[1]))
    return ang


def _signed_area(pieces) -> float:
    total = 0.0
    for p in pieces:
        total += p.a[0] * p.b[1] - p.b[0] * p.a[1]
    return total / 2


def _material_left(compiled: CompiledSheet, pieces) -> bool:
    for p in pieces:
        mid = p.midpoint
        dx = p.b[0] - p.a[0]
        dy = p.b[1] - p.a[1]
        n = math.hypot(dx, dy) or 1.0
        left = (mid[0] - dy / n * 1e-4, mid[1] + dx / n * 1e-4)
        if not G.point_location(left, compiled.cells) in ("interior", "edge", "vertex"):
            return False
    return True


def _chains_for_loop(loop: PathLoop, snap: float) -> list[PathChain]:
    pieces = loop.pieces
    if not pieces:
        return []
    keep_flags = [p.kept for p in pieces]
    if all(keep_flags):
        return []
    if not any(keep_flags):
        segs = [_segment_from_piece(p, loop.index, 0, i) for i, p in enumerate(pieces)]
        return [PathChain(loop.index, 0, segs, closed=True)]
    # 从一个非保留段开始，沿环把非保留段连成链
    start = next(i for i, k in enumerate(keep_flags) if not k)
    rotated = pieces[start:] + pieces[:start]
    rotated_keep = keep_flags[start:] + keep_flags[:start]
    chains: list[PathChain] = []
    current: list = []
    for piece, keep in zip(rotated, rotated_keep):
        if keep:
            if current:
                chains.append(_make_chain(loop, len(chains), current, closed=False))
                current = []
            continue
        current.append(piece)
    if current:
        chains.append(_make_chain(loop, len(chains), current, closed=False))
    return chains


def _make_chain(loop, index, pieces, closed) -> PathChain:
    segs = [_segment_from_piece(p, loop.index, index, i) for i, p in enumerate(pieces)]
    keep_ends = ("", "")
    return PathChain(loop.index, index, segs, closed, keep_ends)


def _segment_from_piece(piece, loop_idx, chain_idx, i) -> PathSegment:
    return PathSegment(piece.a, piece.b, loop_idx, chain_idx, -1, list(piece.tags))


# --------------------------------------------------------------------------- generation

def _target_obj(target) -> Target:
    if target is None:
        return Target("loose", 0.05, 0.0, 180.0)
    if isinstance(target, Target):
        return target
    if isinstance(target, dict):
        if "name" in target and {"snap_mm", "min_segment_mm", "max_turn_deg"} & set(target):
            return Target.from_dict(target["name"], target)
        return Target.from_dict("custom", target)
    raise TypeError(f"无法识别的目标：{target!r}")


def _evaluate_chain(chain: PathChain, target: Target) -> tuple[list[Violation], list[float]]:
    """检查单条链的长度与转角；返回违规与每个内部顶点的转角。"""
    violations: list[Violation] = []
    segs = chain.segments
    turns: list[float] = []
    for i, seg in enumerate(segs):
        if seg.length + 1e-9 < target.min_segment_mm:
            violation = _make_violation(
                "min_segment",
                f"线段长 {G.fnum(seg.length)} mm 小于最小线段 {G.fnum(target.min_segment_mm)} mm",
                f"{G.fmt_pt(seg.a)}->{G.fmt_pt(seg.b)}",
                length=seg.length, tags=seg.tags,
            )
            violations.append(violation)
    vertices = [segs[0].a] + [s.b for s in segs]
    last = len(segs) if chain.closed else len(segs) - 1
    for i in range(1, last + (1 if chain.closed else 0)):
        prev = segs[(i - 1) % len(segs)]
        nxt = segs[i % len(segs)]
        turn = _turn_deg(prev, nxt)
        turns.append(turn)
        if abs(turn) > target.max_turn_deg + 1e-9:
            violation = _make_violation(
                "max_turn",
                f"转角 {G.fnum(turn)}° 超过头部可达到的 {G.fnum(target.max_turn_deg)}°",
                f"在 {G.fmt_pt(nxt.a)}",
                angle=turn, tags=prev.tags + nxt.tags,
            )
            violations.append(violation)
    return violations, turns


def _make_violation(kind, message, at, length=0.0, angle=0.0, tags=None) -> Violation:
    tags = tags or []
    instances = []
    lines = []
    for tag in tags:
        name = tag.instance
        if name not in instances:
            instances.append(name)
        if tag.line not in lines:
            lines.append(tag.line)
    # 优先把「由差集切出的角」归给被切掉的实例
    primary = ""
    cut_names = [t.instance for t in tags if t.kind in ("cut", "cut-same")]
    src_names = [t.instance for t in tags if t.kind in ("source", "reversed")]
    if cut_names:
        primary = cut_names[0]
    elif src_names:
        primary = src_names[0]
    elif instances:
        primary = instances[0]
    return Violation(kind, message, at, length, angle, instances, sorted(l for l in lines if l), primary)


def _chamfer_chains(chains: list[PathChain], target: Target) -> int:
    """在目标容差内倒角 / 合并短段；返回改动次数。"""
    changes = 0
    for chain in chains:
        segs = chain.segments
        if len(segs) < 2:
            continue
        i = 0
        while i < len(segs):
            seg = segs[i]
            if seg.length + 1e-9 >= target.min_segment_mm:
                i += 1
                continue
            # 尝试与相邻同向或近共线线段合并（不吞掉保留边）
            merged = _merge_short(chain, i, target)
            if merged:
                changes += 1
                continue
            i += 1
    return changes


def _merge_short(chain: PathChain, i: int, target: Target) -> bool:
    segs = chain.segments
    if len(segs) <= 2:
        return False
    seg = segs[i]
    if any(t.kind == "keep" for t in seg.tags):
        return False
    for j in (i - 1, i + 1):
        if not 0 <= j < len(segs):
            continue
        other = segs[j]
        if any(t.kind == "keep" for t in other.tags):
            continue
        # 两条共线且首尾相接：直接合并成一段（无偏移，不是近似）
        combined = _collinear_join(seg, other)
        if combined is not None and math.dist(*combined) + 1e-9 >= target.min_segment_mm:
            new_seg = PathSegment(combined[0], combined[1], chain.loop, chain.index, -1,
                                  _union_tags(seg.tags, other.tags), approximated=True)
            lo, hi = sorted((i, j))
            segs[lo] = new_seg
            segs.pop(hi)
            return True
        # 否则尝试去掉中间的顶点（倒角），检查偏移量
        if j == i - 1:
            middle = seg.a
            first, second = other, seg
        else:
            middle = seg.b
            first, second = seg, other
        chord_a = first.a
        chord_b = second.b
        if chord_a == middle or chord_b == middle:
            continue
        offset = _point_seg_distance(middle, chord_a, chord_b)
        if offset > target.snap_mm + 1e-9:
            continue
        if math.dist(chord_a, chord_b) + 1e-9 < target.min_segment_mm:
            continue
        new_seg = PathSegment(chord_a, chord_b, chain.loop, chain.index, -1,
                              _union_tags(first.tags, second.tags), approximated=True)
        segs[j] = new_seg
        segs.pop(i)
        return True
    return False


def _union_tags(a, b) -> list:
    out = list(a)
    seen = {(t.kind, t.instance, t.side, t.line, t.label) for t in a}
    for t in b:
        key = (t.kind, t.instance, t.side, t.line, t.label)
        if key not in seen:
            seen.add(key)
            out.append(t)
    return out


def _collinear_join(a: PathSegment, b: PathSegment):
    """a 与 b 共线、首尾相接且方向一致时返回合并段。"""
    if not G.is_collinear((a.a, a.b), (b.a, b.b), 1e-9):
        return None
    if not G.same_orientation((a.a, a.b), (b.a, b.b)):
        return None
    ends = [a.a, a.b, b.a, b.b]
    if math.dist(a.b, b.a) <= 1e-9:
        return (a.a, b.b)
    if math.dist(b.b, a.a) <= 1e-9:
        return (b.a, a.b)
    return None


def generate_path(compiled: CompiledSheet, target=None) -> PathResult:
    """生成模拟切割路径。失败时仍返回可用的预览信息与违规清单。"""
    target = _target_obj(target)
    loops = build_loops(compiled, target.snap_mm)
    chains: list[PathChain] = []
    for loop in loops:
        loop.chains = _chains_for_loop(loop, target.snap_mm)
        chains.extend(loop.chains)

    if target.min_segment_mm > 0:
        _chamfer_chains(chains, target)

    index = 0
    for chain in chains:
        for seg in chain.segments:
            seg.index = index
            index += 1

    violations: list[Violation] = []
    for chain in chains:
        v, _ = _evaluate_chain(chain, target)
        violations.extend(v)

    checks = _run_checks(compiled, loops, chains, target)
    notes = [d.render(compiled.source_name) for d in compiled.diagnostics
             if d.severity == "note"]
    current = _current_degeneracies(compiled)
    if current:
        notes.append("当前尺寸处于拓扑退化位置：" + "；".join(current))
    remedies = _suggest_remedies(compiled, violations, target)
    return PathResult(compiled, target, loops, chains, violations, checks, notes, remedies)


def _current_degeneracies(compiled: CompiledSheet) -> list[str]:
    """只报告「当前这组参数」上成立的退化，而不是参数域里别处的退化。"""
    out = []
    env = compiled.env
    for item in compiled.topology.degeneracies:
        values = item.get("params") or {}
        if not values:
            continue
        if all(abs(values.get(k, v) - v) <= 1e-9 for k, v in env.items()):
            out.append(f"{item['kind']} @ {item['at']}")
    return out


# --------------------------------------------------------------------------- checks

def _run_checks(compiled: CompiledSheet, loops: list[PathLoop], chains: list[PathChain],
                target: Target) -> list[Check]:
    checks: list[Check] = []
    segs = [s for c in chains for s in c.segments]
    # 1. 保留边不得被切
    cut_keep = [s for s in segs if any(t.kind == "keep" for t in s.tags)]
    checks.append(Check(
        "保留连接",
        not cut_keep,
        "保留边均未进入路径" if not cut_keep else
        "路径切到了保留边：" + "、".join(G.fmt_pt(s.a) for s in cut_keep)))
    # 2. 每段只走一次（共享边不重复经过）
    seen = {}
    dup = []
    for s in segs:
        key = s_key(s)
        if key in seen:
            dup.append(s)
        seen[key] = s
    checks.append(Check("不重复经过", not dup,
                        "每段边界最多使用一次" if not dup else f"{len(dup)} 段被重复经过"))
    # 3. 路径必须落在最终边界上
    off = []
    boundary = compiled.boundary
    for s in segs:
        if _seg_on_boundary(s, boundary):
            continue
        off.append(s)
    checks.append(Check("贴合边界", not off,
                        "全部落在整理后的边界上" if not off else f"{len(off)} 段偏离边界"))
    # 4. 闭合环内外关系
    bad = [loop for loop in loops if not loop.material_left]
    checks.append(Check("内外关系", not bad,
                        "材料都在行进方向左侧" if not bad else
                        f"{len(bad)} 个环的方向与材料侧不一致"))
    # 5. 先切路径不改变后续连接
    checks.append(_prefix_connection_check(compiled, chains, target))
    # 6. 覆盖检查：非保留边界都应被切到
    missing = []
    for loop in loops:
        for piece in loop.pieces:
            if piece.kept:
                continue
            if not _piece_covered(piece, segs):
                missing.append(piece)
    checks.append(Check("轮廓覆盖", not missing,
                        "所有非保留边界均已覆盖" if not missing else
                        f"{len(missing)} 段非保留边界未覆盖"))
    return checks


def _seg_on_boundary(seg: PathSegment, boundary) -> bool:
    """整段（含两个端点）是否落在同一条边界段上；近似段则检查采样点。"""
    samples = [seg.a, seg.midpoint, seg.b]
    if seg.approximated:
        samples = [seg.a,
                   ((seg.a[0] + seg.midpoint[0]) / 2, (seg.a[1] + seg.midpoint[1]) / 2),
                   seg.midpoint,
                   ((seg.b[0] + seg.midpoint[0]) / 2, (seg.b[1] + seg.midpoint[1]) / 2),
                   seg.b]
    for p in samples:
        if not any(G.point_on_seg(p, bp.a, bp.b, 1e-6) for bp in boundary):
            return False
    return True


def _prefix_connection_check(compiled: CompiledSheet, chains: list[PathChain],
                             target: Target) -> Check:
    """按模拟顺序逐段切开，检查后续片段是否仍与纸样相连。

    路径只在最终边界上行进，所以每一刀改变的是「轮廓」而不是内部材料；
    材料只在某个完整闭合环走完时才被分离出去。这里逐段模拟：

    1. 每段都必须仍落在最终边界上（否则会切进内部材料）；
    2. 保留边不得进入路径（它正是用来防止分离的桥）；
    3. 用已切段建图，统计提前完成的闭合环；除完整外部轮廓与孔轮廓之外
       不应出现额外的分离环（那意味着先切路径改变了后续片段与纸样的连接）。
    """
    boundary = compiled.boundary
    cut: list[PathSegment] = []
    verts: list[Point] = []
    edges: list[tuple[int, int]] = []
    extra_cycles: list[tuple[Point, Point]] = []

    def vid(p: Point) -> int:
        for i, q in enumerate(verts):
            if math.dist(p, q) <= max(1e-9, target.snap_mm):
                return i
        verts.append(p)
        return len(verts) - 1

    parent = []
    rank = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri == rj:
            return False
        if rank[ri] < rank[rj]:
            ri, rj = rj, ri
        parent[rj] = ri
        if rank[ri] == rank[rj]:
            rank[ri] += 1
        return True

    completed = 0
    total_loops = len(build_loops(compiled, target.snap_mm))
    for chain in chains:
        for seg in chain.segments:
            if not _seg_on_boundary(seg, boundary):
                return Check("先切不改变连接", False,
                             f"{G.fmt_pt(seg.a)}->{G.fmt_pt(seg.b)} 不在最终边界上，"
                             "切开后会改变内部材料")
            if any(t.kind == "keep" for t in seg.tags):
                return Check("先切不改变连接", False,
                             f"{G.fmt_pt(seg.a)}->{G.fmt_pt(seg.b)} 切到了保留边，"
                             "后续片段会失去与纸样的连接")
            cut.append(seg)
            ia, ib = vid(seg.a), vid(seg.b)
            while len(parent) < len(verts):
                parent.append(len(parent))
                rank.append(0)
            if not union(ia, ib):
                completed += 1
                extra_cycles.append((seg.a, seg.b))
    # 走完的部分环数不应超过最终闭合环数
    if completed > total_loops:
        return Check(
            "先切不改变连接", False,
            f"先切路径提前闭合了 {completed} 个环，而最终轮廓只有 {total_loops} 个；"
            "说明中途切开了本应连通的边界")
    keep_edges = [p for p in boundary if p.kept]
    keep_note = f"，保留边 {len(keep_edges)} 段全部留作桥接" if keep_edges else ""
    return Check(
        "先切不改变连接", True,
        f"已按顺序模拟 {len(cut)} 段；其中 {completed} 个完整闭合环被走完"
        f"（共 {total_loops} 个），其余片段仍与纸样相连{keep_note}")


# --------------------------------------------------------------------------- remedies

def _suggest_remedies(compiled: CompiledSheet, violations: list[Violation],
                      target: Target) -> list[Remedy]:
    """按违规来源给出建议：调尺寸 / 调容差 / 调目标条件。

    - 转角超限只与目标条件和轮廓形状有关；网格只支持直角时轮廓必然是 90° 角，
      容差与尺寸都不会改变这一点。
    - 最小线段超限：若该段由差集切出（大小取决于参数），指向尺寸；否则指向目标。
    - 吸附容差不足以跨越点接触时，提示调整吸附或改变尺寸。
    """
    remedies: list[Remedy] = []
    if not violations:
        return remedies
    shape_turns = [v for v in violations if v.kind == "max_turn"]
    short = [v for v in violations if v.kind == "min_segment"]

    if shape_turns:
        angular = [v for v in shape_turns if abs(v.angle) > 90 + 1e-9
                   or abs(v.angle) > target.max_turn_deg + 1e-9]
        instances = sorted({n for v in shape_turns for n in v.instances})
        if target.max_turn_deg < 90 - 1e-9:
            remedies.append(Remedy(
                "target",
                f"当前目标最大转角 {G.fnum(target.max_turn_deg)}° 小于直角轮廓的 90° 转角，"
                "任何直角纸样都无法满足；需要提高目标上限或改用可倒角/弧线轮廓的机器",
                instances=instances))
        else:
            remedies.append(Remedy(
                "target",
                "转角超限由轮廓的直角决定，与尺寸无关；需要提高转角上限，"
                "或允许在目标容差内倒角（当前容差不足以同时满足最小线段）",
                instances=instances))

    params = list(compiled.sheet.params)
    if short:
        cut_short = [v for v in short
                     if any(t for t in _violation_tags(compiled, v) if t.kind in ("cut", "cut-same"))]
        plain_short = [v for v in short if v not in cut_short]
        if cut_short:
            instances = sorted({n for v in cut_short for n in v.instances})
            remedies.append(Remedy(
                "resize",
                "最短的几段由差集切口形成，长度由参数和开口尺寸决定；"
                "把开口做大或移动位置可让切口段变长",
                instances=instances, params=params,
                evidence=[v.at for v in cut_short[:4]]))
        if plain_short:
            instances = sorted({n for v in plain_short for n in v.instances})
            remedies.append(Remedy(
                "target",
                "这些短段来自源形状本身的尺寸（不依赖参数）；需要下调最小线段要求，"
                "或改小吸附容差以允许近似合并",
                instances=instances,
                evidence=[v.at for v in plain_short[:4]]))
            if target.snap_mm <= 0:
                remedies.append(Remedy(
                    "tolerance", "吸附为 0，无法把相邻短段近似合并；可给一个不超过几何间隙的吸附量",
                    instances=instances))

    # 点接触与容差
    for diag in compiled.diagnostics:
        if diag.code in ("TOLERANCE_MERGE", "TOLERANCE_AXIS"):
            remedies.append(Remedy(
                "tolerance",
                f"有边界在 {diag.detail.get('distance', '?')} mm 内衔接；"
                "若希望视为断开，需要减小吸附容差",
                instances=[], params=params))
    report = compiled.topology
    point_degs = [d for d in report.degeneracies if "点接触" in d["kind"]]
    if point_degs and target.snap_mm > 1e-9:
        remedies.append(Remedy(
            "tolerance",
            f"当前尺寸下存在仅点接触的轮廓；吸附 {G.fnum(target.snap_mm)} mm 会把它们当作连通，"
            "若要保留断开关系请减小吸附或改尺寸",
            params=params, evidence=[d["at"] for d in point_degs]))

    # 同一条建议去重
    out = []
    seen = set()
    for item in remedies:
        key = (item.action, item.because)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _violation_tags(compiled: CompiledSheet, violation: Violation):
    """找出一条违规对应的边界段标签（用于判断是否由差集切出）。"""
    tags = []
    for bp in compiled.boundary:
        if violation.at == f"{G.fmt_pt(bp.a)}->{G.fmt_pt(bp.b)}":
            tags.extend(bp.tags)
    return tags


# --------------------------------------------------------------------------- tracing

def trace_segment(result: PathResult, index: int) -> dict:
    seg = result.segment(index)
    loop = result.loop_of(seg)
    rows = []
    for tag in seg.tags:
        rows.append({
            "kind": tag.kind,
            "instance": tag.instance,
            "shape": tag.shape,
            "side": tag.side,
            "line": tag.line,
            "label": tag.label,
            "meaning": _tag_meaning(tag),
        })
    return {
        "index": index,
        "segment": seg,
        "loop": loop,
        "sources": rows,
        "notes": _trace_notes(seg, loop),
    }


def _tag_meaning(tag) -> str:
    if tag.kind == "source":
        return "源边按原方向保留，是最终边界的直接贡献者"
    if tag.kind == "reversed":
        return "与源边同位置但方向相反；仍属最终边界（源边方向被布局翻转）"
    if tag.kind == "cut":
        return "差集切出的新边：源实例的这一侧被移除，另一侧成为材料边界"
    if tag.kind == "cut-same":
        return "差集切口与源边同向，说明切口沿源边继续"
    if tag.kind == "keep":
        return "标记为拟保留边，路径不得切断"
    return tag.kind


def _trace_notes(seg: PathSegment, loop: PathLoop) -> list[str]:
    notes = [f"位于{('外环' if loop.orientation == 'outer' else '孔环')}"
             f"（有向面积 {G.fnum(loop.signed_area)} mm²），材料在左侧。"]
    if any(t.kind == "keep" for t in seg.tags):
        notes.append("该段是保留边，不会出现在可交付路径中。")
    if seg.approximated:
        notes.append("该段经过容差内近似，与原轮廓的偏移不超过目标容差。")
    return notes


def diff_preview(result: PathResult) -> list[str]:
    return result.diff()
