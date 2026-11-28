"""平面几何：矩形网格、可见边、重合边分类与连通性。

所有布尔运算都在「矩形原子」上完成。输入形状先按自身边界的横纵坐标把平面切成
网格，每个网格单元要么完全在形状内、要么完全在外；于是并、差、交都只是逐格
判断，结果仍然精确。两个区域要么共享一整段边，要么互不相交，绝不会出现
「差一点点重叠」——容差因此只影响「点接触是否算连接」，而不会把原本互不连通
的区域吸附成一块。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

Point = tuple[float, float]
Seg = tuple[Point, Point]
EPS = 1e-9


def fnum(x: float) -> str:
    """稳定、可核对的小数格式。"""
    if abs(x) < 1e-12:
        x = 0.0
    text = f"{x:.6f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def fmt_pt(p: Point) -> str:
    return f"({fnum(p[0])},{fnum(p[1])})"


def rotate_point(p: Point, deg: float, about: Point) -> Point:
    if abs(deg) < 1e-12:
        return p
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = p[0] - about[0], p[1] - about[1]
    return (about[0] + dx * c - dy * s, about[1] + dx * s + dy * c)


def _r(x: float) -> float:
    return round(x, 9)


def _seg_key(seg: Seg):
    return tuple(sorted(((_r(seg[0][0]), _r(seg[0][1])), (_r(seg[1][0]), _r(seg[1][1])))))


def is_horiz(seg: Seg) -> bool:
    return abs(seg[0][1] - seg[1][1]) < EPS


def is_vert(seg: Seg) -> bool:
    return abs(seg[0][0] - seg[1][0]) < EPS


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    @property
    def center(self) -> Point:
        return ((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def corners(self) -> list[Point]:
        return [(self.x0, self.y0), (self.x1, self.y0), (self.x1, self.y1), (self.x0, self.y1)]

    def edges(self) -> list[Seg]:
        a, b, c, d = self.corners()
        return [(a, b), (b, c), (c, d), (d, a)]

    def contains_pt(self, p: Point, eps: float = EPS) -> bool:
        return self.x0 - eps <= p[0] <= self.x1 + eps and self.y0 - eps <= p[1] <= self.y1 + eps

    def strict_contains(self, p: Point, eps: float = EPS) -> bool:
        return self.x0 + eps < p[0] < self.x1 - eps and self.y0 + eps < p[1] < self.y1 - eps


def rect_intersection(a: Rect, b: Rect, eps: float = EPS) -> Rect | None:
    x0, y0 = max(a.x0, b.x0), max(a.y0, b.y0)
    x1, y1 = min(a.x1, b.x1), min(a.y1, b.y1)
    if x1 - x0 > eps and y1 - y0 > eps:
        return Rect(x0, y0, x1, y1)
    return None


# --------------------------------------------------------------------------- grid

def cell_axis_breaks(rects: list[Rect]) -> tuple[list[float], list[float]]:
    xs = sorted({_r(v) for r in rects for v in (r.x0, r.x1)})
    ys = sorted({_r(v) for r in rects for v in (r.y0, r.y1)})
    return xs, ys


def rasterize_groups(groups: list[list[Rect]], ops: list[str], eps: float = EPS) -> list[Rect]:
    """把若干矩形列表按布尔运算链栅格化。

    groups[0] 为基体，ops[i] 作用于 groups[i+1]。支持 union / difference / intersect。
    """
    all_rects = [r for g in groups for r in g if r.area > eps]
    xs, ys = cell_axis_breaks(all_rects)
    if len(xs) < 2 or len(ys) < 2:
        return []

    def inside_group(rect: Rect, g: list[Rect]) -> bool:
        cx, cy = rect.center
        return any(c.x0 - eps <= cx <= c.x1 + eps and c.y0 - eps <= cy <= c.y1 + eps for c in g)

    def inside(cx: float, cy: float) -> bool:
        probe = Rect(cx, cy, cx, cy)
        state = inside_group(probe, groups[0]) if groups else False
        for op, g in zip(ops, groups[1:]):
            hit = inside_group(probe, g)
            if op == "union":
                state = state or hit
            elif op == "difference":
                state = state and not hit
            elif op == "intersect":
                state = state and hit
        return state

    out = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            x0, x1, y0, y1 = xs[i], xs[i + 1], ys[j], ys[j + 1]
            if x1 - x0 <= eps or y1 - y0 <= eps:
                continue
            if inside((x0 + x1) / 2, (y0 + y1) / 2):
                out.append(Rect(x0, y0, x1, y1))
    return out


# --------------------------------------------------------------------------- edges

def edges_of_cells(cells: list[Rect]) -> list[Seg]:
    return [seg for c in cells for seg in c.edges()]


def bbox(cells: list[Rect]):
    if not cells:
        return None
    return (min(c.x0 for c in cells), min(c.y0 for c in cells),
            max(c.x1 for c in cells), max(c.y1 for c in cells))


def point_on_seg(p: Point, a: Point, b: Point, eps: float = EPS) -> bool:
    length = math.dist(a, b)
    if length <= eps:
        return math.dist(p, a) <= eps
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    if abs(cross) > eps * max(1.0, length):
        return False
    dot = (p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])
    return -eps <= dot <= length * length + eps


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def is_collinear(seg_a: Seg, seg_b: Seg, eps: float = EPS) -> bool:
    return all(abs(_orient(seg_a[0], seg_a[1], p)) <= eps * max(1.0, math.dist(*seg_a))
               for p in seg_b)


def seg_relation(seg_a: Seg, seg_b: Seg, eps: float = EPS) -> str:
    """'cross'（真正穿越）/ 'touch-point' / 'shared'（共线重叠）/ 'disjoint'。"""
    p1, p2 = seg_a
    q1, q2 = seg_b
    if is_collinear(seg_a, seg_b, eps):
        overlap = _collinear_overlap(seg_a, seg_b, eps)
        if overlap is None:
            return "disjoint"
        return "touch-point" if overlap <= eps else "shared"
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    if d1 * d2 < -eps * eps and d3 * d4 < -eps * eps:
        return "cross"
    if (abs(d1) <= eps and point_on_seg(p1, q1, q2, eps)) or \
       (abs(d2) <= eps and point_on_seg(p2, q1, q2, eps)) or \
       (abs(d3) <= eps and point_on_seg(q1, p1, p2, eps)) or \
       (abs(d4) <= eps and point_on_seg(q2, p1, p2, eps)):
        return "touch-point"
    return "disjoint"


def _collinear_overlap(seg_a: Seg, seg_b: Seg, eps: float) -> float | None:
    if is_horiz(seg_a) and is_horiz(seg_b):
        lo = max(min(seg_a[0][0], seg_a[1][0]), min(seg_b[0][0], seg_b[1][0]))
        hi = min(max(seg_a[0][0], seg_a[1][0]), max(seg_b[0][0], seg_b[1][0]))
        if abs(seg_a[0][1] - seg_b[0][1]) > eps:
            return None
        return hi - lo
    if is_vert(seg_a) and is_vert(seg_b):
        lo = max(min(seg_a[0][1], seg_a[1][1]), min(seg_b[0][1], seg_b[1][1]))
        hi = min(max(seg_a[0][1], seg_a[1][1]), max(seg_b[0][1], seg_b[1][1]))
        if abs(seg_a[0][0] - seg_b[0][0]) > eps:
            return None
        return hi - lo
    return None


def same_orientation(seg_a: Seg, seg_b: Seg) -> bool:
    dot = (seg_a[1][0] - seg_a[0][0]) * (seg_b[1][0] - seg_b[0][0]) + \
          (seg_a[1][1] - seg_a[0][1]) * (seg_b[1][1] - seg_b[0][1])
    return dot > 0


def classify_overlaps(cells_a: list[Rect], cells_b: list[Rect], eps: float = EPS) -> dict:
    """两份网格之间边的全部关系。"""
    edges_a = edges_of_cells(cells_a)
    edges_b = edges_of_cells(cells_b)
    result = {"same_direction": [], "reversed": [], "shared": [],
              "touch_points": [], "crossings": []}
    seen = set()
    for ea in edges_a:
        for eb in edges_b:
            tag = (_seg_key(ea), _seg_key(eb))
            if tag in seen:
                continue
            rel = seg_relation(ea, eb, eps)
            if rel == "disjoint":
                continue
            seen.add(tag)
            if rel == "cross":
                result["crossings"].append((ea, eb))
            elif rel == "touch-point":
                result["touch_points"].append((ea, eb))
            elif same_orientation(ea, eb):
                result["same_direction"].append((ea, eb))
            else:
                result["reversed"].append((ea, eb))
    return result


# --------------------------------------------------------------------------- components

@dataclass
class Component:
    cells: list[Rect] = field(default_factory=list)

    @property
    def area(self) -> float:
        return sum(c.area for c in self.cells)

    def bbox(self):
        return bbox(self.cells)


def _near(a: Rect, b: Rect, tol: float) -> bool:
    gap_x = max(a.x0, b.x0) - min(a.x1, b.x1)
    gap_y = max(a.y0, b.y0) - min(a.y1, b.y1)
    return gap_x <= tol and gap_y <= tol


def components(cells: list[Rect], snap: float = 0.0, gap: float = 0.0) -> list[Component]:
    """按「共享一条正长度边」连通；只有点接触的单元不连通。

    gap（路径宽度半值）只在足够覆盖接触点周围的小方格时才把点接触算连通；
    snap 是可选的诊断参数，用于研究「若把间隙不超过 snap 的角点视为接触」。
    编译器从不传 snap>0，因此连通区域数始终是精确几何的结论。
    """
    parents = list(range(len(cells)))

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parents[rj] = ri

    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            a, b = cells[i], cells[j]
            if rect_intersection(a, b) is not None:
                union(i, j)
                continue
            x_overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
            y_overlap = min(a.y1, b.y1) - max(a.y0, b.y0)
            share_x = abs(a.x1 - b.x0) <= EPS or abs(b.x1 - a.x0) <= EPS
            share_y = abs(a.y1 - b.y0) <= EPS or abs(b.y1 - a.y0) <= EPS
            if (share_x and y_overlap > EPS) or (share_y and x_overlap > EPS):
                union(i, j)
                continue
            if gap > EPS and _square_connected(a, b, gap):
                union(i, j)
    if snap > EPS:
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                if find(i) != find(j) and _near(cells[i], cells[j], snap + EPS):
                    union(i, j)
    groups: dict[int, Component] = {}
    for i, c in enumerate(cells):
        groups.setdefault(find(i), Component()).cells.append(c)
    return list(groups.values())


def _square_connected(a: Rect, b: Rect, radius: float) -> bool:
    """把两个单元各外扩 radius 的 L∞ 方格，两方格是否在接触点附近真正相交。"""
    if not _near(a, b, 2 * radius + EPS):
        return False
    return (max(a.x0, b.x0) - radius <= min(a.x1, b.x1) + radius and
            max(a.y0, b.y0) - radius <= min(a.y1, b.y1) + radius)


# --------------------------------------------------------------------------- queries

def point_location(p: Point, cells: list[Rect], eps: float = EPS) -> str:
    """'interior' / 'edge' / 'vertex' / 'outside'。"""
    for c in cells:
        if not c.contains_pt(p, eps):
            continue
        on_x = abs(p[0] - c.x0) <= eps or abs(p[0] - c.x1) <= eps
        on_y = abs(p[1] - c.y0) <= eps or abs(p[1] - c.y1) <= eps
        if on_x and on_y:
            return "vertex"
        if on_x or on_y:
            return "edge"
        return "interior"
    return "outside"


def perimeter_directed(cells: list[Rect]) -> list[Seg]:
    """最终边界的定向段；每个矩形按逆时针行走，材料在行进方向左侧。

    只出现一次的段才是边界；出现两次的是内部共边（包括反向重合被抵消的情况）。
    """
    counts: dict[tuple, int] = {}
    directed: dict[tuple, Seg] = {}
    for c in cells:
        for seg in c.edges():
            key = _seg_key(seg)
            counts[key] = counts.get(key, 0) + 1
            directed.setdefault(key, seg)
    return [directed[k] for k, n in counts.items() if n == 1]


