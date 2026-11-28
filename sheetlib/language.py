"""语言：参数、规则多边形、并交差、平移旋转、可复用形状与放置实例。

语法（每行一条声明，`#` 之后为注释）：

    param shift : mm in [0,2]
    shape base = box(0,0,12,8) keep edge bottom range [4,8]
    shape opening = box(9+shift,6,11+shift,7)
    shape brace = box(3,0,9,2) rotate 0 about (6,1)
    place base as base_left at (0,0) rotate 0 about (0,0)
    layout tray = union(base,tab) difference opening

`poly (x,y),(x,y),...` 声明直角多边形；`box` 是其特例。
旋转只接受 90° 的整数倍，这样布尔运算和网格仍然精确。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .errors import Diagnostic, SheetError
from .geometry import Point, Rect, rotate_point

SIDES = ("bottom", "right", "top", "left")

_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|([A-Za-z_][A-Za-z0-9_]*)|([\[\](),:=+\-*/]))")


# --------------------------------------------------------------------------- expressions

@dataclass(frozen=True)
class Expr:
    op: str
    args: tuple = ()
    value: object = None
    line: int = 0

    def evaluate(self, env: dict[str, float]) -> float:
        if self.op == "num":
            return float(self.value)
        if self.op == "param":
            return env[self.value]
        if self.op == "neg":
            return -self.args[0].evaluate(env)
        a = self.args[0].evaluate(env)
        b = self.args[1].evaluate(env)
        if self.op == "add":
            return a + b
        if self.op == "sub":
            return a - b
        if self.op == "mul":
            return a * b
        if self.op == "div":
            return a / b
        raise ValueError(self.op)

    def linear(self) -> tuple[dict[str, float], float] | None:
        """若是参数的线性表达式，返回 (系数, 常数)，否则 None。"""
        if self.op == "num":
            return {}, float(self.value)
        if self.op == "param":
            return {self.value: 1.0}, 0.0
        if self.op == "neg":
            got = self.args[0].linear()
            if got is None:
                return None
            coeff, const = got
            return {k: -v for k, v in coeff.items()}, -const
        a = self.args[0].linear()
        b = self.args[1].linear()
        if a is None or b is None:
            return None
        ca, ka = a
        cb, kb = b
        if self.op == "add":
            return _combine(ca, ka, cb, kb, 1)
        if self.op == "sub":
            return _combine(ca, ka, cb, kb, -1)
        if self.op in ("mul", "div"):
            if self.op == "div":
                if ca:
                    return None
                if abs(kb) < 1e-15:
                    return None
                scale = 1.0 / kb
                return {k: v * scale for k, v in cb.items()}, kb and (ka * scale)
            if ca and cb:
                return None
            if ca:
                return {k: v * kb for k, v in ca.items()}, ka * kb
            if cb:
                return {k: v * ka for k, v in cb.items()}, kb * ka
            return {}, ka * kb
        return None

    def params(self) -> set[str]:
        out = set()
        if self.op == "param":
            out.add(self.value)
        for a in self.args:
            if isinstance(a, Expr):
                out |= a.params()
        return out


def _combine(ca, ka, cb, kb, sign):
    coeff = dict(ca)
    for k, v in cb.items():
        coeff[k] = coeff.get(k, 0.0) + sign * v
    return coeff, ka + sign * kb


NUM = lambda v, line: Expr("num", (), v, line)          # noqa: E731
PARAM = lambda n, line: Expr("param", (), n, line)      # noqa: E731


class _Tokens:
    def __init__(self, text: str, line: int):
        self.line = line
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        text = text.split("#", 1)[0]
        if not text.strip():
            self.tokens = []
            return
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if not m:
                raise SheetError([Diagnostic("LEX", f"无法识别的字符：{text[pos]!r}", line)])
            if m.group(1):
                self.tokens.append(("num", m.group(1)))
            elif m.group(2):
                self.tokens.append(("id", m.group(2)))
            else:
                self.tokens.append(("sym", m.group(3)))
            pos = m.end()
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def next(self):
        tok = self.peek()
        self.i += 1
        return tok

    def expect(self, kind, value=None):
        k, v = self.next()
        if k != kind or (value is not None and v != value):
            want = value if value is not None else kind
            got = v if k else "行尾"
            raise SheetError([Diagnostic("SYNTAX", f"需要 {want!r}，得到 {got!r}", self.line)])
        return v

    def accept(self, kind, value):
        if self.peek() == (kind, value):
            self.i += 1
            return True
        return False

    def at_end(self):
        return self.i >= len(self.tokens)


def _parse_expr(tok: _Tokens) -> Expr:
    node = _parse_term(tok)
    while True:
        if tok.accept("sym", "+"):
            node = Expr("add", (node, _parse_term(tok)), line=tok.line)
        elif tok.accept("sym", "-"):
            node = Expr("sub", (node, _parse_term(tok)), line=tok.line)
        else:
            return node


def _parse_term(tok: _Tokens) -> Expr:
    node = _parse_unary(tok)
    while True:
        if tok.accept("sym", "*"):
            node = Expr("mul", (node, _parse_unary(tok)), line=tok.line)
        elif tok.accept("sym", "/"):
            node = Expr("div", (node, _parse_unary(tok)), line=tok.line)
        else:
            return node


def _parse_unary(tok: _Tokens) -> Expr:
    if tok.accept("sym", "-"):
        return Expr("neg", (_parse_unary(tok),), line=tok.line)
    if tok.accept("sym", "+"):
        return _parse_unary(tok)
    kind, value = tok.next()
    if kind == "num":
        return NUM(float(value), tok.line)
    if kind == "id":
        return PARAM(value, tok.line)
    if kind == "sym" and value == "(":
        node = _parse_expr(tok)
        tok.expect("sym", ")")
        return node
    raise SheetError([Diagnostic("SYNTAX", f"需要数或表达式，得到 {value!r}", tok.line)])


# --------------------------------------------------------------------------- declarations

@dataclass
class ParamDecl:
    name: str
    lo: float
    hi: float
    line: int


@dataclass
class KeepDecl:
    side: str
    lo: Expr
    hi: Expr
    line: int


@dataclass
class ShapeDecl:
    name: str
    kind: str                  # "box" | "poly"
    coords: list[Expr]         # box: 4, poly: 2n
    transforms: list[tuple]    # ("translate", dx, dy) / ("rotate", deg, ax, ay)
    keeps: list[KeepDecl]
    line: int


@dataclass
class InstanceDecl:
    name: str
    shape: str
    transforms: list[tuple]
    line: int


@dataclass
class LayoutDecl:
    name: str
    refs: list[str]
    ops: list[str]             # len(refs)-1，作用于 refs[1:]
    line: int


@dataclass
class Sheet:
    name: str
    params: dict[str, ParamDecl]
    shapes: dict[str, ShapeDecl]
    instances: dict[str, InstanceDecl]
    layouts: dict[str, LayoutDecl]
    order: list[tuple[str, str]]

    def param_names(self) -> list[str]:
        return list(self.params)

    def domain(self) -> dict[str, tuple[float, float]]:
        return {k: (v.lo, v.hi) for k, v in self.params.items()}

    def default_env(self) -> dict[str, float]:
        return {k: v.lo for k, v in self.params.items()}

    def parse_env(self, overrides: dict[str, float] | None = None) -> dict[str, float]:
        env = self.default_env()
        for k, v in (overrides or {}).items():
            if k not in self.params:
                raise SheetError([Diagnostic("PARAM_UNKNOWN", f"未知参数 {k!r}", None)])
            lo, hi = self.params[k].lo, self.params[k].hi
            if not (lo - 1e-12 <= v <= hi + 1e-12):
                raise SheetError([Diagnostic("PARAM_RANGE",
                                             f"参数 {k}={v} 不在声明范围 [{lo},{hi}] 内",
                                             self.params[k].line)])
            env[k] = float(v)
        return env


def parse_source(text: str, name: str = "<源>") -> Sheet:
    params: dict[str, ParamDecl] = {}
    shapes: dict[str, ShapeDecl] = {}
    instances: dict[str, InstanceDecl] = {}
    layouts: dict[str, LayoutDecl] = {}
    order: list[tuple[str, str]] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.split("#", 1)[0].strip()
        if not stripped:
            continue
        tok = _Tokens(raw, lineno)
        kind, keyword = tok.next()
        if kind != "id":
            raise SheetError([Diagnostic("SYNTAX", "声明必须以关键字开头", lineno)])
        if keyword == "param":
            pname = tok.expect("id")
            tok.expect("sym", ":")
            unit = tok.expect("id")
            if unit != "mm":
                raise SheetError([Diagnostic("UNIT", f"只支持 mm，得到 {unit!r}", lineno)])
            tok.expect("id") if tok.peek() == ("id", "in") else tok.expect("sym", "=")
            tok.expect("sym", "[")
            lo = _parse_expr(tok)
            tok.expect("sym", ",")
            hi = _parse_expr(tok)
            tok.expect("sym", "]")
            if not tok.at_end():
                raise SheetError([Diagnostic("SYNTAX", "参数行有多余内容", lineno)])
            if set(lo.params()) | set(hi.params()):
                raise SheetError([Diagnostic("PARAM_RANGE", "参数范围不能再引用参数", lineno)])
            lo_v, hi_v = lo.evaluate({}), hi.evaluate({})
            if hi_v <= lo_v:
                raise SheetError([Diagnostic("PARAM_RANGE", "参数范围上界必须大于下界", lineno)])
            if pname in params:
                raise SheetError([Diagnostic("DUPLICATE", f"参数 {pname} 重复声明", lineno)])
            params[pname] = ParamDecl(pname, lo_v, hi_v, lineno)
            order.append(("param", pname))
        elif keyword == "shape":
            sname = tok.expect("id")
            tok.expect("sym", "=")
            prim = tok.expect("id")
            if prim == "box":
                coords = _parse_coord_list(tok, 4, lineno)
                skind = "box"
            elif prim == "poly":
                coords = []
                while True:
                    while tok.accept("sym", ","):
                        pass
                    if tok.peek() != ("sym", "("):
                        break
                    coords.extend(_parse_coord_list(tok, 2, lineno))
                if len(coords) < 6:
                    raise SheetError([Diagnostic("POLY", "多边形至少需要三个顶点", lineno)])
                skind = "poly"
            else:
                raise SheetError([Diagnostic("PRIMITIVE", f"未知图元 {prim!r}", lineno)])
            transforms = _parse_transforms(tok, lineno)
            keeps: list[KeepDecl] = []
            while tok.peek() == ("id", "keep"):
                tok.next()
                tok.expect("id", "edge")
                side = tok.expect("id")
                if side not in SIDES:
                    raise SheetError([Diagnostic("LABEL", f"边名必须是 {SIDES} 之一", lineno)])
                tok.expect("id", "range")
                tok.expect("sym", "[")
                lo = _parse_expr(tok)
                tok.expect("sym", ",")
                hi = _parse_expr(tok)
                tok.expect("sym", "]")
                keeps.append(KeepDecl(side, lo, hi, lineno))
            transforms = transforms + _parse_transforms(tok, lineno)
            if not tok.at_end():
                raise SheetError([Diagnostic("SYNTAX", f"形状行有多余内容：{tok.peek()[1]!r}", lineno)])
            if sname in shapes:
                raise SheetError([Diagnostic("DUPLICATE", f"形状 {sname} 重复声明", lineno)])
            shapes[sname] = ShapeDecl(sname, skind, coords, transforms, keeps, lineno)
            order.append(("shape", sname))
        elif keyword in ("place", "use"):
            shape_name = tok.expect("id")
            tok.expect("id", "as")
            iname = tok.expect("id")
            transforms = []
            if tok.accept("id", "at"):
                transforms.append(("translate",) + tuple(_parse_coord_list(tok, 2, lineno)))
            transforms += _parse_transforms(tok, lineno)
            if not tok.at_end():
                raise SheetError([Diagnostic("SYNTAX", "实例行有多余内容", lineno)])
            if iname in instances:
                raise SheetError([Diagnostic("DUPLICATE", f"实例 {iname} 重复声明", lineno)])
            instances[iname] = InstanceDecl(iname, shape_name, transforms, lineno)
            order.append(("instance", iname))
        elif keyword == "layout":
            lname = tok.expect("id")
            tok.expect("sym", "=")
            # union(base,tab) difference opening
            #   以及 base union tab、base minus opening 这类无括号写法
            refs: list[str] = []
            ops: list[str] = []
            pending_op = "union"       # 括号组内的并列按 union 处理
            has_base = False
            while not tok.at_end():
                kind, val = tok.next()
                if kind == "sym" and val == "&":
                    pending_op = "intersect"
                    continue
                if kind == "id" and val in ("union", "intersect", "difference", "minus", "and"):
                    pending_op = {"minus": "difference", "and": "intersect"}.get(val, val)
                    continue
                if kind == "sym" and val == "(":
                    group = _parse_layout_rest(tok, lineno)
                elif kind == "id":
                    group = [val]
                else:
                    raise SheetError([Diagnostic("SYNTAX", f"布局中出现意外符号 {val!r}", lineno)])
                for i, ref in enumerate(group):
                    refs.append(ref)
                    if has_base:
                        ops.append(pending_op if i == 0 else "union")
                    else:
                        has_base = True
                pending_op = "union"
            if not refs:
                raise SheetError([Diagnostic("SYNTAX", "布局表达式为空", lineno)])
            if lname in layouts:
                raise SheetError([Diagnostic("DUPLICATE", f"布局 {lname} 重复声明", lineno)])
            layouts[lname] = LayoutDecl(lname, refs, ops, lineno)
            order.append(("layout", lname))
        else:
            raise SheetError([Diagnostic("SYNTAX", f"未知关键字 {keyword!r}", lineno)])
    sheet = Sheet(name, params, shapes, instances, layouts, order)
    _validate(sheet)
    return sheet


def _parse_layout_rest(tok: _Tokens, lineno: int) -> list[str]:
    """已经吞掉左括号；读逗号并列的引用，按 union 处理。"""
    refs = [tok.expect("id")]
    while tok.accept("sym", ","):
        refs.append(tok.expect("id"))
    tok.expect("sym", ")")
    return refs


def _parse_coord_list(tok: _Tokens, n: int, lineno: int) -> list[Expr]:
    tok.expect("sym", "(")
    coords = [_parse_expr(tok)]
    for _ in range(n - 1):
        tok.expect("sym", ",")
        coords.append(_parse_expr(tok))
    tok.expect("sym", ")")
    return coords


def _parse_transforms(tok: _Tokens, lineno: int) -> list[tuple]:
    out: list[tuple] = []
    while tok.peek()[0] == "id" and tok.peek()[1] in ("rotate", "translate", "move", "at"):
        word = tok.next()[1]
        if word == "rotate":
            deg = _parse_expr(tok)
            tok.expect("id", "about")
            about = _parse_coord_list(tok, 2, lineno)
            out.append(("rotate", deg, about[0], about[1]))
        else:
            if word == "at":
                tok.expect("sym", "(")
                dx = _parse_expr(tok)
                tok.expect("sym", ",")
                dy = _parse_expr(tok)
                tok.expect("sym", ")")
            else:
                dx, dy = _parse_coord_list(tok, 2, lineno)
            out.append(("translate", dx, dy))
    return out


def _validate(sheet: Sheet):
    diags = []
    for decl in sheet.instances.values():
        if decl.shape not in sheet.shapes:
            diags.append(Diagnostic("SHAPE_UNKNOWN", f"实例 {decl.name} 引用了未声明形状 {decl.shape!r}",
                                    decl.line))
    for name, layout in sheet.layouts.items():
        for ref in layout.refs:
            if ref not in sheet.instances and ref not in sheet.shapes and ref not in sheet.layouts:
                diags.append(Diagnostic("REF_UNKNOWN", f"布局 {name} 引用了未知名称 {ref!r}", layout.line))
    for name, shape in sheet.shapes.items():
        for tr in shape.transforms:
            if tr[0] == "rotate" and isinstance(tr[1], Expr) and not tr[1].params():
                try:
                    deg = tr[1].evaluate({})
                except Exception:
                    continue
                if abs(deg / 90 - round(deg / 90)) > 1e-9:
                    diags.append(Diagnostic(
                        "ROTATION_AXIS", f"形状 {name} 的旋转 {deg:g}° 不是 90° 的整数倍；"
                        "直角网格无法精确表示斜边", shape.line))
        if shape.kind == "poly" and shape.keeps:
            for keep in shape.keeps:
                diags.append(Diagnostic("LABEL_POLY", "poly 形状暂不支持边标记，请用 box", keep.line,
                                        severity="warning"))
    if diags:
        errors = [d for d in diags if d.severity == "error"]
        if errors:
            raise SheetError(diags)
    return diags


# --------------------------------------------------------------------------- resolution

@dataclass
class ResolvedLabel:
    instance: str
    shape: str
    side: str
    a: Point
    b: Point
    line: int

    @property
    def midpoint(self) -> Point:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)


@dataclass
class SourceEdge:
    instance: str
    shape: str
    side: str
    a: Point
    b: Point
    line: int

    @property
    def midpoint(self) -> Point:
        return ((self.a[0] + self.b[0]) / 2, (self.a[1] + self.b[1]) / 2)

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)


@dataclass
class ResolvedInstance:
    name: str
    shape: str
    line: int
    rects: list[Rect]
    source_edges: list[SourceEdge]
    labels: list[ResolvedLabel]

    @property
    def corners(self) -> list[Point]:
        pts = []
        for r in self.rects:
            pts.extend(r.corners())
        return pts

    def bbox(self):
        if not self.rects:
            return None
        return (min(r.x0 for r in self.rects), min(r.y0 for r in self.rects),
                max(r.x1 for r in self.rects), max(r.y1 for r in self.rects))


def _apply_transforms(p: Point, transforms: list[tuple], env) -> Point:
    for tr in transforms:
        if tr[0] == "translate":
            p = (p[0] + tr[1].evaluate(env), p[1] + tr[2].evaluate(env))
        elif tr[0] == "rotate":
            deg = tr[1].evaluate(env)
            about = (tr[2].evaluate(env), tr[3].evaluate(env))
            p = rotate_point(p, deg, about)
    return p


def _box_corners(x0, y0, x1, y1) -> list[Point]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _rectilinear_cells(points: list[Point], src_shape: str) -> list[Rect]:
    xs = sorted({round(p[0], 9) for p in points})
    ys = sorted({round(p[1], 9) for p in points})
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx = (xs[i] + xs[i + 1]) / 2
            cy = (ys[j] + ys[j + 1]) / 2
            if _point_in_polygon((cx, cy), points):
                cells.append(Rect(xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return cells


def _point_in_polygon(p: Point, poly: list[Point]) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > p[1]) != (y2 > p[1]):
            xin = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1)
            if xin > p[0]:
                inside = not inside
    return inside


def resolve_instance(sheet: Sheet, inst: InstanceDecl, env) -> ResolvedInstance:
    if inst.shape not in sheet.shapes:
        raise SheetError([Diagnostic("SHAPE_UNKNOWN", f"未声明形状 {inst.shape!r}", inst.line)])
    shape = sheet.shapes[inst.shape]
    transforms = shape.transforms + inst.transforms
    diags: list[Diagnostic] = []
    for tr in transforms:
        if tr[0] == "rotate":
            deg = tr[1].evaluate(env)
            if abs(deg / 90 - round(deg / 90)) > 1e-9:
                diags.append(Diagnostic("ROTATION_AXIS",
                                        f"实例 {inst.name} 需要 {deg:g}° 旋转；当前网格只支持直角",
                                        tr[1].line or inst.line))
    if diags:
        raise SheetError(diags)
    if shape.kind == "box":
        x0, y0, x1, y1 = (e.evaluate(env) for e in shape.coords)
        if x1 - x0 <= 1e-9 or y1 - y0 <= 1e-9:
            raise SheetError([Diagnostic("EMPTY_SHAPE",
                                         f"形状 {shape.name} 退化：宽高必须为正", shape.line)])
        local_corners = _box_corners(x0, y0, x1, y1)
        world = [_apply_transforms(p, transforms, env) for p in local_corners]
        rects = _rectilinear_cells(world, shape.name)
        if len(rects) != 1:
            # 90° 旋转后仍然是矩形；这里只可能在数值误差下失败
            rects = [Rect(min(p[0] for p in world), min(p[1] for p in world),
                          max(p[0] for p in world), max(p[1] for p in world))]
        sides = {
            "bottom": (local_corners[0], local_corners[1]),
            "right": (local_corners[1], local_corners[2]),
            "top": (local_corners[2], local_corners[3]),
            "left": (local_corners[3], local_corners[0]),
        }
        source_edges = []
        for side in SIDES:
            a, b = sides[side]
            source_edges.append(SourceEdge(inst.name, shape.name, side,
                                           _apply_transforms(a, transforms, env),
                                           _apply_transforms(b, transforms, env), shape.line))
        labels = []
        for keep in shape.keeps:
            range_lo = keep.lo.evaluate(env)
            range_hi = keep.hi.evaluate(env)
            a, b = sides[keep.side]
            # 范围始终沿形状自身的 +x / +y 轴，从最小角点量起：
            # bottom/top 量 x，left/right 量 y。这样声明里的 [4,8] 就是「x 从 4 到 8」。
            if keep.side in ("bottom", "top"):
                axis_min = min(a[0], b[0])
                p = (axis_min + min(range_lo, range_hi), a[1])
                q = (axis_min + max(range_lo, range_hi), a[1])
                travel_negative = b[0] < a[0]
            else:
                axis_min = min(a[1], b[1])
                p = (a[0], axis_min + min(range_lo, range_hi))
                q = (a[0], axis_min + max(range_lo, range_hi))
                travel_negative = b[1] < a[1]
            # 标签方向跟随该边的行进方向（角点顺序），便于与最终边界同向匹配
            if travel_negative:
                p, q = q, p
            p = _apply_transforms(p, transforms, env)
            q = _apply_transforms(q, transforms, env)
            if math.dist(p, q) <= 1e-9:
                diags.append(Diagnostic("LABEL_EMPTY", f"保留边 {keep.side} 的范围为空", keep.line,
                                        severity="warning"))
                continue
            labels.append(ResolvedLabel(inst.name, shape.name, keep.side, p, q, keep.line))
        return ResolvedInstance(inst.name, shape.name, inst.line, rects, source_edges, labels)
    else:
        pts = [(shape.coords[i].evaluate(env), shape.coords[i + 1].evaluate(env))
               for i in range(0, len(shape.coords), 2)]
        world = [_apply_transforms(p, transforms, env) for p in pts]
        rects = _rectilinear_cells(world, shape.name)
        edges = []
        for i in range(len(world)):
            a, b = world[i], world[(i + 1) % len(world)]
            if math.dist(a, b) > 1e-9:
                edges.append(SourceEdge(inst.name, shape.name, f"edge{i}", a, b, shape.line))
        return ResolvedInstance(inst.name, shape.name, inst.line, rects, edges, [])


def _coord_exprs_local(shape: ShapeDecl, inst: InstanceDecl):
    """返回 [(顶点名, x 的线性表达式, y 的线性表达式)]，已叠加实例变换。

    只支持 90° 整数倍旋转；除此之外返回 None。
    """
    if shape.kind == "box":
        x0, y0, x1, y1 = shape.coords
        pts = [("v0", x0, y0), ("v1", x1, y0), ("v2", x1, y1), ("v3", x0, y1)]
    else:
        pts = [(f"v{i}", shape.coords[2 * i], shape.coords[2 * i + 1])
               for i in range(len(shape.coords) // 2)]
    for tr in shape.transforms + inst.transforms:
        if tr[0] == "translate":
            dx, dy = tr[1], tr[2]
            pts = [(n, Expr("add", (px, dx), line=dx.line), Expr("add", (py, dy), line=dy.line))
                   for n, px, py in pts]
        elif tr[0] == "rotate":
            deg = tr[1]
            if deg.params():
                return None
            angle = deg.evaluate({})
            k = int(round(angle / 90)) % 4
            if abs(angle - k * 90) > 1e-9:
                return None
            ax, ay = tr[2], tr[3]
            if k == 0:
                continue
            new = []
            for n, px, py in pts:
                dx = Expr("sub", (px, ax))
                dy = Expr("sub", (py, ay))
                if k == 1:
                    nx = Expr("sub", (ax, dy))
                    ny = Expr("add", (ay, dx))
                elif k == 2:
                    nx = Expr("sub", (ax, dx))
                    ny = Expr("sub", (ay, dy))
                else:
                    nx = Expr("add", (ax, dy))
                    ny = Expr("sub", (ay, dx))
                new.append((n, nx, ny))
            pts = new
    return pts


def all_instances(sheet: Sheet) -> dict[str, InstanceDecl]:
    """显式实例，加上被布局直接引用的形状名（视为同名实例）。"""
    out = dict(sheet.instances)
    for layout in sheet.layouts.values():
        for ref in layout.refs:
            if ref in sheet.shapes and ref not in out:
                out[ref] = InstanceDecl(ref, ref, [], layout.line)
    return out
