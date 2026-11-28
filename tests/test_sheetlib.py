"""编译、预览、路径模拟的回归测试。"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

from sheetlib import (SheetError, Target, compile_source, describe_point,
                      format_path, format_preview, format_trace, generate_path,
                      parse_source, trace_segment)
from sheetlib.compiler import analyze_topology, pair_relation, parameter_samples, snapshot
from sheetlib.language import InstanceDecl, resolve_instance
from sheetlib.pathing import _point_seg_distance

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"

TRAY_SRC = """
param shift : mm in [0,2]
shape base = box(0,0,12,8) keep edge bottom range [4,8]
shape opening = box(9+shift,6,11+shift,7)
shape tab = box(12,2,15,6)
shape brace = box(3,0,9,2) rotate 0 about (6,1)
layout tray = union(base,tab) difference opening
"""

# 没有 brace 时 base.bottom 是一整段，便于检查共边与反向重合。
PLAIN_SRC = """
param shift : mm in [0,2]
shape base = box(0,0,12,8) keep edge bottom range [4,8]
shape opening = box(9+shift,6,11+shift,7)
shape tab = box(12,2,15,6)
layout tray = union(base,tab) difference opening
"""


def load(name):
    return (INPUTS / "designs" / name).read_text(encoding="utf-8")


def loose(snap=0.0):
    return Target("loose", snap, 0.5, 100.0)


class LanguageTest(unittest.TestCase):
    def test_params_and_shapes(self):
        sheet = parse_source(TRAY_SRC)
        self.assertEqual(list(sheet.params), ["shift"])
        self.assertEqual(sheet.params["shift"].lo, 0.0)
        self.assertEqual(sheet.params["shift"].hi, 2.0)
        self.assertIn("base", sheet.shapes)
        self.assertEqual(sheet.layouts["tray"].ops, ["union", "difference"])

    def test_param_range_is_enforced(self):
        sheet = parse_source(TRAY_SRC)
        with self.assertRaises(SheetError) as ctx:
            sheet.parse_env({"shift": 3})
        self.assertEqual(ctx.exception.diagnostics[0].code, "PARAM_RANGE")

    def test_unknown_param(self):
        sheet = parse_source(TRAY_SRC)
        with self.assertRaises(SheetError):
            compile_source(sheet=sheet, params={"nope": 1})

    def test_bad_rotation_is_rejected(self):
        src = "shape a = box(0,0,1,1) rotate 45 about (0,0)\nlayout l = a\n"
        with self.assertRaises(SheetError) as ctx:
            compile_source(src)
        self.assertEqual(ctx.exception.diagnostics[0].code, "ROTATION_AXIS")

    def test_syntax_error_has_line(self):
        src = "param p : mm in [0,1]\nshape a box(0,0,1,1)\n"
        with self.assertRaises(SheetError) as ctx:
            parse_source(src, "bad.sheet")
        self.assertEqual(ctx.exception.diagnostics[0].line, 2)

    def test_poly_and_place(self):
        src = """
shape l = poly (0,0),(4,0),(4,2),(2,2),(2,4),(0,4)
shape core = box(1,1,2,2)
place l as arm at (10,0) rotate 90 about (10,0)
layout out = union(arm,core)
"""
        c = compile_source(src, name="poly", snap=0.0)
        self.assertAlmostEqual(c.area, 12 + 1)
        self.assertEqual(c.component_count(), 2)


class BoundaryTest(unittest.TestCase):
    def test_tray_shift_regions(self):
        sheet = parse_source(TRAY_SRC)
        at0 = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        at1 = compile_source(sheet=sheet, params={"shift": 1}, snap=0.0)
        at15 = compile_source(sheet=sheet, params={"shift": 1.5}, snap=0.0)
        self.assertEqual(at0.loop_count(), 2)      # 开口是内部孔
        self.assertEqual(at1.loop_count(), 1)      # 开口贴到边界，孔消失
        self.assertEqual(at15.loop_count(), 1)     # 开口穿过实例边界
        self.assertEqual(at0.component_count(), 1)
        self.assertEqual(at15.component_count(), 1)

    def test_shared_edge_is_not_a_boundary(self):
        sheet = parse_source(PLAIN_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        x12 = [bp for bp in c.boundary if abs(bp.a[0] - 12) < 1e-9 and abs(bp.b[0] - 12) < 1e-9]
        # base.right 只在 (12,0)-(12,2) 与 (12,7)-(12,8) 露出；共边不出现
        lengths = sorted(round(bp.length, 6) for bp in x12)
        # 开口把 base.right 切成 (12,0)-(12,2) 与 (12,6)-(12,8)；中间的 (12,2)-(12,6) 与 tab 共边
        self.assertEqual(lengths, [2.0, 2.0])
        self.assertFalse(any({bp.a, bp.b} == {(12.0, 2.0), (12.0, 6.0)} for bp in c.boundary))

    def test_reversed_overlap_cancels_and_is_classified(self):
        # 两个左右相邻的矩形：a 的右边与 b 的左边同位置、方向相反。
        src = """
shape a = box(0,0,4,4)
shape b = box(4,0,8,4)
layout joined = union(a,b)
"""
        sheet = parse_source(src)
        c = compile_source(sheet=sheet, name="joined", snap=0.0)
        self.assertEqual(c.component_count(), 1)
        # 反向重合被抵消，x=4 不出现在最终边界上
        self.assertFalse(any(abs(bp.a[0] - 4) < 1e-9 and abs(bp.b[0] - 4) < 1e-9
                             for bp in c.boundary))
        ra = resolve_instance(sheet, InstanceDecl("a", "a", [], 1), {}).rects
        rb = resolve_instance(sheet, InstanceDecl("b", "b", [], 2), {}).rects
        rel, detail = pair_relation(ra, rb)
        self.assertEqual(rel, "reversed-edge")
        self.assertAlmostEqual(detail["reversed_len"], 4.0)

    def test_cut_edges_record_cut_tags(self):
        sheet = parse_source(PLAIN_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        cut = [bp for bp in c.boundary
               if any(t.kind in ("cut", "cut-same") for t in bp.tags)]
        self.assertEqual(len(cut), 4)
        self.assertEqual({round(bp.length, 6) for bp in cut}, {1.0, 2.0})
        for bp in cut:
            self.assertTrue(all(t.instance == "opening" for t in bp.tags
                                if t.kind in ("cut", "cut-same")))

    def test_keep_label_survives_boolean(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        kept = [bp for bp in c.boundary if bp.kept]
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].a, (4.0, 0.0))
        self.assertEqual(kept[0].b, (8.0, 0.0))
        label = c.labels[0]
        self.assertEqual(label.status, "on-boundary")
        self.assertAlmostEqual(label.covered, 4.0)

    def test_keep_label_removed_by_cut_is_explained(self):
        src = """
shape base = box(0,0,12,8) keep edge bottom range [9,11]
shape opening = box(9,0,11,1)
layout tray = base difference opening
"""
        c = compile_source(src, name="cut-keep", snap=0.0)
        label = c.labels[0]
        self.assertEqual(label.status, "not-on-boundary")
        self.assertAlmostEqual(label.covered, 0.0)
        self.assertTrue(any("未完整落在边界上" in line for line in c.differences))

    def test_keep_label_follows_rotation_and_placement(self):
        src = """
shape base = box(0,0,10,6) keep edge top range [2,8]
shape hook = box(0,0,2,2) keep edge left range [0,1]
place base as plate at (0,0)
place hook as arm at (10,0) rotate 90 about (10,0)
layout tray = union(plate,arm)
"""
        c = compile_source(src, name="placed", snap=0.0)
        sides = {ls.side for ls in c.labels}
        self.assertEqual(sides, {"top", "left"})
        self.assertTrue(all(ls.status == "on-boundary" for ls in c.labels))
        # 旋转后 hook 的 left 边变成水平段 (9,0)-(10,0)
        arm = [ls for ls in c.labels if ls.instance == "arm"][0]
        self.assertAlmostEqual(arm.a[1], 0.0)
        self.assertAlmostEqual(arm.b[1], 0.0)

    def test_partial_keep_label_after_cut(self):
        src = """
shape base = box(0,0,12,8) keep edge bottom range [2,10]
shape notch = box(5,0,7,2)
layout cut = base difference notch
"""
        c = compile_source(src, name="partial", snap=0.0)
        label = c.labels[0]
        self.assertEqual(label.status, "partially-on-boundary")
        self.assertAlmostEqual(label.covered, 6.0)
        self.assertEqual(len(label.fragment_keys), 2)
        kept = sorted((bp.a, bp.b) for bp in c.boundary if bp.kept)
        self.assertEqual(kept, [((2.0, 0.0), (5.0, 0.0)), ((7.0, 0.0), (10.0, 0.0))])

    def test_point_contact_stays_two_components(self):
        sheet = parse_source(load("point-only.sheet"))
        for snap in (0.0, 0.05, 0.5):
            c = compile_source(sheet=sheet, name="point-only", snap=snap)
            self.assertEqual(c.component_count(), 2, f"snap={snap}")
        self.assertEqual(c.loop_count(), 2)

    def test_shared_edge_merges_components(self):
        c = compile_source(load("point-only.sheet"))
        self.assertEqual(c.component_count(), 2)
        src = """
shape main = box(0,0,4,4)
shape tab = box(4,0,6,2)
layout plate = union(main,tab)
"""
        merged = compile_source(src, name="shared", snap=0.0)
        self.assertEqual(merged.component_count(), 1)
        self.assertEqual(merged.loop_count(), 1)


class TopologyTest(unittest.TestCase):
    def test_invariant_vs_degenerate(self):
        sheet = parse_source(TRAY_SRC)
        report = analyze_topology(sheet, "tray", snap=0.0)
        self.assertEqual(report.mode, "exhaustive")
        self.assertIn("连通区域数 = 1", report.invariants)
        self.assertTrue(any("仅点接触" in d["kind"] and "shift=1" in d["at"]
                            for d in report.degeneracies))
        self.assertTrue(any(d["lines"] for d in report.degeneracies))
        self.assertTrue(report.sensitivity)
        self.assertEqual(report.sensitivity[0]["param"], "shift")

    def test_loop_count_is_region_not_degenerate(self):
        sheet = parse_source(TRAY_SRC)
        report = analyze_topology(sheet, "tray", snap=0.0)
        regions = {r["kind"] for r in report.regions}
        self.assertIn("闭合环数 = 1", regions)
        self.assertIn("闭合环数 = 2", regions)
        self.assertFalse(any("闭合环" in d["kind"] for d in report.degeneracies))

    def test_near_critical_size_is_region_not_degenerate(self):
        sheet = parse_source(TRAY_SRC)
        report = analyze_topology(sheet, "tray", snap=0.0)
        region_values = {(r["kind"], r["at"]) for r in report.regions}
        self.assertIn(("tab 与 opening 不相交", "shift=0"), region_values)
        self.assertIn(("tab 与 opening 同位置反向重合", "shift=2"), region_values)
        degenerate_values = {d["kind"] for d in report.degeneracies}
        self.assertEqual(degenerate_values, {"tab 与 opening 仅点接触"})
        # 每个退化条目都指回具体声明行与参数取值
        for item in report.degeneracies:
            self.assertTrue(item["lines"])
            self.assertEqual(item["params"], {"shift": 1.0})

    def test_two_parameters_use_grid(self):
        src = """
param w : mm in [1,9]
param h : mm in [1,3]
shape main = box(0,0,10,4)
shape hole = box(1,1,w+1,h+1)
layout plate = main difference hole
"""
        sheet = parse_source(src)
        report = analyze_topology(sheet, "plate", snap=0.0)
        self.assertEqual(report.mode, "exhaustive")
        kinds = {d["kind"] for d in report.degeneracies}
        self.assertIn("闭合环数 = 1", kinds)

    def test_critical_samples_are_marked(self):
        sheet = parse_source(TRAY_SRC)
        samples, critical, mode = parameter_samples(sheet, "tray")
        values = {}
        for s in samples:
            key = round(s["env"]["shift"], 3)
            # 临界样本优先，避免被邻近的 1.0002 / 0.9998 覆盖
            if key not in values or s["critical"]:
                values[key] = s
        self.assertTrue(values[1.0]["critical"])
        self.assertFalse(values[0.5]["critical"])
        self.assertIn(1.0, [v for v in values])


class PathTest(unittest.TestCase):
    def test_loose_trials_are_deliverable(self):
        sheet = parse_source(TRAY_SRC)
        for shift in (0, 1, 1.5):
            c = compile_source(sheet=sheet, params={"shift": shift}, snap=0.05)
            result = generate_path(c, loose(0.05))
            self.assertTrue(result.feasible, f"shift={shift}: {result.violations}")
            self.assertTrue(all(check.passed for check in result.checks))

    def test_rigid_target_is_infeasible_with_reasons(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.02)
        rigid = Target("rigid", 0.02, 2.4, 75.0)
        result = generate_path(c, rigid)
        self.assertFalse(result.feasible)
        kinds = {v.kind for v in result.violations}
        self.assertIn("max_turn", kinds)
        self.assertIn("min_segment", kinds)
        names = {n for v in result.violations for n in v.instances}
        self.assertTrue({"base", "tab"} & names)
        self.assertTrue(all(v.primary for v in result.violations))
        actions = {r.action for r in result.remedies}
        self.assertIn("target", actions)
        self.assertIn("resize", actions)
        # 预览仍然可用
        preview = format_preview(c, canvas=False)
        self.assertIn("轮廓", preview)

    def test_near_tolerance_gap_keeps_precise_geometry(self):
        sheet = parse_source(PLAIN_SRC)
        # 开口右缘距 base 右边 0.03 mm：小于吸附 0.05，但不能被吸成贴边
        c = compile_source(sheet=sheet, params={"shift": 0.97}, snap=0.05)
        self.assertEqual(c.loop_count(), 2)
        self.assertTrue(any(abs(bp.a[0] - 11.97) < 1e-9 or abs(bp.b[0] - 11.97) < 1e-9
                            for bp in c.boundary))
        codes = {d.code for d in c.diagnostics}
        self.assertIn("TOLERANCE_MERGE", codes)
        result = generate_path(c, loose(0.05))
        self.assertTrue(result.feasible)
        # 预览保持精确坐标
        self.assertIn("11.97", format_preview(c, canvas=False))

    def test_keep_edge_not_cut(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 1}, snap=0.05)
        result = generate_path(c, loose(0.05))
        keep_points = [(4.0, 0.0), (8.0, 0.0)]
        for seg in result.segments:
            mid = seg.midpoint
            self.assertFalse(4.0 < mid[0] < 8.0 and abs(mid[1]) < 1e-9,
                             f"切到保留边：{seg.a}->{seg.b}")
        self.assertAlmostEqual(result.kept_length(), 4.0)

    def test_shared_edge_not_traversed_twice(self):
        c = compile_source(load("point-only.sheet"), name="point-only", snap=0.05)
        result = generate_path(c, loose(0.05))
        keys = [((round(s.a[0], 6), round(s.a[1], 6)), (round(s.b[0], 6), round(s.b[1], 6)))
                for s in result.segments]
        undirected = {tuple(sorted(k)) for k in keys}
        self.assertEqual(len(undirected), len(keys))

    def test_closed_loop_orientation(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        result = generate_path(c, loose(0.0))
        self.assertEqual({loop.orientation for loop in result.loops}, {"outer", "hole"})
        self.assertTrue(all(loop.material_left for loop in result.loops))
        hole = [loop for loop in result.loops if loop.orientation == "hole"][0]
        self.assertLess(hole.signed_area, 0)

    def test_segment_trace_points_back_to_sources(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 1.5}, snap=0.0)
        result = generate_path(c, loose(0.0))
        # 找一条由差集切出的段
        cut_idx = next(s.index for s in result.segments
                       if any(t.kind in ("cut", "cut-same") for t in s.tags))
        traced = trace_segment(result, cut_idx)
        self.assertTrue(traced["sources"])
        self.assertTrue(any(row["instance"] == "opening" for row in traced["sources"]))
        self.assertTrue(any("差集" in row["meaning"] for row in traced["sources"]))
        # 找一条源边
        src_idx = next(s.index for s in result.segments
                       if any(t.kind == "source" for t in s.tags))
        traced = trace_segment(result, src_idx)
        self.assertTrue(any(row["line"] for row in traced["sources"]))
        self.assertIn("外环", "".join(traced["notes"]))

    def test_diff_reports_uncovered_keep(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 1}, snap=0.0)
        result = generate_path(c, loose(0.0))
        rows = result.diff()
        self.assertTrue(any("未切保留边" in row for row in rows))

    def test_point_query(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        info = describe_point(c, 12, 6)
        self.assertEqual(info["location"], "vertex")
        self.assertEqual(len(info["pieces"]), 2)
        self.assertEqual(describe_point(c, 20, 20)["location"], "outside")

    def test_preview_marks_degenerate(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 1}, snap=0.0)
        text = format_preview(c, canvas=False)
        self.assertIn("拓扑退化", text)
        self.assertIn("仅点接触", text)

    def test_trace_text_mentions_loop(self):
        sheet = parse_source(TRAY_SRC)
        c = compile_source(sheet=sheet, params={"shift": 0}, snap=0.0)
        result = generate_path(c, loose(0.0))
        text = format_trace(result, 0)
        self.assertIn("源边贡献", text)
        self.assertIn("所属环", text)


class ScenarioFileTest(unittest.TestCase):
    def test_requests_file_compiles(self):
        requests = json.loads((INPUTS / "requests.json").read_text(encoding="utf-8"))
        sheet = parse_source(load("tray.sheet"))
        targets = json.loads((INPUTS / "mock-targets.json").read_text(encoding="utf-8"))
        for trial in requests["trials"]:
            params = {k: v for k, v in trial.items() if k not in ("id", "target")}
            c = compile_source(sheet=sheet, params=params, snap=0.05)
            target = Target.from_dict(trial["target"], targets[trial["target"]])
            result = generate_path(c, target)
            if trial["id"] == "unavailable":
                self.assertFalse(result.feasible)
            else:
                self.assertTrue(result.feasible, trial["id"])

    def test_cli_preview_and_path(self):
        run = subprocess.run([sys.executable, str(ROOT / "sheetc.py"), "preview",
                              str(INPUTS / "designs" / "tray.sheet"),
                              "--set", "shift=1", "--no-canvas"],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("闭合环 1", run.stdout)
        run = subprocess.run([sys.executable, str(ROOT / "sheetc.py"), "path",
                              str(INPUTS / "designs" / "tray.sheet"),
                              "--set", "shift=0", "--target", "loose",
                              "--targets", str(INPUTS / "mock-targets.json")],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("结果 ok", run.stdout)

    def test_cli_infeasible_exit_code(self):
        run = subprocess.run([sys.executable, str(ROOT / "sheetc.py"), "path",
                              str(INPUTS / "designs" / "tray.sheet"),
                              "--set", "shift=0", "--target", "rigid",
                              "--targets", str(INPUTS / "mock-targets.json")],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 3)
        self.assertIn("判断建议", run.stdout)

    def test_cli_trace(self):
        run = subprocess.run([sys.executable, str(ROOT / "sheetc.py"), "trace",
                              str(INPUTS / "designs" / "tray.sheet"),
                              "--set", "shift=0", "--target", "loose",
                              "--targets", str(INPUTS / "mock-targets.json"),
                              "--segment", "0"],
                             capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("源边贡献", run.stdout)


if __name__ == "__main__":
    unittest.main()
