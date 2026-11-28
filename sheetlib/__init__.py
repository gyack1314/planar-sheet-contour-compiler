"""平板纸样语言的编译、纸样输出与路径模拟（本地演练用）。

公开入口：

    compile_source(text, ...)        -> CompiledSheet
    generate_path(compiled, target)  -> PathResult
    format_preview / format_path     -> 可核对的文本

坐标单位为 mm，全部为浮点。
"""
from .errors import SheetError, Diagnostic
from .language import Sheet, parse_source
from .compiler import CompiledSheet, compile_source, analyze_topology, describe_point
from .pathing import PathResult, Target, generate_path, trace_segment
from .report import (format_preview, format_path, format_trace, format_point,
                     format_diagnostics, trial_json)

__all__ = [
    "SheetError",
    "Diagnostic",
    "Sheet",
    "parse_source",
    "CompiledSheet",
    "compile_source",
    "analyze_topology",
    "describe_point",
    "PathResult",
    "Target",
    "generate_path",
    "trace_segment",
    "format_preview",
    "format_path",
    "format_trace",
    "format_point",
    "format_diagnostics",
    "trial_json",
]
