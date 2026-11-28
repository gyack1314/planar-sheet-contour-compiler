"""诊断信息。每条都带源文件与行号，便于把问题指回声明位置。"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Diagnostic:
    code: str
    message: str
    line: int | None = None
    severity: str = "error"
    detail: dict = field(default_factory=dict)

    def where(self, name: str = "") -> str:
        if self.line is None:
            return name or "<源>"
        prefix = f"{name}:" if name else ""
        return f"{prefix}{self.line}"

    def render(self, name: str = "") -> str:
        label = {"error": "错误", "warning": "警告", "note": "说明"}.get(self.severity, self.severity)
        head = f"{self.where(name)}: {label} [{self.code}] {self.message}"
        if self.detail:
            head += "\n    " + "；".join(f"{k}={v}" for k, v in self.detail.items())
        return head


class SheetError(Exception):
    """源码无法解析或语义不成立。携带全部诊断。"""

    def __init__(self, diagnostics: list[Diagnostic]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"第 {first.line} 行：{first.message}" if first.line else first.message)

    def render(self, name: str = "") -> str:
        return "\n".join(d.render(name) for d in self.diagnostics)
