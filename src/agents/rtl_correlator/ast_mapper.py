"""
RTL AST Mapper — pyverilog-based RTL source code analysis.

Uses pyverilog to parse Verilog/SystemVerilog files into an AST,
then provides utilities to:
- Extract module hierarchy
- Map signal/module names to file + line number
- Extract code snippets around identified fault locations
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ModuleInfo:
    """Information about a parsed Verilog module."""

    name: str
    file_path: str
    start_line: int
    end_line: int
    ports: List[str] = field(default_factory=list)
    signals: List[str] = field(default_factory=list)
    submodules: List[str] = field(default_factory=list)


@dataclass
class SignalLocation:
    """A signal's location in RTL source code."""

    signal_name: str
    module_name: str
    file_path: str
    line_number: int
    code_snippet: str
    context: str = ""  # "declaration", "assignment", "always_block", etc.


class ASTMapper:
    """
    Maps error-referenced signals/modules to RTL source locations
    using pyverilog AST analysis.
    """

    def __init__(self, rtl_paths: List[str]):
        """
        Initialize the AST mapper with RTL file paths.

        Args:
            rtl_paths: List of Verilog/SystemVerilog file paths.
        """
        self.rtl_paths = rtl_paths
        self.modules: Dict[str, ModuleInfo] = {}
        self.signal_index: Dict[str, List[SignalLocation]] = {}
        self._parsed = False

    def parse(self) -> None:
        """Parse all RTL files and build the module/signal index."""
        if self._parsed:
            return

        for rtl_path in self.rtl_paths:
            try:
                self._parse_file(rtl_path)
            except Exception as e:
                logger.error(f"Failed to parse RTL file {rtl_path}: {e}")

        self._parsed = True
        logger.info(
            f"AST Mapper: parsed {len(self.modules)} modules, "
            f"{len(self.signal_index)} unique signals"
        )

    def _parse_file(self, filepath: str) -> None:
        """
        Parse a single Verilog file using pyverilog.

        Falls back to regex-based parsing if pyverilog fails.
        """
        try:
            from pyverilog.vparser.parser import parse as pyverilog_parse

            ast, _ = pyverilog_parse(
                [filepath],
                preprocess_include=[],
                preprocess_define=[],
            )
            self._walk_ast(ast, filepath)
        except ImportError:
            logger.warning("pyverilog not available — falling back to regex parsing")
            self._parse_file_regex(filepath)
        except Exception as e:
            logger.warning(f"pyverilog parse failed for {filepath}: {e}, using regex fallback")
            self._parse_file_regex(filepath)

    def _walk_ast(self, ast, filepath: str) -> None:
        """Walk pyverilog AST to extract module and signal info."""
        try:
            from pyverilog.vparser.ast import (
                ModuleDef,
                Input,
                Output,
                Inout,
                Wire,
                Reg,
                InstanceList,
            )

            description = ast.children()[0]
            for definition in description.children():
                if isinstance(definition, ModuleDef):
                    mod_info = ModuleInfo(
                        name=definition.name,
                        file_path=filepath,
                        start_line=getattr(definition, "lineno", 0),
                        end_line=getattr(definition, "end_lineno", 0),
                    )

                    # Walk module items for ports, signals, instances
                    for item in definition.children():
                        for child in self._flatten_children(item):
                            if isinstance(child, (Input, Output, Inout)):
                                port_name = child.name if hasattr(child, "name") else str(child)
                                mod_info.ports.append(str(port_name))
                                self._index_signal(
                                    str(port_name), definition.name, filepath,
                                    getattr(child, "lineno", 0), "port"
                                )
                            elif isinstance(child, (Wire, Reg)):
                                sig_name = child.name if hasattr(child, "name") else str(child)
                                mod_info.signals.append(str(sig_name))
                                self._index_signal(
                                    str(sig_name), definition.name, filepath,
                                    getattr(child, "lineno", 0), "declaration"
                                )
                            elif isinstance(child, InstanceList):
                                for inst in child.children():
                                    mod_info.submodules.append(str(inst.module))

                    self.modules[definition.name] = mod_info

        except Exception as e:
            logger.warning(f"AST walk failed: {e}")

    def _flatten_children(self, node):
        """Recursively flatten AST children."""
        yield node
        if hasattr(node, "children"):
            for child in node.children():
                yield from self._flatten_children(child)

    def _parse_file_regex(self, filepath: str) -> None:
        """Regex-based fallback parser for Verilog files."""
        import re

        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except FileNotFoundError:
            logger.error(f"RTL file not found: {filepath}")
            return

        module_pattern = re.compile(r"^\s*module\s+(\w+)")
        endmodule_pattern = re.compile(r"^\s*endmodule")
        port_pattern = re.compile(r"^\s*(?:input|output|inout)\s+.*?(\w+)\s*[;,\)]")
        signal_pattern = re.compile(r"^\s*(?:wire|reg|logic)\s+.*?(\w+)\s*;")

        current_module = None
        mod_start = 0

        for i, line in enumerate(lines):
            # Module start
            m = module_pattern.match(line)
            if m:
                current_module = m.group(1)
                mod_start = i + 1
                self.modules[current_module] = ModuleInfo(
                    name=current_module,
                    file_path=filepath,
                    start_line=i + 1,
                    end_line=0,
                )

            # Module end
            if endmodule_pattern.match(line) and current_module:
                self.modules[current_module].end_line = i + 1
                current_module = None

            # Ports and signals
            if current_module:
                pm = port_pattern.match(line)
                if pm:
                    self.modules[current_module].ports.append(pm.group(1))
                    self._index_signal(pm.group(1), current_module, filepath, i + 1, "port")

                sm = signal_pattern.match(line)
                if sm:
                    self.modules[current_module].signals.append(sm.group(1))
                    self._index_signal(sm.group(1), current_module, filepath, i + 1, "declaration")

    def _index_signal(
        self, signal_name: str, module_name: str,
        file_path: str, line_number: int, context: str,
    ) -> None:
        """Add a signal to the search index."""
        snippet = self._get_snippet(file_path, line_number)
        loc = SignalLocation(
            signal_name=signal_name,
            module_name=module_name,
            file_path=file_path,
            line_number=line_number,
            code_snippet=snippet,
            context=context,
        )
        self.signal_index.setdefault(signal_name, []).append(loc)

    def _get_snippet(self, filepath: str, line_number: int, context: int = 3) -> str:
        """Extract a code snippet around the given line number."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            start = max(0, line_number - context - 1)
            end = min(len(lines), line_number + context)
            return "".join(lines[start:end]).rstrip()
        except Exception:
            return ""

    def find_module(self, module_name: str) -> Optional[ModuleInfo]:
        """Look up a module by name."""
        return self.modules.get(module_name)

    def find_signal(self, signal_name: str) -> List[SignalLocation]:
        """Look up all locations where a signal is defined."""
        # Try exact match first, then partial match
        if signal_name in self.signal_index:
            return self.signal_index[signal_name]

        # Try matching the leaf name (e.g., "result" from "tb.dut.alu.result")
        leaf = signal_name.split(".")[-1]
        return self.signal_index.get(leaf, [])

    def find_module_for_component(self, component_path: str) -> Optional[ModuleInfo]:
        """
        Map a UVM component path to a Verilog module.

        E.g., "env.agent.driver" → look for module named "driver" or similar.
        """
        parts = component_path.split(".")
        # Try from most specific to least specific
        for part in reversed(parts):
            if part in self.modules:
                return self.modules[part]
        return None
