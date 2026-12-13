"""Deterministic Python AST semantic analyzer, code chunker, and optional LSP transport."""

from __future__ import annotations

import ast
import builtins
import hashlib
import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__annotations__",
        "__builtins__",
        "Self",
    }
)


class SymbolKind(StrEnum):
    """Semantic symbol classification matching LSP/AST constructs."""

    MODULE = "module"
    CLASS = "class"
    FUNCTION = "function"
    METHOD = "method"
    VARIABLE = "variable"
    PARAMETER = "parameter"
    IMPORT = "import"
    ATTRIBUTE = "attribute"


class DiagnosticSeverity(StrEnum):
    """Severity level for semantic and syntax diagnostics."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    HINT = "hint"


class SymbolLocation(BaseModel):
    """Resolved source location for a symbol definition or reference."""

    symbol: str
    kind: SymbolKind
    file_path: str
    line: int
    column: int
    end_line: int
    end_column: int
    scope: str = ""
    signature: str | None = None


class DiagnosticItem(BaseModel):
    """Structured syntax, semantic, or type-heuristic diagnostic finding."""

    file_path: str
    line: int
    column: int
    end_line: int
    end_column: int
    severity: DiagnosticSeverity
    code: str
    message: str
    source: str = "ast-semantic-engine"


class CodeChunk(BaseModel):
    """AST-extracted code unit (class, method, function, or module header)."""

    chunk_id: str
    file_path: str
    symbol_name: str
    qualname: str
    kind: SymbolKind
    start_line: int
    end_line: int
    source: str
    docstring: str | None = None
    signature: str | None = None
    decorators: list[str] = Field(default_factory=list)
    parent_symbol: str | None = None
    references: list[str] = Field(default_factory=list)


class LSPTransport(Protocol):
    """Optional external LSP JSON-RPC transport (e.g., pyright/ruff-lsp over stdio)."""

    def request(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any] | list[Any] | None:
        """Send an LSP JSON-RPC request and return parsed result payload."""
        ...


def _normalize_path(file_path: str | Path) -> str:
    """Normalize a path string consistently across Windows/POSIX and virtual keys."""
    text = str(file_path)
    if text.startswith("<") and text.endswith(">"):
        return text
    return Path(text).as_posix()


def _format_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Build a concise readable Python signature string from an AST function node."""
    parts: list[str] = []
    posonly = list(node.args.posonlyargs)
    regular = list(node.args.args)
    all_pos = posonly + regular
    defaults_offset = len(all_pos) - len(node.args.defaults)

    for idx, arg in enumerate(all_pos):
        piece = arg.arg
        if arg.annotation is not None:
            piece += f": {ast.unparse(arg.annotation)}"
        default_idx = idx - defaults_offset
        if default_idx >= 0:
            piece += f" = {ast.unparse(node.args.defaults[default_idx])}"
        parts.append(piece)
        if posonly and idx == len(posonly) - 1:
            parts.append("/")

    if node.args.vararg is not None:
        v_str = f"*{node.args.vararg.arg}"
        if node.args.vararg.annotation is not None:
            v_str += f": {ast.unparse(node.args.vararg.annotation)}"
        parts.append(v_str)
    elif node.args.kwonlyargs:
        parts.append("*")

    for kw_arg, kw_default in zip(
        node.args.kwonlyargs, node.args.kw_defaults, strict=False
    ):
        piece = kw_arg.arg
        if kw_arg.annotation is not None:
            piece += f": {ast.unparse(kw_arg.annotation)}"
        if kw_default is not None:
            piece += f" = {ast.unparse(kw_default)}"
        parts.append(piece)

    if node.args.kwarg is not None:
        k_str = f"**{node.args.kwarg.arg}"
        if node.args.kwarg.annotation is not None:
            k_str += f": {ast.unparse(node.args.kwarg.annotation)}"
        parts.append(k_str)

    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({', '.join(parts)}){ret}"


def _collect_referenced_names(node: ast.AST) -> list[str]:
    """Collect sorted unique symbol names referenced inside an AST subtree."""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
            names.add(sub.attr)
    return sorted(names)


def _extract_target_names(target: ast.AST) -> list[tuple[str, ast.AST]]:
    """Extract bound variable names and AST nodes from assignment/loop targets."""
    found: list[tuple[str, ast.AST]] = []
    if isinstance(target, ast.Name):
        found.append((target.id, target))
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            found.extend(_extract_target_names(elt))
    elif isinstance(target, ast.Starred):
        found.extend(_extract_target_names(target.value))
    return found


def _extract_pattern_names(pattern: ast.pattern) -> list[tuple[str, ast.AST]]:
    """Extract bound names from Python 3.10+ match-case patterns."""
    found: list[tuple[str, ast.AST]] = []
    if isinstance(pattern, ast.MatchAs) and pattern.name is not None:
        found.append((pattern.name, pattern))
        if pattern.pattern is not None:
            found.extend(_extract_pattern_names(pattern.pattern))
    elif isinstance(pattern, ast.MatchStar) and pattern.name is not None:
        found.append((pattern.name, pattern))
    elif isinstance(pattern, ast.MatchSequence):
        for pat in pattern.patterns:
            found.extend(_extract_pattern_names(pat))
    elif isinstance(pattern, ast.MatchMapping):
        for pat in pattern.patterns:
            found.extend(_extract_pattern_names(pat))
        if pattern.rest is not None:
            found.append((pattern.rest, pattern))
    elif isinstance(pattern, ast.MatchClass):
        for pat in pattern.patterns:
            found.extend(_extract_pattern_names(pat))
        for pat in pattern.kwd_patterns:
            found.extend(_extract_pattern_names(pat))
    elif isinstance(pattern, ast.MatchOr):
        for pat in pattern.patterns:
            found.extend(_extract_pattern_names(pat))
    return found


class ASTCodeChunker:
    """Extracts AST-bounded class, method, and function chunks with metadata."""

    def chunk_file(
        self,
        file_path: str | Path,
        *,
        include_module_header: bool = False,
        include_nested: bool = False,
    ) -> list[CodeChunk]:
        """Read a Python file from disk and extract AST code chunks."""
        path = Path(file_path)
        source = path.read_text(encoding="utf-8")
        return self.chunk_source(
            source,
            file_path=_normalize_path(path),
            include_module_header=include_module_header,
            include_nested=include_nested,
        )

    def chunk_source(
        self,
        source: str,
        file_path: str = "<memory>",
        *,
        include_module_header: bool = False,
        include_nested: bool = False,
    ) -> list[CodeChunk]:
        """Parse Python source into AST CodeChunk items with spans and metadata."""
        norm_path = _normalize_path(file_path)
        tree = ast.parse(source, filename=norm_path)
        lines = source.splitlines()
        chunks: list[CodeChunk] = []

        if include_module_header:
            first_def_line = len(lines) + 1
            for stmt in tree.body:
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    dec_lines = [d.lineno for d in stmt.decorator_list]
                    first_def_line = min(dec_lines) if dec_lines else stmt.lineno
                    break
            header_end = min(first_def_line - 1, len(lines))
            if header_end >= 1:
                header_text = "\n".join(lines[:header_end])
                if header_text.strip():
                    chunks.append(
                        CodeChunk(
                            chunk_id=self._make_chunk_id(norm_path, "<module>", 1, header_end),
                            file_path=norm_path,
                            symbol_name="<module>",
                            qualname="<module>",
                            kind=SymbolKind.MODULE,
                            start_line=1,
                            end_line=header_end,
                            source=header_text,
                            docstring=ast.get_docstring(tree),
                            references=_collect_referenced_names(tree),
                        )
                    )

        def _visit_body(
            stmts: Iterable[ast.stmt],
            parent_qualname: str | None,
            inside_class: bool,
        ) -> None:
            for stmt in stmts:
                if isinstance(stmt, ast.ClassDef):
                    qualname = (
                        f"{parent_qualname}.{stmt.name}" if parent_qualname else stmt.name
                    )
                    chunks.append(
                        self._build_class_chunk(
                            stmt, lines, norm_path, qualname, parent_qualname
                        )
                    )
                    _visit_body(stmt.body, qualname, inside_class=True)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualname = (
                        f"{parent_qualname}.{stmt.name}" if parent_qualname else stmt.name
                    )
                    kind = SymbolKind.METHOD if inside_class else SymbolKind.FUNCTION
                    chunks.append(
                        self._build_function_chunk(
                            stmt, lines, norm_path, qualname, kind, parent_qualname
                        )
                    )
                    if include_nested:
                        _visit_body(stmt.body, qualname, inside_class=False)

        _visit_body(tree.body, parent_qualname=None, inside_class=False)
        return chunks

    @staticmethod
    def _make_chunk_id(
        file_path: str, qualname: str, start_line: int, end_line: int
    ) -> str:
        raw = f"{file_path}:{qualname}:{start_line}-{end_line}"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        return f"chunk-{digest}"

    def _build_class_chunk(
        self,
        node: ast.ClassDef,
        lines: list[str],
        file_path: str,
        qualname: str,
        parent_symbol: str | None,
    ) -> CodeChunk:
        start_line = (
            min(d.lineno for d in node.decorator_list)
            if node.decorator_list
            else node.lineno
        )
        end_line = node.end_lineno or node.lineno
        chunk_src = "\n".join(lines[start_line - 1 : end_line])
        bases = [ast.unparse(b) for b in node.bases]
        sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
        return CodeChunk(
            chunk_id=self._make_chunk_id(file_path, qualname, start_line, end_line),
            file_path=file_path,
            symbol_name=node.name,
            qualname=qualname,
            kind=SymbolKind.CLASS,
            start_line=start_line,
            end_line=end_line,
            source=chunk_src,
            docstring=ast.get_docstring(node),
            signature=sig,
            decorators=[ast.unparse(d) for d in node.decorator_list],
            parent_symbol=parent_symbol,
            references=_collect_referenced_names(node),
        )

    def _build_function_chunk(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: list[str],
        file_path: str,
        qualname: str,
        kind: SymbolKind,
        parent_symbol: str | None,
    ) -> CodeChunk:
        start_line = (
            min(d.lineno for d in node.decorator_list)
            if node.decorator_list
            else node.lineno
        )
        end_line = node.end_lineno or node.lineno
        chunk_src = "\n".join(lines[start_line - 1 : end_line])
        return CodeChunk(
            chunk_id=self._make_chunk_id(file_path, qualname, start_line, end_line),
            file_path=file_path,
            symbol_name=node.name,
            qualname=qualname,
            kind=kind,
            start_line=start_line,
            end_line=end_line,
            source=chunk_src,
            docstring=ast.get_docstring(node),
            signature=_format_signature(node),
            decorators=[ast.unparse(d) for d in node.decorator_list],
            parent_symbol=parent_symbol,
            references=_collect_referenced_names(node),
        )


def _literal_type_name(expr: ast.expr) -> str | None:
    """Infer primitive Python type name for simple AST literal expressions."""
    if isinstance(expr, ast.Constant):
        if expr.value is None:
            return "None"
        if isinstance(expr.value, bool):
            return "bool"
        if isinstance(expr.value, int):
            return "int"
        if isinstance(expr.value, float):
            return "float"
        if isinstance(expr.value, str):
            return "str"
        if isinstance(expr.value, bytes):
            return "bytes"
    if isinstance(expr, ast.List):
        return "list"
    if isinstance(expr, ast.Dict):
        return "dict"
    if isinstance(expr, ast.Set):
        return "set"
    if isinstance(expr, ast.Tuple):
        return "tuple"
    return None


def _annotation_base_name(ann: ast.expr) -> str | None:
    """Extract canonical base type name from simple type annotations."""
    if isinstance(ann, ast.Constant) and ann.value is None:
        return "None"
    if isinstance(ann, ast.Name):
        return ann.id
    if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Name):
        return ann.value.id
    return None


def _is_compatible_literal(expected: str, actual: str) -> bool:
    """Check whether a literal expression type matches an expected annotation base."""
    if expected in {"Any", "object"}:
        return True
    if expected == actual:
        return True
    if expected == "float" and actual in {"int", "bool"}:
        return True
    if expected == "int" and actual == "bool":
        return True
    if expected == "Sequence" and actual in {"list", "tuple", "str", "bytes"}:
        return True
    if expected == "Mapping" and actual == "dict":
        return True
    return False


class _SemanticAnalyzer:
    """Deterministic Python AST semantic & type-heuristic analyzer for a single file."""

    def __init__(self, file_path: str, source: str) -> None:
        self.file_path = file_path
        self.source = source
        self.lines = source.splitlines()
        self.definitions: list[SymbolLocation] = []
        self.imports: dict[str, tuple[str, int, int]] = {}

    def analyze(self) -> tuple[ast.Module | None, list[DiagnosticItem]]:
        """Parse source and collect definitions plus semantic/type diagnostics."""
        try:
            tree = ast.parse(self.source, filename=self.file_path)
        except SyntaxError as exc:
            line = exc.lineno or 1
            col = max((exc.offset or 1) - 1, 0)
            return None, [
                DiagnosticItem(
                    file_path=self.file_path,
                    line=line,
                    column=col,
                    end_line=line,
                    end_column=col + 1,
                    severity=DiagnosticSeverity.ERROR,
                    code="E999",
                    message=f"SyntaxError: {exc.msg}",
                )
            ]

        diagnostics: list[DiagnosticItem] = []
        self._collect_definitions_and_check_scope(
            stmts=tree.body,
            enclosing_names=set(_BUILTIN_NAMES),
            scope_name="<module>",
            is_function_scope=False,
            is_class_scope=False,
            diagnostics=diagnostics,
            class_name=None,
        )
        return tree, diagnostics

    def _collect_definitions_and_check_scope(
        self,
        stmts: list[ast.stmt],
        enclosing_names: set[str],
        scope_name: str,
        *,
        is_function_scope: bool,
        is_class_scope: bool,
        diagnostics: list[DiagnosticItem],
        class_name: str | None,
        prebound_locals: dict[str, tuple[int, int, int, int]] | None = None,
    ) -> None:
        local_defs: dict[str, tuple[int, int, int, int, SymbolKind]] = {}
        if prebound_locals:
            for pname, span in prebound_locals.items():
                local_defs[pname] = (*span, SymbolKind.PARAMETER)

        import_aliases: dict[str, tuple[int, int, int, int]] = {}
        seen_def_names: dict[str, int] = {}
        exported_names = self._extract_dunder_all(stmts) if scope_name == "<module>" else set()

        # Pass 1: discover declarations in this scope (hoisted within module/class/function).
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    span = (
                        stmt.lineno,
                        stmt.col_offset,
                        stmt.end_lineno or stmt.lineno,
                        stmt.end_col_offset or stmt.col_offset,
                    )
                    local_defs[bound] = (*span, SymbolKind.IMPORT)
                    if alias.name != "__future__":
                        import_aliases[bound] = span
                    self.imports[bound] = (alias.name, stmt.lineno, stmt.col_offset)
                    self.definitions.append(
                        SymbolLocation(
                            symbol=bound,
                            kind=SymbolKind.IMPORT,
                            file_path=self.file_path,
                            line=span[0],
                            column=span[1],
                            end_line=span[2],
                            end_column=span[3],
                            scope=scope_name,
                        )
                    )
            elif isinstance(stmt, ast.ImportFrom):
                mod_name = stmt.module or ""
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    span = (
                        stmt.lineno,
                        stmt.col_offset,
                        stmt.end_lineno or stmt.lineno,
                        stmt.end_col_offset or stmt.col_offset,
                    )
                    local_defs[bound] = (*span, SymbolKind.IMPORT)
                    if mod_name != "__future__":
                        import_aliases[bound] = span
                    self.imports[bound] = (
                        f"{mod_name}.{alias.name}" if mod_name else alias.name,
                        stmt.lineno,
                        stmt.col_offset,
                    )
                    self.definitions.append(
                        SymbolLocation(
                            symbol=bound,
                            kind=SymbolKind.IMPORT,
                            file_path=self.file_path,
                            line=span[0],
                            column=span[1],
                            end_line=span[2],
                            end_column=span[3],
                            scope=scope_name,
                        )
                    )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = (
                    SymbolKind.CLASS
                    if isinstance(stmt, ast.ClassDef)
                    else (SymbolKind.METHOD if is_class_scope else SymbolKind.FUNCTION)
                )
                is_overload_or_prop = any(
                    self._is_overload_or_property_decorator(dec)
                    for dec in getattr(stmt, "decorator_list", [])
                )
                if stmt.name in seen_def_names and not is_overload_or_prop:
                    diagnostics.append(
                        DiagnosticItem(
                            file_path=self.file_path,
                            line=stmt.lineno,
                            column=stmt.col_offset,
                            end_line=stmt.end_lineno or stmt.lineno,
                            end_column=stmt.end_col_offset or stmt.col_offset,
                            severity=DiagnosticSeverity.WARNING,
                            code="AST004",
                            message=(
                                f"Duplicate definition '{stmt.name}' in scope "
                                f"'{scope_name}' (first defined at line {seen_def_names[stmt.name]})"
                            ),
                        )
                    )
                seen_def_names[stmt.name] = stmt.lineno
                span = (
                    stmt.lineno,
                    stmt.col_offset,
                    stmt.end_lineno or stmt.lineno,
                    stmt.end_col_offset or stmt.col_offset,
                )
                local_defs[stmt.name] = (*span, kind)
                sig = (
                    _format_signature(stmt)
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                    else f"class {stmt.name}"
                )
                self.definitions.append(
                    SymbolLocation(
                        symbol=stmt.name,
                        kind=kind,
                        file_path=self.file_path,
                        line=span[0],
                        column=span[1],
                        end_line=span[2],
                        end_column=span[3],
                        scope=scope_name,
                        signature=sig,
                    )
                )
            elif isinstance(stmt, ast.TypeAlias):
                span = (
                    stmt.lineno,
                    stmt.col_offset,
                    stmt.end_lineno or stmt.lineno,
                    stmt.end_col_offset or stmt.col_offset,
                )
                local_defs[stmt.name.id] = (*span, SymbolKind.VARIABLE)
                self.definitions.append(
                    SymbolLocation(
                        symbol=stmt.name.id,
                        kind=SymbolKind.VARIABLE,
                        file_path=self.file_path,
                        line=span[0],
                        column=span[1],
                        end_line=span[2],
                        end_column=span[3],
                        scope=scope_name,
                    )
                )
            else:
                self._collect_statement_bindings(
                    stmt, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                )

        # Class body names are not directly visible inside methods without `self.` / `Cls.`,
        # whereas module/function names ARE visible to nested scopes.
        nested_visible = (
            set(enclosing_names)
            if is_class_scope
            else (set(enclosing_names) | set(local_defs))
        )
        all_visible_here = set(enclosing_names) | set(local_defs)
        loaded_in_scope: set[str] = set()

        # Pass 2: validate statements, references, and type heuristics.
        terminated = False
        for stmt in stmts:
            if terminated:
                diagnostics.append(
                    DiagnosticItem(
                        file_path=self.file_path,
                        line=stmt.lineno,
                        column=stmt.col_offset,
                        end_line=stmt.end_lineno or stmt.lineno,
                        end_column=stmt.end_col_offset or stmt.col_offset,
                        severity=DiagnosticSeverity.WARNING,
                        code="AST010",
                        message="Unreachable statement after terminating control flow",
                    )
                )
                break

            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                terminated = True

            self._inspect_stmt_expressions(
                stmt,
                visible_names=all_visible_here,
                nested_visible=nested_visible,
                scope_name=scope_name,
                diagnostics=diagnostics,
                loaded_names=loaded_in_scope,
            )

            if isinstance(stmt, ast.ClassDef):
                cls_qual = (
                    f"{scope_name}.{stmt.name}" if scope_name != "<module>" else stmt.name
                )
                self._collect_definitions_and_check_scope(
                    stmts=stmt.body,
                    enclosing_names=nested_visible,
                    scope_name=cls_qual,
                    is_function_scope=False,
                    is_class_scope=True,
                    diagnostics=diagnostics,
                    class_name=stmt.name,
                )
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_qual = (
                    f"{scope_name}.{stmt.name}" if scope_name != "<module>" else stmt.name
                )
                self._check_function_node(
                    stmt,
                    fn_qual=fn_qual,
                    nested_visible=nested_visible,
                    diagnostics=diagnostics,
                    class_name=class_name if is_class_scope else None,
                )

        # Check unused imports in module scope
        if scope_name == "<module>":
            for imp_name, span in sorted(import_aliases.items()):
                if imp_name.startswith("_") or imp_name in exported_names:
                    continue
                if imp_name not in loaded_in_scope:
                    diagnostics.append(
                        DiagnosticItem(
                            file_path=self.file_path,
                            line=span[0],
                            column=span[1],
                            end_line=span[2],
                            end_column=span[3],
                            severity=DiagnosticSeverity.WARNING,
                            code="AST002",
                            message=f"Unused import '{imp_name}'",
                        )
                    )

        # Check unused local variables inside functions (excluding parameters)
        if is_function_scope:
            for var_name, (line, col, end_line, end_col, kind) in sorted(local_defs.items()):
                if kind != SymbolKind.VARIABLE or var_name.startswith("_"):
                    continue
                if var_name not in loaded_in_scope:
                    diagnostics.append(
                        DiagnosticItem(
                            file_path=self.file_path,
                            line=line,
                            column=col,
                            end_line=end_line,
                            end_column=end_col,
                            severity=DiagnosticSeverity.WARNING,
                            code="AST003",
                            message=f"Local variable '{var_name}' is assigned but never used",
                        )
                    )

    @staticmethod
    def _is_overload_or_property_decorator(dec: ast.expr) -> bool:
        text = ast.unparse(dec)
        return text in {"overload", "typing.overload", "property"} or text.endswith(
            (".setter", ".deleter", ".getter")
        )

    @staticmethod
    def _extract_dunder_all(stmts: list[ast.stmt]) -> set[str]:
        exported: set[str] = set()
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "__all__":
                        if isinstance(stmt.value, (ast.List, ast.Tuple, ast.Set)):
                            for elt in stmt.value.elts:
                                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                    exported.add(elt.value)
        return exported

    def _collect_statement_bindings(
        self,
        stmt: ast.stmt,
        local_defs: dict[str, tuple[int, int, int, int, SymbolKind]],
        scope_name: str,
        *,
        is_class_scope: bool,
        class_name: str | None,
    ) -> None:
        """Recursively collect variable bindings within compound control-flow statements."""
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return

        def _record(name: str, node: ast.AST, kind: SymbolKind = SymbolKind.VARIABLE) -> None:
            line = getattr(node, "lineno", 1)
            col = getattr(node, "col_offset", 0)
            end_line = getattr(node, "end_lineno", None) or line
            end_col = getattr(node, "end_col_offset", None) or col
            if name not in local_defs:
                local_defs[name] = (line, col, end_line, end_col, kind)
                self.definitions.append(
                    SymbolLocation(
                        symbol=name,
                        kind=kind,
                        file_path=self.file_path,
                        line=line,
                        column=col,
                        end_line=end_line,
                        end_column=end_col,
                        scope=scope_name,
                    )
                )

        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                for name, tnode in _extract_target_names(tgt):
                    _record(name, tnode, SymbolKind.ATTRIBUTE if is_class_scope else SymbolKind.VARIABLE)
                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in {"self", "cls"}:
                    attr_scope = class_name or scope_name
                    self.definitions.append(
                        SymbolLocation(
                            symbol=tgt.attr,
                            kind=SymbolKind.ATTRIBUTE,
                            file_path=self.file_path,
                            line=tgt.lineno,
                            column=tgt.col_offset,
                            end_line=tgt.end_lineno or tgt.lineno,
                            end_column=tgt.end_col_offset or tgt.col_offset,
                            scope=attr_scope,
                        )
                    )
        elif isinstance(stmt, ast.AnnAssign):
            for name, tnode in _extract_target_names(stmt.target):
                _record(name, tnode, SymbolKind.ATTRIBUTE if is_class_scope else SymbolKind.VARIABLE)
            if isinstance(stmt.target, ast.Attribute) and isinstance(stmt.target.value, ast.Name) and stmt.target.value.id in {"self", "cls"}:
                self.definitions.append(
                    SymbolLocation(
                        symbol=stmt.target.attr,
                        kind=SymbolKind.ATTRIBUTE,
                        file_path=self.file_path,
                        line=stmt.target.lineno,
                        column=stmt.target.col_offset,
                        end_line=stmt.target.end_lineno or stmt.target.lineno,
                        end_column=stmt.target.end_col_offset or stmt.target.col_offset,
                        scope=class_name or scope_name,
                    )
                )
        elif isinstance(stmt, ast.AugAssign):
            for name, tnode in _extract_target_names(stmt.target):
                _record(name, tnode)
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            for name, tnode in _extract_target_names(stmt.target):
                _record(name, tnode)
            for child in stmt.body + stmt.orelse:
                self._collect_statement_bindings(
                    child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                )
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    for name, tnode in _extract_target_names(item.optional_vars):
                        _record(name, tnode)
            for child in stmt.body:
                self._collect_statement_bindings(
                    child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                )
        elif isinstance(stmt, ast.Try):
            for child in stmt.body + stmt.orelse + stmt.finalbody:
                self._collect_statement_bindings(
                    child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                )
            for handler in stmt.handlers:
                if handler.name is not None:
                    _record(handler.name, handler)
                for child in handler.body:
                    self._collect_statement_bindings(
                        child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                    )
        elif isinstance(stmt, (ast.If, ast.While)):
            for child in stmt.body + stmt.orelse:
                self._collect_statement_bindings(
                    child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                )
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                for name, pnode in _extract_pattern_names(case.pattern):
                    _record(name, pnode)
                for child in case.body:
                    self._collect_statement_bindings(
                        child, local_defs, scope_name, is_class_scope=is_class_scope, class_name=class_name
                    )
        elif isinstance(stmt, ast.Global) or isinstance(stmt, ast.Nonlocal):
            for name in stmt.names:
                _record(name, stmt)

        # Walrus expressions inside non-nested expressions bind into the current scope
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.NamedExpr):
                _record(sub.target.id, sub.target)

    def _check_function_node(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        fn_qual: str,
        nested_visible: set[str],
        diagnostics: list[DiagnosticItem],
        class_name: str | None,
    ) -> None:
        # Mutable default arguments check
        all_defaults = list(node.args.defaults) + [
            d for d in node.args.kw_defaults if d is not None
        ]
        for default_expr in all_defaults:
            if isinstance(default_expr, (ast.List, ast.Dict, ast.Set)):
                diagnostics.append(
                    DiagnosticItem(
                        file_path=self.file_path,
                        line=default_expr.lineno,
                        column=default_expr.col_offset,
                        end_line=default_expr.end_lineno or default_expr.lineno,
                        end_column=default_expr.end_col_offset or default_expr.col_offset,
                        severity=DiagnosticSeverity.WARNING,
                        code="AST009",
                        message=(
                            f"Mutable default argument in '{node.name}'; use None instead"
                        ),
                    )
                )

        # Return type mismatch heuristic for explicit simple annotations
        if node.returns is not None:
            expected_ret = _annotation_base_name(node.returns)
            if expected_ret is not None:
                self._check_return_mismatches(node, expected_ret, diagnostics)

        # Collect parameter bindings + type_params
        prebound: dict[str, tuple[int, int, int, int]] = {}
        all_args = (
            list(node.args.posonlyargs)
            + list(node.args.args)
            + list(node.args.kwonlyargs)
        )
        if node.args.vararg is not None:
            all_args.append(node.args.vararg)
        if node.args.kwarg is not None:
            all_args.append(node.args.kwarg)

        for arg in all_args:
            span = (
                arg.lineno,
                arg.col_offset,
                arg.end_lineno or arg.lineno,
                arg.end_col_offset or arg.col_offset,
            )
            prebound[arg.arg] = span
            self.definitions.append(
                SymbolLocation(
                    symbol=arg.arg,
                    kind=SymbolKind.PARAMETER,
                    file_path=self.file_path,
                    line=span[0],
                    column=span[1],
                    end_line=span[2],
                    end_column=span[3],
                    scope=fn_qual,
                )
            )

        extra_visible = set(nested_visible)
        for tp in getattr(node, "type_params", []):
            tp_name = getattr(tp, "name", None)
            if isinstance(tp_name, str):
                extra_visible.add(tp_name)

        self._collect_definitions_and_check_scope(
            stmts=node.body,
            enclosing_names=extra_visible,
            scope_name=fn_qual,
            is_function_scope=True,
            is_class_scope=False,
            diagnostics=diagnostics,
            class_name=class_name,
            prebound_locals=prebound,
        )

    def _check_return_mismatches(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        expected_ret: str,
        diagnostics: list[DiagnosticItem],
    ) -> None:
        """Check direct return statements (excluding nested functions) for literal mismatches."""

        def _walk_returns(stmts: list[ast.stmt]) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.Return):
                    if stmt.value is not None:
                        actual = _literal_type_name(stmt.value)
                        if actual is not None and not _is_compatible_literal(
                            expected_ret, actual
                        ):
                            diagnostics.append(
                                DiagnosticItem(
                                    file_path=self.file_path,
                                    line=stmt.lineno,
                                    column=stmt.col_offset,
                                    end_line=stmt.end_lineno or stmt.lineno,
                                    end_column=stmt.end_col_offset or stmt.col_offset,
                                    severity=DiagnosticSeverity.ERROR,
                                    code="AST006",
                                    message=(
                                        f"Return type mismatch in '{fn_node.name}': "
                                        f"expected '{expected_ret}', got '{actual}'"
                                    ),
                                )
                            )
                for child_list_name in ("body", "orelse", "finalbody"):
                    child_list = getattr(stmt, child_list_name, None)
                    if isinstance(child_list, list):
                        _walk_returns([s for s in child_list if isinstance(s, ast.stmt)])
                if isinstance(stmt, ast.Try):
                    for handler in stmt.handlers:
                        _walk_returns(handler.body)
                elif isinstance(stmt, ast.Match):
                    for case in stmt.cases:
                        _walk_returns(case.body)

        _walk_returns(fn_node.body)

    def _inspect_stmt_expressions(
        self,
        stmt: ast.stmt,
        *,
        visible_names: set[str],
        nested_visible: set[str],
        scope_name: str,
        diagnostics: list[DiagnosticItem],
        loaded_names: set[str],
    ) -> None:
        """Check expressions inside a statement for undefined names and type mismatches."""
        if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            expected = _annotation_base_name(stmt.annotation)
            actual = _literal_type_name(stmt.value)
            if (
                expected is not None
                and actual is not None
                and not _is_compatible_literal(expected, actual)
            ):
                diagnostics.append(
                    DiagnosticItem(
                        file_path=self.file_path,
                        line=stmt.lineno,
                        column=stmt.col_offset,
                        end_line=stmt.end_lineno or stmt.lineno,
                        end_column=stmt.end_col_offset or stmt.col_offset,
                        severity=DiagnosticSeverity.ERROR,
                        code="AST007",
                        message=(
                            f"Type annotation mismatch: annotated '{expected}' "
                            f"assigned '{actual}'"
                        ),
                    )
                )

        if isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                if handler.type is None:
                    diagnostics.append(
                        DiagnosticItem(
                            file_path=self.file_path,
                            line=handler.lineno,
                            column=handler.col_offset,
                            end_line=handler.end_lineno or handler.lineno,
                            end_column=handler.end_col_offset or handler.col_offset,
                            severity=DiagnosticSeverity.WARNING,
                            code="AST008",
                            message="Bare 'except:' catches BaseException; specify an exception type",
                        )
                    )

        # Do not recurse into child function/class bodies here; Pass 2 handles them separately.
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._check_expr_names(dec, visible_names, diagnostics, loaded_names)
            for default_expr in list(stmt.args.defaults) + [
                d for d in stmt.args.kw_defaults if d is not None
            ]:
                self._check_expr_names(default_expr, visible_names, diagnostics, loaded_names)
            fn_type_names = {
                tp.name for tp in getattr(stmt, "type_params", []) if hasattr(tp, "name")
            }
            ann_visible = visible_names | fn_type_names
            for arg in (
                list(stmt.args.posonlyargs)
                + list(stmt.args.args)
                + list(stmt.args.kwonlyargs)
            ):
                if arg.annotation is not None:
                    self._check_expr_names(arg.annotation, ann_visible, diagnostics, loaded_names)
            if stmt.returns is not None:
                self._check_expr_names(stmt.returns, ann_visible, diagnostics, loaded_names)
            return

        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                self._check_expr_names(dec, visible_names, diagnostics, loaded_names)
            cls_type_names = {
                tp.name for tp in getattr(stmt, "type_params", []) if hasattr(tp, "name")
            }
            for base in stmt.bases:
                self._check_expr_names(base, visible_names | cls_type_names, diagnostics, loaded_names)
            for kw in stmt.keywords:
                self._check_expr_names(kw.value, visible_names | cls_type_names, diagnostics, loaded_names)
            return

        # For control-flow statements, inspect expressions directly attached to this statement
        # and recurse into child statements (so nested blocks stay in this scope).
        self._check_expr_names_in_non_def_stmt(
            stmt, visible_names, nested_visible, scope_name, diagnostics, loaded_names
        )

    def _check_expr_names_in_non_def_stmt(
        self,
        stmt: ast.stmt,
        visible_names: set[str],
        nested_visible: set[str],
        scope_name: str,
        diagnostics: list[DiagnosticItem],
        loaded_names: set[str],
    ) -> None:
        for field_name, field_val in ast.iter_fields(stmt):
            if field_name in {"body", "orelse", "finalbody", "handlers", "cases"}:
                continue
            if isinstance(field_val, ast.expr):
                self._check_expr_names(field_val, visible_names, diagnostics, loaded_names)
            elif isinstance(field_val, list):
                for item in field_val:
                    if isinstance(item, ast.expr):
                        self._check_expr_names(item, visible_names, diagnostics, loaded_names)
                    elif isinstance(item, ast.withitem):
                        self._check_expr_names(
                            item.context_expr, visible_names, diagnostics, loaded_names
                        )
                    elif isinstance(item, ast.alias):
                        continue
                    elif isinstance(item, ast.AST):
                        for sub in ast.walk(item):
                            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                                loaded_names.add(sub.id)
                                if sub.id not in visible_names:
                                    self._emit_undefined(sub, diagnostics)

        if isinstance(stmt, ast.Try):
            for handler in stmt.handlers:
                if handler.type is not None:
                    self._check_expr_names(handler.type, visible_names, diagnostics, loaded_names)
                for child in handler.body:
                    self._inspect_stmt_expressions(
                        child,
                        visible_names=visible_names,
                        nested_visible=nested_visible,
                        scope_name=scope_name,
                        diagnostics=diagnostics,
                        loaded_names=loaded_names,
                    )

        if isinstance(stmt, ast.Match):
            for case in stmt.cases:
                if case.guard is not None:
                    self._check_expr_names(case.guard, visible_names, diagnostics, loaded_names)
                for child in case.body:
                    self._inspect_stmt_expressions(
                        child,
                        visible_names=visible_names,
                        nested_visible=nested_visible,
                        scope_name=scope_name,
                        diagnostics=diagnostics,
                        loaded_names=loaded_names,
                    )

        for body_attr in ("body", "orelse", "finalbody"):
            child_stmts = getattr(stmt, body_attr, None)
            if isinstance(child_stmts, list):
                for child in child_stmts:
                    if isinstance(child, ast.stmt):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            fn_qual = f"{scope_name}.{child.name}"
                            self._inspect_stmt_expressions(
                                child,
                                visible_names=visible_names,
                                nested_visible=nested_visible,
                                scope_name=scope_name,
                                diagnostics=diagnostics,
                                loaded_names=loaded_names,
                            )
                            self._check_function_node(
                                child,
                                fn_qual=fn_qual,
                                nested_visible=visible_names,
                                diagnostics=diagnostics,
                                class_name=None,
                            )
                        elif isinstance(child, ast.ClassDef):
                            self._inspect_stmt_expressions(
                                child,
                                visible_names=visible_names,
                                nested_visible=nested_visible,
                                scope_name=scope_name,
                                diagnostics=diagnostics,
                                loaded_names=loaded_names,
                            )
                            self._collect_definitions_and_check_scope(
                                stmts=child.body,
                                enclosing_names=visible_names,
                                scope_name=f"{scope_name}.{child.name}",
                                is_function_scope=False,
                                is_class_scope=True,
                                diagnostics=diagnostics,
                                class_name=child.name,
                            )
                        else:
                            self._inspect_stmt_expressions(
                                child,
                                visible_names=visible_names,
                                nested_visible=nested_visible,
                                scope_name=scope_name,
                                diagnostics=diagnostics,
                                loaded_names=loaded_names,
                            )

    def _check_expr_names(
        self,
        expr: ast.expr,
        visible_names: set[str],
        diagnostics: list[DiagnosticItem],
        loaded_names: set[str],
    ) -> None:
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load):
                loaded_names.add(expr.id)
                if expr.id not in visible_names:
                    self._emit_undefined(expr, diagnostics)
            return

        if isinstance(expr, ast.Lambda):
            lam_params = (
                [a.arg for a in expr.args.posonlyargs]
                + [a.arg for a in expr.args.args]
                + [a.arg for a in expr.args.kwonlyargs]
            )
            if expr.args.vararg is not None:
                lam_params.append(expr.args.vararg.arg)
            if expr.args.kwarg is not None:
                lam_params.append(expr.args.kwarg.arg)
            self._check_expr_names(
                expr.body, visible_names | set(lam_params), diagnostics, loaded_names
            )
            return

        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_visible = set(visible_names)
            for gen in expr.generators:
                self._check_expr_names(gen.iter, comp_visible, diagnostics, loaded_names)
                for name, _ in _extract_target_names(gen.target):
                    comp_visible.add(name)
                for if_expr in gen.ifs:
                    self._check_expr_names(if_expr, comp_visible, diagnostics, loaded_names)
            if isinstance(expr, ast.DictComp):
                self._check_expr_names(expr.key, comp_visible, diagnostics, loaded_names)
                if expr.value is not None:
                    self._check_expr_names(expr.value, comp_visible, diagnostics, loaded_names)
            else:
                self._check_expr_names(expr.elt, comp_visible, diagnostics, loaded_names)
            return

        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                self._check_expr_names(child, visible_names, diagnostics, loaded_names)
            elif isinstance(child, ast.keyword):
                self._check_expr_names(child.value, visible_names, diagnostics, loaded_names)

    def _emit_undefined(
        self, node: ast.Name, diagnostics: list[DiagnosticItem]
    ) -> None:
        diagnostics.append(
            DiagnosticItem(
                file_path=self.file_path,
                line=node.lineno,
                column=node.col_offset,
                end_line=node.end_lineno or node.lineno,
                end_column=node.end_col_offset or (node.col_offset + len(node.id)),
                severity=DiagnosticSeverity.ERROR,
                code="AST001",
                message=f"Undefined name '{node.id}'",
            )
        )


class LSPSemanticTools:
    """Deterministic Python AST semantic tools with optional external LSP transport."""

    def __init__(
        self,
        workspace_root: str | Path | None = None,
        *,
        sources: dict[str, str] | None = None,
        transport: LSPTransport | None = None,
        fallback_to_builtin: bool = True,
    ) -> None:
        self.workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._sources: dict[str, str] = {
            _normalize_path(k): v for k, v in (sources or {}).items()
        }
        self._transport = transport
        self._fallback_to_builtin = fallback_to_builtin

    def register_source(self, file_path: str | Path, source: str) -> None:
        """Register or update an in-memory Python source buffer."""
        self._sources[_normalize_path(file_path)] = source

    def _load_source(self, file_path: str | Path) -> str:
        norm = _normalize_path(file_path)
        if norm in self._sources:
            return self._sources[norm]
        path = Path(file_path)
        if not path.is_absolute() and self.workspace_root is not None:
            candidate = self.workspace_root / path
            if candidate.exists():
                return candidate.read_text(encoding="utf-8")
        return path.read_text(encoding="utf-8")

    def _iter_workspace_sources(self, primary_file: str) -> dict[str, str]:
        files: dict[str, str] = dict(self._sources)
        if primary_file not in files:
            try:
                files[primary_file] = self._load_source(primary_file)
            except OSError:
                pass
        if self.workspace_root is not None and self.workspace_root.exists():
            for py_file in sorted(self.workspace_root.rglob("*.py")):
                norm = _normalize_path(py_file)
                if norm not in files:
                    try:
                        files[norm] = py_file.read_text(encoding="utf-8")
                    except OSError:
                        continue
        return files

    def _extract_symbol_at(
        self, source: str, line: int, column: int
    ) -> str | None:
        """Identify the Python identifier covering (1-based line, 0-based column)."""
        lines = source.splitlines()
        if line < 1 or line > len(lines):
            return None
        row = lines[line - 1]
        for match in _IDENT_RE.finditer(row):
            if match.start() <= column <= match.end():
                return match.group(0)
        return None

    def _resolve_via_transport(
        self,
        method: str,
        file_path: str,
        line: int,
        column: int,
    ) -> list[SymbolLocation] | None:
        if self._transport is None:
            return None
        params: dict[str, Any] = {
            "textDocument": {"uri": f"file://{file_path}"},
            "position": {"line": max(line - 1, 0), "character": max(column, 0)},
        }
        raw = self._transport.request(method, params)
        if raw is None:
            return None
        items = raw if isinstance(raw, list) else [raw]
        results: list[SymbolLocation] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            uri = str(item.get("uri", file_path)).removeprefix("file://")
            rng = item.get("range", {})
            start = rng.get("start", {}) if isinstance(rng, dict) else {}
            end = rng.get("end", {}) if isinstance(rng, dict) else {}
            results.append(
                SymbolLocation(
                    symbol=str(item.get("symbol", "")),
                    kind=SymbolKind.VARIABLE,
                    file_path=_normalize_path(uri),
                    line=int(start.get("line", 0)) + 1,
                    column=int(start.get("character", 0)),
                    end_line=int(end.get("line", 0)) + 1,
                    end_column=int(end.get("character", 0)),
                )
            )
        return results

    def go_to_definition(
        self,
        file_path: str | Path,
        line: int,
        column: int,
        *,
        symbol: str | None = None,
    ) -> list[SymbolLocation]:
        """Resolve definition location(s) for the symbol at (line, column)."""
        norm_file = _normalize_path(file_path)
        if self._transport is not None:
            ext = self._resolve_via_transport("textDocument/definition", norm_file, line, column)
            if ext is not None or not self._fallback_to_builtin:
                return ext or []

        source = self._load_source(file_path)
        target_symbol = symbol or self._extract_symbol_at(source, line, column)
        if not target_symbol:
            return []

        analyzer = _SemanticAnalyzer(norm_file, source)
        tree, _ = analyzer.analyze()
        if tree is None:
            return []

        enclosing_scope = self._find_enclosing_scope(tree, line)
        matches = [d for d in analyzer.definitions if d.symbol == target_symbol]
        if not matches:
            return []

        # Prefer innermost enclosing scope match, then outer scopes, then module/imports.
        def _scope_rank(loc: SymbolLocation) -> tuple[int, int]:
            if loc.scope == enclosing_scope:
                return (0, abs(line - loc.line))
            if enclosing_scope.startswith(f"{loc.scope}."):
                return (1, -len(loc.scope))
            if loc.scope == "<module>" and loc.kind != SymbolKind.IMPORT:
                return (2, loc.line)
            if loc.kind == SymbolKind.IMPORT:
                return (3, loc.line)
            return (4, loc.line)

        matches.sort(key=_scope_rank)
        best = matches[0]

        # If best match is an import alias, attempt cross-file resolution in workspace!
        if best.kind == SymbolKind.IMPORT and target_symbol in analyzer.imports:
            imported_qual, _, _ = analyzer.imports[target_symbol]
            cross_file = self._resolve_imported_symbol(
                imported_qual=imported_qual,
                primary_file=norm_file,
            )
            if cross_file:
                return cross_file

        return [best]

    def _resolve_imported_symbol(
        self, imported_qual: str, primary_file: str
    ) -> list[SymbolLocation]:
        """Resolve an imported module.symbol across workspace/in-memory files."""
        parts = imported_qual.split(".")
        symbol_name = parts[-1]
        module_stem = parts[-2] if len(parts) >= 2 else parts[0]

        all_files = self._iter_workspace_sources(primary_file)
        for path_str, src in sorted(all_files.items()):
            if path_str == primary_file:
                continue
            stem = Path(path_str).stem
            if stem == module_stem or path_str.endswith(f"/{module_stem}.py"):
                analyzer = _SemanticAnalyzer(path_str, src)
                tree, _ = analyzer.analyze()
                if tree is None:
                    continue
                defs = [
                    d
                    for d in analyzer.definitions
                    if d.symbol == symbol_name and d.kind != SymbolKind.IMPORT
                ]
                if defs:
                    return [defs[0]]
        return []

    @staticmethod
    def _find_enclosing_scope(tree: ast.Module, line: int) -> str:
        """Return qualified scope name enclosing the given 1-based line."""
        best_scope = "<module>"
        best_span = float("inf")

        def _walk(stmts: list[ast.stmt], prefix: str) -> None:
            nonlocal best_scope, best_span
            for stmt in stmts:
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    end_line = stmt.end_lineno or stmt.lineno
                    if stmt.lineno <= line <= end_line:
                        qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
                        span = end_line - stmt.lineno
                        if span <= best_span:
                            best_span = span
                            best_scope = qual
                        _walk(stmt.body, qual)

        _walk(tree.body, "")
        return best_scope

    def find_references(
        self,
        file_path: str | Path,
        line: int,
        column: int,
        *,
        symbol: str | None = None,
        include_declaration: bool = True,
    ) -> list[SymbolLocation]:
        """Find all workspace references to the symbol at (line, column)."""
        norm_file = _normalize_path(file_path)
        if self._transport is not None:
            ext = self._resolve_via_transport("textDocument/references", norm_file, line, column)
            if ext is not None or not self._fallback_to_builtin:
                return ext or []

        source = self._load_source(file_path)
        target_symbol = symbol or self._extract_symbol_at(source, line, column)
        if not target_symbol:
            return []

        decl_keys: set[tuple[str, int, int]] = set()
        if not include_declaration:
            for decl in self.go_to_definition(file_path, line, column, symbol=target_symbol):
                decl_keys.add((decl.file_path, decl.line, decl.column))

        all_files = self._iter_workspace_sources(norm_file)
        refs: list[SymbolLocation] = []
        seen_keys: set[tuple[str, int, int]] = set()

        for path_str, src in sorted(all_files.items()):
            try:
                tree = ast.parse(src, filename=path_str)
            except SyntaxError:
                continue

            for node in ast.walk(tree):
                loc: SymbolLocation | None = None
                if isinstance(node, ast.Name) and node.id == target_symbol:
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.VARIABLE,
                        file_path=path_str,
                        line=node.lineno,
                        column=node.col_offset,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or (node.col_offset + len(target_symbol)),
                    )
                elif isinstance(node, ast.Attribute) and node.attr == target_symbol:
                    attr_col = max((node.end_col_offset or node.col_offset) - len(target_symbol), 0)
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.ATTRIBUTE,
                        file_path=path_str,
                        line=node.lineno,
                        column=attr_col,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or (attr_col + len(target_symbol)),
                    )
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target_symbol:
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.FUNCTION,
                        file_path=path_str,
                        line=node.lineno,
                        column=node.col_offset,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or node.col_offset,
                    )
                elif isinstance(node, ast.ClassDef) and node.name == target_symbol:
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.CLASS,
                        file_path=path_str,
                        line=node.lineno,
                        column=node.col_offset,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or node.col_offset,
                    )
                elif isinstance(node, ast.arg) and node.arg == target_symbol:
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.PARAMETER,
                        file_path=path_str,
                        line=node.lineno,
                        column=node.col_offset,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or (node.col_offset + len(target_symbol)),
                    )
                elif isinstance(node, ast.alias) and (
                    node.asname == target_symbol or node.name.split(".")[-1] == target_symbol
                ):
                    loc = SymbolLocation(
                        symbol=target_symbol,
                        kind=SymbolKind.IMPORT,
                        file_path=path_str,
                        line=node.lineno,
                        column=node.col_offset,
                        end_line=node.end_lineno or node.lineno,
                        end_column=node.end_col_offset or node.col_offset,
                    )

                if loc is None:
                    continue
                key = (loc.file_path, loc.line, loc.column)
                if key in decl_keys or key in seen_keys:
                    continue
                seen_keys.add(key)
                refs.append(loc)

        refs.sort(key=lambda r: (r.file_path, r.line, r.column))
        return refs

    def diagnostics(
        self,
        file_path: str | Path | None = None,
        *,
        source: str | None = None,
    ) -> list[DiagnosticItem]:
        """Run AST syntax/semantic/type heuristics (or external LSP transport if configured)."""
        if file_path is None and source is None:
            raise ValueError("Either file_path or source must be provided")

        norm_file = _normalize_path(file_path) if file_path is not None else "<memory>"
        if self._transport is not None:
            raw = self._transport.request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": f"file://{norm_file}"}},
            )
            if isinstance(raw, dict) and isinstance(raw.get("items"), list):
                ext_items: list[DiagnosticItem] = []
                for item in raw["items"]:
                    if not isinstance(item, dict):
                        continue
                    rng = item.get("range", {})
                    start = rng.get("start", {}) if isinstance(rng, dict) else {}
                    end = rng.get("end", {}) if isinstance(rng, dict) else {}
                    sev_num = int(item.get("severity", 1))
                    sev_map = {
                        1: DiagnosticSeverity.ERROR,
                        2: DiagnosticSeverity.WARNING,
                        3: DiagnosticSeverity.INFO,
                        4: DiagnosticSeverity.HINT,
                    }
                    ext_items.append(
                        DiagnosticItem(
                            file_path=norm_file,
                            line=int(start.get("line", 0)) + 1,
                            column=int(start.get("character", 0)),
                            end_line=int(end.get("line", 0)) + 1,
                            end_column=int(end.get("character", 0)),
                            severity=sev_map.get(sev_num, DiagnosticSeverity.ERROR),
                            code=str(item.get("code", "LSP000")),
                            message=str(item.get("message", "")),
                            source=str(item.get("source", "external-lsp")),
                        )
                    )
                return ext_items
            if raw is not None or not self._fallback_to_builtin:
                return []

        text = source if source is not None else self._load_source(norm_file)
        analyzer = _SemanticAnalyzer(norm_file, text)
        _, items = analyzer.analyze()
        items.sort(key=lambda d: (d.line, d.column, d.code))
        return items
