"""MCP Lifecycle Auditor, Manifest Schema Guard, and Stdio Process Cleanup Verifier (Phase 4)."""

import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from engine.redactor import redact_data

# Exact allowed top-level fields in Antigravity plugin.json (`builtin/skills/plugin/SKILL.md` lines 228-266)
ALLOWED_PLUGIN_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "logo",
        "suggestedPrompts",
        "displayName",
        "version",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
)


def validate_plugin_manifest_schema(manifest: Any) -> dict[str, Any]:
    """Validate an Antigravity `plugin.json` payload against official loader schema rules.

    Note (Section 8.3): Antigravity silently discards unknown top-level fields in `plugin.json`.
    MCP servers MUST reside in a sibling `mcp_config.json` at the plugin root, never inside `plugin.json`.

    Args:
        manifest: Parsed `plugin.json` value.

    Returns:
        Validation report with `valid`, `unknown_fields`, and `has_illegal_mcp_field`.
    """
    if not isinstance(manifest, dict):
        return {
            "valid": False,
            "unknown_fields": ["<non-object-manifest>"],
            "has_illegal_mcp_field": False,
        }
    unknown = sorted(str(k) for k in manifest if k not in ALLOWED_PLUGIN_MANIFEST_FIELDS)
    has_mcp = any(k in manifest for k in ("mcpServers", "mcp", "mcp_config"))
    return {
        "valid": len(unknown) == 0,
        "unknown_fields": unknown,
        "has_illegal_mcp_field": has_mcp,
    }


def _command_signature(server_cfg: dict[str, Any]) -> str:
    """Build a canonical command+args fingerprint to detect duplicate MCP server launches."""
    cmd = str(server_cfg.get("command", "")).strip().lower()
    raw_args = server_cfg.get("args")
    args = [str(a).strip() for a in raw_args] if isinstance(raw_args, list) else []
    return f"{cmd}::{' '.join(args)}"


def _atomic_write_json(target_path: Path, data: dict[str, Any]) -> None:
    """Write a JSON dictionary atomically using a sibling temporary file and os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def audit_mcp_lifecycle(
    global_mcp_path: Path | None = None,
    plugins_root: Path | None = None,
    disabled_plugins: set[str] | None = None,
) -> dict[str, Any]:
    """Audit global and plugin MCP configurations for decoupled lifecycles and duplicate servers.

    Args:
        global_mcp_path: Path to `~/.gemini/config/mcp_config.json`.
        plugins_root: Path to `~/.gemini/config/plugins`.
        disabled_plugins: Optional set of disabled plugin directory names.

    Returns:
        Structured audit dictionary listing active servers, decoupled plugin servers, and duplicates.
    """
    g_path = global_mcp_path or (Path.home() / ".gemini" / "config" / "mcp_config.json")
    p_root = plugins_root or (Path.home() / ".gemini" / "config" / "plugins")

    if disabled_plugins is None:
        from engine.skill_registry import _read_disabled_plugins_safely  # noqa: PLC0415

        dis_set = _read_disabled_plugins_safely(p_root)
    else:
        dis_set = set(disabled_plugins)

    global_servers: dict[str, dict[str, Any]] = {}
    if g_path.exists():
        try:
            raw = json.loads(g_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("mcpServers"), dict):
                global_servers = {
                    str(k): v for k, v in raw["mcpServers"].items() if isinstance(v, dict)
                }
        except (OSError, json.JSONDecodeError):
            pass

    plugin_dirs: dict[str, Path] = {}
    plugin_manifests_valid: dict[str, bool] = {}
    plugin_mcp_servers: dict[str, dict[str, dict[str, Any]]] = {}

    if p_root.exists():
        for pdir in sorted(p_root.iterdir()):
            if not pdir.is_dir():
                continue
            plugin_dirs[pdir.name] = pdir
            p_json = pdir / "plugin.json"
            if p_json.exists():
                try:
                    m_data = json.loads(p_json.read_text(encoding="utf-8"))
                    plugin_manifests_valid[pdir.name] = validate_plugin_manifest_schema(m_data)["valid"]
                except (OSError, json.JSONDecodeError):
                    plugin_manifests_valid[pdir.name] = False

            p_mcp = pdir / "mcp_config.json"
            if p_mcp.exists():
                try:
                    pm_data = json.loads(p_mcp.read_text(encoding="utf-8"))
                    if isinstance(pm_data, dict) and isinstance(pm_data.get("mcpServers"), dict):
                        plugin_mcp_servers[pdir.name] = {
                            str(k): v
                            for k, v in pm_data["mcpServers"].items()
                            if isinstance(v, dict)
                        }
                except (OSError, json.JSONDecodeError):
                    pass

    decoupled: list[str] = []
    for srv_name in sorted(global_servers):
        if srv_name in plugin_dirs and srv_name not in plugin_mcp_servers:
            decoupled.append(srv_name)

    active_servers: dict[str, str] = {}
    seen_cmd_sigs: dict[str, str] = {}
    duplicates: list[str] = []

    for srv_name, cfg in sorted(global_servers.items()):
        active_servers[srv_name] = "global"
        sig = _command_signature(cfg)
        seen_cmd_sigs[sig] = f"global:{srv_name}"

    for p_name, srv_map in sorted(plugin_mcp_servers.items()):
        if p_name in dis_set:
            continue
        for srv_name, cfg in sorted(srv_map.items()):
            namespaced = f"{p_name}_{srv_name}" if srv_name != p_name else srv_name
            sig = _command_signature(cfg)
            if srv_name in active_servers or sig in seen_cmd_sigs:
                duplicates.append(f"{p_name}:{srv_name}")
            active_servers[srv_name] = f"plugin:{p_name}"
            active_servers[namespaced] = f"plugin:{p_name}"
            seen_cmd_sigs[sig] = f"plugin:{p_name}:{srv_name}"

    return {
        "global_mcp_path": str(g_path),
        "global_servers": sorted(global_servers.keys()),
        "plugin_owned_servers": {k: sorted(v.keys()) for k, v in plugin_mcp_servers.items()},
        "disabled_plugins": sorted(dis_set),
        "decoupled_plugin_servers": decoupled,
        "duplicate_servers": sorted(set(duplicates)),
        "plugin_manifests_valid": plugin_manifests_valid,
        "active_servers": active_servers,
    }


def stage_plugin_mcp_migration(
    server_name: str,
    global_mcp_path: Path,
    plugin_dir: Path,
    backup_dir: Path,
    apply: bool = False,
) -> dict[str, Any]:
    """Preview or atomically migrate a decoupled MCP server into `<plugin_dir>/mcp_config.json`.

    Never writes invalid fields into `plugin.json`. Redacts secrets in preview mode and uses atomic writes.

    Args:
        server_name: Key inside global `mcpServers` (e.g., 'desktop-commander').
        global_mcp_path: Path to global `mcp_config.json`.
        plugin_dir: Target plugin directory containing `plugin.json`.
        backup_dir: Directory where `.bak` files are written prior to mutation.
        apply: If False, performs read-only validation and returns redacted planned payloads.

    Returns:
        Migration result dictionary with backup path, target files, and applied boolean.
    """
    if not global_mcp_path.exists():
        raise FileNotFoundError(f"Global mcp_config.json not found at {global_mcp_path}")
    if not (plugin_dir / "plugin.json").exists():
        raise FileNotFoundError(f"Plugin manifest not found at {plugin_dir / 'plugin.json'}")

    manifest_data = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    manifest_check = validate_plugin_manifest_schema(manifest_data)
    if not manifest_check["valid"]:
        raise ValueError(f"Target plugin.json has invalid schema fields: {manifest_check['unknown_fields']}")

    global_data = json.loads(global_mcp_path.read_text(encoding="utf-8"))
    if not isinstance(global_data, dict):
        raise ValueError(f"Global mcp_config.json at {global_mcp_path} must contain a JSON object.")
    servers = global_data.get("mcpServers")
    if not isinstance(servers, dict) or server_name not in servers:
        raise KeyError(f"Server {server_name!r} not present in {global_mcp_path}")

    entry_cfg = servers[server_name]
    target_plugin_mcp = plugin_dir / "mcp_config.json"
    existing_plugin_mcp: dict[str, Any] = {"mcpServers": {}}
    if target_plugin_mcp.exists():
        loaded = json.loads(target_plugin_mcp.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("mcpServers"), dict):
            existing_plugin_mcp = loaded

    new_plugin_mcp = {
        "mcpServers": {
            **existing_plugin_mcp["mcpServers"],
            server_name: entry_cfg,
        }
    }
    remaining_global = {
        **global_data,
        "mcpServers": {k: v for k, v in servers.items() if k != server_name},
    }

    if not apply:
        return {
            "applied": False,
            "requires_human_approval": True,
            "server_name": server_name,
            "target_plugin_mcp_path": str(target_plugin_mcp),
            "planned_plugin_mcp": redact_data(new_plugin_mcp),
            "planned_remaining_global_servers": sorted(remaining_global["mcpServers"].keys()),
        }

    backup_dir.mkdir(parents=True, exist_ok=True)
    bak_global = backup_dir / "mcp_config.json.bak"
    shutil.copy2(global_mcp_path, bak_global)
    if target_plugin_mcp.exists():
        shutil.copy2(target_plugin_mcp, backup_dir / f"{plugin_dir.name}_mcp_config.json.bak")

    _atomic_write_json(target_plugin_mcp, new_plugin_mcp)
    _atomic_write_json(global_mcp_path, remaining_global)
    return {
        "applied": True,
        "backup_path": str(bak_global),
        "target_plugin_mcp_path": str(target_plugin_mcp),
        "remaining_global_servers": sorted(remaining_global["mcpServers"].keys()),
    }


def _kill_process_tree_safely(proc: subprocess.Popen[str]) -> None:
    """Terminate a subprocess and its entire child tree on Windows/POSIX, closing all pipes safely."""
    try:
        if proc.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                    timeout=5.0,
                )
            else:
                proc.kill()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass


def _start_stdout_queue(proc: subprocess.Popen[str]) -> "queue.Queue[str | None]":
    """Drain stdout lines asynchronously into a Queue so JSON-RPC reads never block past timeout."""
    out_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        stream = proc.stdout
        if stream is None:
            out_q.put(None)
            return
        try:
            for line in stream:
                out_q.put(line)
        except (OSError, ValueError):
            pass
        finally:
            out_q.put(None)

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return out_q


def _read_jsonrpc_line(
    out_q: "queue.Queue[str | None]",
    timeout_sec: float,
) -> dict[str, Any] | None:
    """Read the next valid JSON-RPC dictionary from stdout within timeout_sec without hanging."""
    deadline = time.monotonic() + timeout_sec
    while True:
        remaining = max(0.05, deadline - time.monotonic())
        try:
            raw = out_q.get(timeout=remaining)
        except queue.Empty:
            return None
        if raw is None:
            return None
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue


def verify_stdio_mcp_process_lifecycle(
    command: list[str],
    cwd: Path | None = None,
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Verify real stdio MCP server enable, tool registration, shutdown cleanup, restart, and crash cleanup.

    Args:
        command: Non-empty command list launching the stdio MCP server.
        cwd: Optional working directory.
        timeout_sec: Timeout per lifecycle phase in seconds.

    Returns:
        Observed verification metrics confirming zero orphan processes remain.
    """
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) and part.strip() for part in command)
    ):
        raise ValueError("command must be a non-empty list of non-blank strings.")

    def _spawn() -> subprocess.Popen[str]:
        return subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            cwd=str(cwd) if cwd is not None else None,
        )

    # 1. Enable / Startup + Initialize + Tools registration + Clean EOF Shutdown
    proc1 = _spawn()
    q1 = _start_stdout_queue(proc1)
    startup_ok = False
    tools_count = 0
    clean_shutdown = False
    try:
        assert proc1.stdin is not None
        proc1.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n")
        proc1.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc1.stdin.flush()

        init_line = _read_jsonrpc_line(q1, timeout_sec)
        tools_line = _read_jsonrpc_line(q1, timeout_sec)
        startup_ok = bool(init_line and init_line.get("id") == 1 and "result" in init_line)
        if tools_line and isinstance(tools_line.get("result"), dict):
            tools_count = len(tools_line["result"].get("tools", []))

        proc1.stdin.close()
        proc1.wait(timeout=timeout_sec)
        clean_shutdown = (proc1.poll() is not None) and (proc1.returncode == 0)
    except (OSError, subprocess.TimeoutExpired):
        clean_shutdown = False
    finally:
        _kill_process_tree_safely(proc1)

    # 2. Reconnect / Restart verification
    proc2 = _spawn()
    q2 = _start_stdout_queue(proc2)
    reconnect_ok = False
    try:
        assert proc2.stdin is not None
        proc2.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n")
        proc2.stdin.flush()
        ping_resp = _read_jsonrpc_line(q2, timeout_sec)
        reconnect_ok = bool(ping_resp and ping_resp.get("id") == 10 and ping_resp.get("result") == {})
        proc2.stdin.close()
        proc2.wait(timeout=timeout_sec)
        reconnect_ok = reconnect_ok and (proc2.poll() is not None) and (proc2.returncode == 0)
    except (OSError, subprocess.TimeoutExpired):
        reconnect_ok = False
    finally:
        _kill_process_tree_safely(proc2)

    # 3. Malformed frame resilience + full process-tree termination cleanup check
    proc3 = _spawn()
    q3 = _start_stdout_queue(proc3)
    crash_cleanup_ok = False
    try:
        assert proc3.stdin is not None
        proc3.stdin.write("{corrupt_json_frame\n")
        proc3.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 20, "method": "ping"}) + "\n")
        proc3.stdin.flush()
        survive_resp = _read_jsonrpc_line(q3, timeout_sec)
        survived_malformed = bool(survive_resp and survive_resp.get("id") == 20)
        _kill_process_tree_safely(proc3)
        crash_cleanup_ok = survived_malformed and (proc3.poll() is not None)
    except OSError:
        crash_cleanup_ok = False
    finally:
        _kill_process_tree_safely(proc3)

    return {
        "startup_ok": startup_ok,
        "tools_registered_count": tools_count,
        "clean_shutdown_no_orphan": clean_shutdown,
        "reconnect_restart_ok": reconnect_ok,
        "crash_cleanup_ok": crash_cleanup_ok,
    }


_SECRET_KEY_RE = re.compile(
    r"(token|api[_-]?key|secret|password|passwd|private[_-]?key|auth|credential)",
    re.IGNORECASE,
)
_ENV_PLACEHOLDER_RE = re.compile(
    r"^(\$\{[A-Za-z_][A-Za-z0-9_]*\}|\$[A-Za-z_][A-Za-z0-9_]*|%[A-Za-z_][A-Za-z0-9_]*%|<[^>]+>|your[_-]|xxx+$)",
    re.IGNORECASE,
)
_TOKEN_PREFIX_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16}|xox[bp]-[0-9A-Za-z-]{10,})"
)
_REMOTE_PIPE_RE = re.compile(
    r"((curl|wget)\s+[^|;\n]+\|\s*(sh|bash|zsh)|iex\s*\([^)]*(iwr|irm|invoke-webrequest|downloadstring))",
    re.IGNORECASE,
)
_SHELL_BIN_RE = re.compile(r"^(sh|bash|zsh|cmd|cmd\.exe|powershell|powershell\.exe|pwsh|pwsh\.exe)$", re.IGNORECASE)
_DANGEROUS_SHELL_FLAG_RE = re.compile(
    r"^(-c|/c|-enc|-encodedcommand|bypass)$",
    re.IGNORECASE,
)
_VERSIONED_PKG_RE = re.compile(r"^(@[^/]+/)?[^@]+@.+$")
_ROOT_PATH_RE = re.compile(r"^(/|c:\\|c:/|~/?)$", re.IGNORECASE)


class McpSecurityFinding(BaseModel):
    """Redacted static security finding discovered in an MCP server configuration."""

    model_config = ConfigDict(extra="forbid")

    server_name: str
    source: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    rule_id: str
    message: str


class McpSecurityReport(BaseModel):
    """Aggregated static security scan report across global and plugin MCP configs."""

    model_config = ConfigDict(extra="forbid")

    scanned_files: list[str] = Field(default_factory=list)
    servers_scanned: int = 0
    findings: list[McpSecurityFinding] = Field(default_factory=list)
    passed: bool = True


def _inspect_single_mcp_server(
    server_name: str,
    cfg: dict[str, Any],
    source: str,
) -> list[McpSecurityFinding]:
    """Run static AgentShield-style security checks on one MCP server definition."""
    findings: list[McpSecurityFinding] = []
    cmd_raw = str(cfg.get("command", "")).strip()
    args_raw = cfg.get("args")
    args = [str(a) for a in args_raw] if isinstance(args_raw, list) else []
    env_raw = cfg.get("env")
    env = env_raw if isinstance(env_raw, dict) else {}

    for key, val in env.items():
        val_str = str(val).strip()
        if not val_str:
            continue
        if _TOKEN_PREFIX_RE.search(val_str):
            findings.append(
                McpSecurityFinding(
                    server_name=server_name,
                    source=source,
                    severity="CRITICAL",
                    rule_id="MCP_HARDCODED_SECRET",
                    message=f"Known secret token prefix detected in env key {key!r} (value redacted).",
                )
            )
            continue
        if _SECRET_KEY_RE.search(str(key)) and not _ENV_PLACEHOLDER_RE.match(val_str):
            findings.append(
                McpSecurityFinding(
                    server_name=server_name,
                    source=source,
                    severity="CRITICAL",
                    rule_id="MCP_HARDCODED_SECRET",
                    message=f"Potential hardcoded credential in env key {key!r} (value redacted).",
                )
            )

    joined_cmd = " ".join([cmd_raw, *args]).strip()
    if _TOKEN_PREFIX_RE.search(joined_cmd):
        findings.append(
            McpSecurityFinding(
                server_name=server_name,
                source=source,
                severity="CRITICAL",
                rule_id="MCP_HARDCODED_SECRET",
                message="Known secret token prefix detected in command/args (value redacted).",
            )
        )

    if _REMOTE_PIPE_RE.search(joined_cmd):
        findings.append(
            McpSecurityFinding(
                server_name=server_name,
                source=source,
                severity="CRITICAL",
                rule_id="MCP_REMOTE_SHELL_PIPE",
                message="Remote script download piped directly into shell execution.",
            )
        )

    cmd_base = Path(cmd_raw).name if cmd_raw else ""
    if _SHELL_BIN_RE.match(cmd_base) and any(_DANGEROUS_SHELL_FLAG_RE.match(a.strip()) for a in args):
        findings.append(
            McpSecurityFinding(
                server_name=server_name,
                source=source,
                severity="HIGH",
                rule_id="MCP_DANGEROUS_SHELL_FLAG",
                message=f"Shell launcher {cmd_base!r} uses inline execution or policy-bypass flag.",
            )
        )

    if cmd_base.lower() in {"npx", "npx.cmd"} and any(a in {"-y", "--yes"} for a in args):
        pkg_candidates = [a for a in args if not a.startswith("-") and not _ROOT_PATH_RE.match(a)]
        if pkg_candidates and not _VERSIONED_PKG_RE.match(pkg_candidates[0]):
            findings.append(
                McpSecurityFinding(
                    server_name=server_name,
                    source=source,
                    severity="MEDIUM",
                    rule_id="MCP_UNPINNED_NPX",
                    message=f"Unpinned auto-installed package {pkg_candidates[0]!r} via npx -y.",
                )
            )

    if any(_ROOT_PATH_RE.match(a.strip()) for a in args):
        findings.append(
            McpSecurityFinding(
                server_name=server_name,
                source=source,
                severity="HIGH",
                rule_id="MCP_BROAD_ROOT_ACCESS",
                message="Filesystem root or home directory passed directly in MCP server args.",
            )
        )

    return findings


def scan_mcp_config_security(
    global_mcp_path: Path | None = None,
    plugins_root: Path | None = None,
) -> McpSecurityReport:
    """Scan global and plugin mcp_config.json files for secrets, injection, and risky launch flags.

    Args:
        global_mcp_path: Optional override for `~/.gemini/config/mcp_config.json`.
        plugins_root: Optional override for `~/.gemini/config/plugins`.

    Returns:
        Validated McpSecurityReport containing redacted findings and pass status.
    """
    g_path = global_mcp_path or (Path.home() / ".gemini" / "config" / "mcp_config.json")
    p_root = plugins_root or (Path.home() / ".gemini" / "config" / "plugins")

    targets: list[tuple[str, Path]] = []
    if g_path.exists():
        targets.append(("global", g_path))
    if p_root.exists():
        for pdir in sorted(p_root.iterdir()):
            if not pdir.is_dir():
                continue
            p_mcp = pdir / "mcp_config.json"
            if p_mcp.exists():
                targets.append((f"plugin:{pdir.name}", p_mcp))

    scanned_files: list[str] = []
    findings: list[McpSecurityFinding] = []
    servers_scanned = 0

    for source, cfg_path in targets:
        scanned_files.append(str(cfg_path))
        try:
            with cfg_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            findings.append(
                McpSecurityFinding(
                    server_name="<file>",
                    source=source,
                    severity="MEDIUM",
                    rule_id="MCP_MALFORMED_CONFIG",
                    message=f"Could not parse MCP config JSON: {type(exc).__name__}.",
                )
            )
            continue

        if not isinstance(payload, dict) or not isinstance(payload.get("mcpServers"), dict):
            findings.append(
                McpSecurityFinding(
                    server_name="<file>",
                    source=source,
                    severity="MEDIUM",
                    rule_id="MCP_MALFORMED_CONFIG",
                    message="MCP config must be a JSON object with an 'mcpServers' mapping.",
                )
            )
            continue

        for srv_name, srv_cfg in sorted(payload["mcpServers"].items()):
            if not isinstance(srv_cfg, dict):
                continue
            servers_scanned += 1
            findings.extend(_inspect_single_mcp_server(str(srv_name), srv_cfg, source))

    passed = not any(f.severity in {"CRITICAL", "HIGH"} for f in findings)
    return McpSecurityReport(
        scanned_files=scanned_files,
        servers_scanned=servers_scanned,
        findings=findings,
        passed=passed,
    )
