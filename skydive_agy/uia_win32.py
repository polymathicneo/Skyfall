"""Native Windows UI Automation (Accessibility Tree) query helper — zero MCP.

Backends (tried in order of speed):
1. `com-uia`: Direct C++ COM via `uiautomation` (`comtypes`) — ~10-40 ms, no PowerShell.
2. `ps-warm`: Persistent warm `.NET UIAutomationClient` worker over NDJSON — ~50-80 ms.
3. `ps-cold`: One-shot PowerShell `-EncodedCommand` fallback — ~900-1,300 ms.

Includes Chromium/Brave/Edge Web-DOM wake-up (`Chrome_RenderWidgetHostHWND`) so browser
links, tabs, and page buttons populate in `tree` and `click-text`.
"""

from __future__ import annotations

import base64
import collections
import ctypes
import json
import queue as _queue
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .direct_bridge import focus_window
from .screen import ensure_dpi_aware

DEFAULT_CONTROL_TYPES = (
    "Button",
    "Hyperlink",
    "TabItem",
    "MenuItem",
    "ListItem",
    "Edit",
    "ComboBox",
    "CheckBox",
    "RadioButton",
    "TreeItem",
    "DataItem",
    "MenuBar",
)

_BROWSER_HINTS = ("brave", "chrome", "edge", "chromium")


@dataclass(frozen=True)
class UIElementInfo:
    """Single visible interactive UI element returned by Windows UI Automation."""

    name: str
    control_type: str
    x: int
    y: int
    left: int
    top: int
    width: int
    height: int
    automation_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _encode_ps_script(script: str) -> str:
    return base64.b64encode(script.encode("utf-16le")).decode("ascii")


def _find_chromium_render_hwnds(parent_hwnd: int) -> list[int]:
    """Enumerate child `Chrome_RenderWidgetHostHWND` handles to wake dormant web accessibility."""
    if sys.platform != "win32" or not parent_hwnd:
        return []
    user32 = ctypes.windll.user32
    found: list[int] = []
    cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _cb(child_hwnd: int, _lparam: int) -> bool:
        buf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(child_hwnd, buf, 128)
        if buf.value == "Chrome_RenderWidgetHostHWND":
            found.append(int(child_hwnd))
        return True

    user32.EnumChildWindows(int(parent_hwnd), cb_type(_cb), 0)
    return found


def _query_hwnd_com_uia(
    hwnd: int,
    window_title: str,
    *,
    name_filter: str | None = None,
    control_types: tuple[str, ...] = DEFAULT_CONTROL_TYPES,
    limit: int = 80,
    max_depth: int = 14,
    max_nodes: int = 1200,
) -> list[UIElementInfo]:
    """Query visible interactive elements via direct C++ COM (`uiautomation`)."""
    import uiautomation as auto  # type: ignore[import-not-found]

    ensure_dpi_aware()
    needle = (name_filter or "").strip().lower()
    allowed = {ct.strip() for ct in control_types if ct.strip()}
    cap = max(1, int(limit))
    results: list[UIElementInfo] = []

    with auto.UIAutomationInitializerInThread():
        roots = [auto.ControlFromHandle(int(hwnd))]
        # Wake Chromium/Brave/Edge renderer accessibility tree when applicable.
        if any(hint in window_title.lower() for hint in _BROWSER_HINTS):
            for ch in _find_chromium_render_hwnds(int(hwnd)):
                try:
                    render_ctrl = auto.ControlFromHandle(ch)
                    if render_ctrl is not None:
                        try:
                            _ = render_ctrl.GetChildren()
                        except Exception:
                            pass
                        try:
                            leg = render_ctrl.GetLegacyIAccessiblePattern()
                            if leg is not None:
                                _ = leg.Name
                        except Exception:
                            pass
                        roots.append(render_ctrl)
                except Exception:
                    pass

        seen_runtime_ids: set[tuple[int, ...]] = set()
        visited = 0
        queue: collections.deque[tuple[Any, int]] = collections.deque()
        for r in roots:
            if r is not None:
                queue.append((r, 0))

        while queue and len(results) < cap and visited < max_nodes:
            ctrl, depth = queue.popleft()
            visited += 1
            try:
                if ctrl.IsOffscreen:
                    continue
                ct_raw = str(ctrl.ControlTypeName or "")
                ct = ct_raw[:-7] if ct_raw.endswith("Control") else ct_raw
                rect = ctrl.BoundingRectangle
                rw = int(rect.right - rect.left)
                rh = int(rect.bottom - rect.top)

                if rw > 1 and rh > 1 and (not allowed or ct in allowed):
                    name = str(ctrl.Name or "").strip()
                    if name and (not needle or needle in name.lower()):
                        rid: tuple[int, ...] = ()
                        try:
                            rid = tuple(int(v) for v in (ctrl.GetRuntimeId() or ()))
                        except Exception:
                            rid = (int(rect.left), int(rect.top), rw, rh, hash(name))
                        if rid not in seen_runtime_ids:
                            seen_runtime_ids.add(rid)
                            results.append(
                                UIElementInfo(
                                    name=name,
                                    control_type=ct,
                                    x=int(rect.left + rw // 2),
                                    y=int(rect.top + rh // 2),
                                    left=int(rect.left),
                                    top=int(rect.top),
                                    width=rw,
                                    height=rh,
                                    automation_id=str(ctrl.AutomationId or ""),
                                )
                            )
                if depth < max_depth and len(results) < cap:
                    for child in ctrl.GetChildren():
                        queue.append((child, depth + 1))
            except Exception:
                continue

    return results


def _build_uia_ps_script(
    hwnd: int,
    name_filter: str | None,
    control_types: tuple[str, ...],
    limit: int,
) -> str:
    types_ps = json.dumps(list(control_types)).replace("'", "''")
    filter_ps = json.dumps((name_filter or "").strip().lower()).replace("'", "''")
    return f"""
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class UiaDpiHelper {{
    [DllImport("user32.dll")]
    public static extern IntPtr SetProcessDpiAwarenessContext(IntPtr value);
}}
"@ -ErrorAction SilentlyContinue | Out-Null
try {{ [UiaDpiHelper]::SetProcessDpiAwarenessContext([IntPtr](-4)) | Out-Null }} catch {{}}
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$hwnd = [IntPtr]{int(hwnd)}
$win = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
if ($null -eq $win) {{ Write-Output '[]'; exit 0 }}
$allowedTypes = ConvertFrom-Json '{types_ps}'
$filter = ConvertFrom-Json '{filter_ps}'
$limit = {int(max(1, limit))}
$cond = [System.Windows.Automation.Condition]::TrueCondition
$all = $win.FindAll([System.Windows.Automation.TreeScope]::Descendants, $cond)
$results = New-Object System.Collections.ArrayList
for ($i = 0; $i -lt $all.Count; $i++) {{
    if ($results.Count -ge $limit) {{ break }}
    $el = $all.Item($i)
    try {{
        $cur = $el.Current
        if ($cur.IsOffscreen) {{ continue }}
        $ct = ($cur.ControlType.ProgrammaticName -replace '^ControlType\\.', '')
        if ($allowedTypes.Count -gt 0 -and ($allowedTypes -notcontains $ct)) {{ continue }}
        $name = [string]$cur.Name
        if ([string]::IsNullOrWhiteSpace($name)) {{ continue }}
        if ($filter.Length -gt 0 -and ($name.ToLowerInvariant().IndexOf($filter) -lt 0)) {{ continue }}
        $r = $cur.BoundingRectangle
        if ([double]::IsInfinity($r.X) -or [double]::IsNaN($r.X) -or $r.Width -le 1 -or $r.Height -le 1) {{ continue }}
        $obj = [PSCustomObject]@{{
            name = $name.Trim()
            control_type = $ct
            x = [int][Math]::Round($r.X + ($r.Width / 2.0))
            y = [int][Math]::Round($r.Y + ($r.Height / 2.0))
            left = [int][Math]::Round($r.X)
            top = [int][Math]::Round($r.Y)
            width = [int][Math]::Round($r.Width)
            height = [int][Math]::Round($r.Height)
            automation_id = [string]$cur.AutomationId
        }}
        [void]$results.Add($obj)
    }} catch {{}}
}}
if ($results.Count -eq 0) {{
    Write-Output '[]'
}} else {{
    $results | ConvertTo-Json -Compress -Depth 3
}}
""".strip()


_WARM_PS_WORKER_SCRIPT = r"""
$ErrorActionPreference = 'Continue'
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class UiaWarmDpiHelper {
    [DllImport("user32.dll")]
    public static extern IntPtr SetProcessDpiAwarenessContext(IntPtr value);
    public delegate bool EnumChildProc(IntPtr hwnd, IntPtr lParam);
    [DllImport("user32.dll")]
    public static extern bool EnumChildWindows(IntPtr hWndParent, EnumChildProc lpEnumFunc, IntPtr lParam);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern int GetClassNameW(IntPtr hWnd, System.Text.StringBuilder lpClassName, int nMaxCount);
}
"@ -ErrorAction SilentlyContinue | Out-Null
try { [UiaWarmDpiHelper]::SetProcessDpiAwarenessContext([IntPtr](-4)) | Out-Null } catch {}
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()
while ($null -ne ($line = [Console]::In.ReadLine())) {
    if ([string]::IsNullOrWhiteSpace($line)) { continue }
    try {
        $req = $line | ConvertFrom-Json
        if ($req.op -eq 'quit') { break }
        $hwnd = [IntPtr][long]$req.hwnd
        $roots = New-Object System.Collections.ArrayList
        # Wake dormant Chromium/Brave/Edge renderer accessibility tree when requested.
        if ($req.wake_chromium -eq $true) {
            $script:renderHwnds = New-Object System.Collections.ArrayList
            $cb = [UiaWarmDpiHelper+EnumChildProc]{
                param([IntPtr]$ch, [IntPtr]$lp)
                $sb = New-Object System.Text.StringBuilder 128
                [void][UiaWarmDpiHelper]::GetClassNameW($ch, $sb, 128)
                if ($sb.ToString() -eq 'Chrome_RenderWidgetHostHWND') {
                    [void]$script:renderHwnds.Add($ch)
                }
                return $true
            }
            [void][UiaWarmDpiHelper]::EnumChildWindows($hwnd, $cb, [IntPtr]::Zero)
            foreach ($rh in $script:renderHwnds) {
                try {
                    $rc = [System.Windows.Automation.AutomationElement]::FromHandle($rh)
                    if ($null -ne $rc) {
                        $tc = [System.Windows.Automation.Condition]::TrueCondition
                        [void]$rc.FindFirst([System.Windows.Automation.TreeScope]::Children, $tc)
                        [void]$roots.Add($rc)
                    }
                } catch {}
            }
        }
        $win = [System.Windows.Automation.AutomationElement]::FromHandle($hwnd)
        if ($null -ne $win) {
            $roots.Insert(0, $win)
        }
        if ($roots.Count -eq 0) {
            [Console]::Out.WriteLine('[]')
            [Console]::Out.Flush()
            continue
        }
        $allowedTypes = @($req.control_types)
        $filter = ([string]$req.name_filter).Trim().ToLowerInvariant()
        $limit = [int]$req.limit
        $seen = New-Object 'System.Collections.Generic.HashSet[string]'
        $results = New-Object System.Collections.ArrayList
        foreach ($root in $roots) {
            if ($results.Count -ge $limit) { break }
            try {
                $all = $root.FindAll([System.Windows.Automation.TreeScope]::Descendants, [System.Windows.Automation.Condition]::TrueCondition)
            } catch { continue }
            for ($i = 0; $i -lt $all.Count; $i++) {
                if ($results.Count -ge $limit) { break }
                $el = $all.Item($i)
                try {
                    $cur = $el.Current
                    if ($cur.IsOffscreen) { continue }
                    $ct = ($cur.ControlType.ProgrammaticName -replace '^ControlType\.', '')
                    if ($allowedTypes.Count -gt 0 -and ($allowedTypes -notcontains $ct)) { continue }
                    $name = [string]$cur.Name
                    if ([string]::IsNullOrWhiteSpace($name)) { continue }
                    if ($filter.Length -gt 0 -and ($name.ToLowerInvariant().IndexOf($filter) -lt 0)) { continue }
                    $r = $cur.BoundingRectangle
                    if ([double]::IsInfinity($r.X) -or [double]::IsNaN($r.X) -or $r.Width -le 1 -or $r.Height -le 1) { continue }
                    $ridKey = ''
                    try {
                        $rid = $el.GetRuntimeId()
                        if ($null -ne $rid -and $rid.Length -gt 0) { $ridKey = ($rid -join ',') }
                    } catch {}
                    $trimName = $name.Trim()
                    if (-not $ridKey) {
                        $ridKey = "$trimName|$($r.X)|$($r.Y)|$($r.Width)|$($r.Height)"
                    }
                    if (-not $seen.Add($ridKey)) { continue }
                    $obj = [PSCustomObject]@{
                        name = $trimName
                        control_type = $ct
                        x = [int][Math]::Round($r.X + ($r.Width / 2.0))
                        y = [int][Math]::Round($r.Y + ($r.Height / 2.0))
                        left = [int][Math]::Round($r.X)
                        top = [int][Math]::Round($r.Y)
                        width = [int][Math]::Round($r.Width)
                        height = [int][Math]::Round($r.Height)
                        automation_id = [string]$cur.AutomationId
                    }
                    [void]$results.Add($obj)
                } catch {}
            }
        }
        if ($results.Count -eq 0) {
            [Console]::Out.WriteLine('[]')
        } else {
            $json = $results | ConvertTo-Json -Compress -Depth 3
            if ($results.Count -eq 1 -and -not $json.StartsWith('[')) { $json = "[$json]" }
            [Console]::Out.WriteLine($json)
        }
    } catch {
        [Console]::Out.WriteLine('[]')
    }
    [Console]::Out.Flush()
}
""".strip()


class PersistentUiaWorker:
    """Keeps one `.NET UIAutomationClient` PowerShell worker warm over stdin/stdout NDJSON."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._out_q: _queue.Queue[str | None] = _queue.Queue()

    def _start_reader(self, proc: subprocess.Popen[str]) -> _queue.Queue[str | None]:
        out_q: _queue.Queue[str | None] = _queue.Queue()

        def _read_loop() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    out_q.put(line)
            except Exception:
                pass
            finally:
                out_q.put(None)

        threading.Thread(target=_read_loop, daemon=True).start()
        return out_q

    def _ensure_started(self, timeout_sec: float = 6.0) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self.close()
        encoded = _encode_ps_script(_WARM_PS_WORKER_SCRIPT)
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        out_q = self._start_reader(proc)
        try:
            ready_line = out_q.get(timeout=timeout_sec)
        except _queue.Empty as exc:
            self._terminate_proc(proc)
            raise RuntimeError("Persistent UIA worker timed out before ready signal.") from exc
        if not ready_line or not ready_line.strip():
            self._terminate_proc(proc)
            raise RuntimeError("Persistent UIA worker exited before ready signal.")
        self._proc = proc
        self._out_q = out_q
        return proc

    def query(
        self,
        hwnd: int,
        *,
        name_filter: str | None = None,
        control_types: tuple[str, ...] = DEFAULT_CONTROL_TYPES,
        limit: int = 80,
        wake_chromium: bool = False,
        timeout_sec: float = 8.0,
    ) -> list[UIElementInfo]:
        with self._lock:
            proc = self._ensure_started(timeout_sec=min(6.0, timeout_sec))
            assert proc.stdin is not None
            # Drain any stale buffered lines before issuing a new query.
            while True:
                try:
                    self._out_q.get_nowait()
                except _queue.Empty:
                    break
            req = {
                "op": "query",
                "hwnd": int(hwnd),
                "name_filter": (name_filter or "").strip(),
                "control_types": list(control_types),
                "limit": int(max(1, limit)),
                "wake_chromium": bool(wake_chromium),
            }
            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
                line = self._out_q.get(timeout=timeout_sec)
            except _queue.Empty as exc:
                self.close()
                raise TimeoutError(f"Persistent UIA worker timed out after {timeout_sec}s.") from exc
            except Exception:
                self.close()
                raise
            if not line:
                self.close()
                raise RuntimeError("Persistent UIA worker closed unexpectedly.")
            return parse_uia_json(line)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        try:
            if proc.stdin is not None:
                proc.stdin.write('{"op":"quit"}\n')
                proc.stdin.flush()
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            self._terminate_proc(proc)


def parse_uia_json(raw_stdout: str) -> list[UIElementInfo]:
    """Parse JSON array or single object returned by the UIA probe."""
    text = raw_stdout.strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        return []
    elements: list[UIElementInfo] = []
    for row in items:
        if not isinstance(row, dict):
            continue
        name = str(row.get("name", "")).strip()
        if not name:
            continue
        elements.append(
            UIElementInfo(
                name=name,
                control_type=str(row.get("control_type", "")),
                x=int(row.get("x", 0)),
                y=int(row.get("y", 0)),
                left=int(row.get("left", 0)),
                top=int(row.get("top", 0)),
                width=int(row.get("width", 0)),
                height=int(row.get("height", 0)),
                automation_id=str(row.get("automation_id", "")),
            )
        )
    return elements


def query_window_elements_fast(
    window_title: str,
    *,
    hwnd: int | None = None,
    name_filter: str | None = None,
    control_types: tuple[str, ...] = DEFAULT_CONTROL_TYPES,
    limit: int = 80,
    timeout_sec: float = 8.0,
    worker: PersistentUiaWorker | None = None,
    focus: bool = True,
) -> tuple[dict[str, Any], list[UIElementInfo], str, int]:
    """Query visible interactive elements via fastest available backend (`com-uia` -> `ps-warm` -> `ps-cold`)."""
    if sys.platform != "win32":
        return {}, [], "unavailable", 0

    from .direct_bridge import WindowMatch, find_windows

    if hwnd is not None and int(hwnd) > 0:
        target_hwnd = int(hwnd)
        user32 = ctypes.windll.user32
        rect = wintypes.RECT()
        user32.GetWindowRect(target_hwnd, ctypes.byref(rect))
        matched = WindowMatch(
            hwnd=target_hwnd,
            title=window_title,
            left=int(rect.left),
            top=int(rect.top),
            right=int(rect.right),
            bottom=int(rect.bottom),
            width=max(0, int(rect.right - rect.left)),
            height=max(0, int(rect.bottom - rect.top)),
            is_minimized=bool(user32.IsIconic(target_hwnd)),
        )
    elif focus:
        matched = focus_window(window_title)
    else:
        cands = find_windows(title_substring=window_title, limit=20, include_minimized=True)
        non_min = [c for c in cands if not c.is_minimized]
        matched = non_min[0] if non_min else (cands[0] if cands else None)
    if matched is None:
        raise LookupError(f"No visible window matching '{window_title}'.")

    is_browser = any(hint in matched.title.lower() for hint in _BROWSER_HINTS)
    t0 = time.perf_counter()
    # 1. Warm persistent .NET UIA worker (benchmarked 1.6x-8.3x faster than Python COM BFS)
    if worker is not None:
        try:
            elements = worker.query(
                matched.hwnd,
                name_filter=name_filter,
                control_types=control_types,
                limit=limit,
                wake_chromium=is_browser,
                timeout_sec=timeout_sec,
            )
            # If Chromium web DOM woke late and missed a named query, fall through to com-uia.
            if elements or not is_browser or not (name_filter or "").strip():
                return matched.to_dict(), elements, "ps-warm", int(round((time.perf_counter() - t0) * 1000))
        except Exception:
            pass

    # 2. Direct C++ COM UI Automation (fast fallback when no persistent worker is supplied)
    try:
        elements = _query_hwnd_com_uia(
            matched.hwnd,
            matched.title,
            name_filter=name_filter,
            control_types=control_types,
            limit=limit,
        )
        return matched.to_dict(), elements, "com-uia", int(round((time.perf_counter() - t0) * 1000))
    except Exception:
        pass

    # 3. Cold PowerShell fallback
    script = _build_uia_ps_script(
        hwnd=matched.hwnd,
        name_filter=name_filter,
        control_types=control_types,
        limit=limit,
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", _encode_ps_script(script)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"UI Automation query failed (exit {proc.returncode}): {err[:300]}")
    return (
        matched.to_dict(),
        parse_uia_json(proc.stdout),
        "ps-cold",
        int(round((time.perf_counter() - t0) * 1000)),
    )


def query_window_elements(
    window_title: str,
    *,
    name_filter: str | None = None,
    control_types: tuple[str, ...] = DEFAULT_CONTROL_TYPES,
    limit: int = 80,
    timeout_sec: float = 8.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    worker: PersistentUiaWorker | None = None,
) -> tuple[dict[str, Any], list[UIElementInfo]]:
    """Focus the matching window and return its visible interactive UI Automation elements."""
    if runner is not None:
        matched = focus_window(window_title)
        if matched is None:
            raise LookupError(f"No visible window matching '{window_title}'.")
        script = _build_uia_ps_script(
            hwnd=matched.hwnd,
            name_filter=name_filter,
            control_types=control_types,
            limit=limit,
        )
        proc = runner(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", _encode_ps_script(script)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"UI Automation query failed (exit {proc.returncode}): {err[:300]}")
        return matched.to_dict(), parse_uia_json(proc.stdout)

    win_meta, elements, _backend, _ms = query_window_elements_fast(
        window_title,
        name_filter=name_filter,
        control_types=control_types,
        limit=limit,
        timeout_sec=timeout_sec,
        worker=worker,
    )
    return win_meta, elements


def pick_best_element(elements: list[UIElementInfo], target_name: str) -> UIElementInfo | None:
    """Choose exact case-insensitive match first, then starts-with, then substring match."""
    needle = target_name.strip().lower()
    if not needle:
        return None
    for el in elements:
        if el.name.lower() == needle:
            return el
    for el in elements:
        if el.name.lower().startswith(needle):
            return el
    for el in elements:
        if needle in el.name.lower():
            return el
    return None
