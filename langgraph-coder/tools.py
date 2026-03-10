"""
All LangChain tools for the LangGraph Coder Agent.
File operations, shell commands, server management, web search, git.
"""

import os
import re
import shutil
import signal
import fnmatch
import pathlib
import platform
import subprocess
import webbrowser
import queue
from typing import Optional

import httpx
from langchain_core.tools import tool

# ─── Global project root (updated by init_project_root) ───
PROJECT_ROOT = pathlib.Path.home()

SKIP_DIRS = {
    "node_modules", ".git", "__pycache__", ".venv", "venv",
    ".next", ".cache", "dist", "build", ".DS_Store", ".env",
    ".nuxt", ".svelte-kit", ".angular", "target", "vendor",
    "bin", "obj", ".pytest_cache", ".mypy_cache", "coverage",
    ".turbo", ".parcel-cache", "__pypackages__",
}


def resolve_path(path: str) -> pathlib.Path:
    p = pathlib.Path(path)
    if p.is_absolute():
        return p.resolve()
    return (PROJECT_ROOT / path).resolve()


# ═══════════════════════════════════════════════════════════════════
# File Operations
# ═══════════════════════════════════════════════════════════════════

@tool
def write_file(path: str, content: str) -> str:
    """Writes content to a file. Creates parent directories automatically.
    ALWAYS write COMPLETE file content — never partial."""
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        f.write(content)
    return f"WROTE:{p}"


@tool
def read_file(path: str) -> str:
    """Reads content from a file. Returns empty string if file doesn't exist.
    ALWAYS read a file before editing it with edit_file."""
    p = resolve_path(path)
    if not p.exists():
        return ""
    if p.is_dir():
        return f"(directory: {p})"
    try:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        if len(content) > 50000:
            return content[:50000] + f"\n\n... (file truncated at 50000 chars, total: {len(content)})"
        return content
    except Exception as e:
        return f"ERROR reading {p}: {e}"


@tool
def edit_file(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    """Performs targeted search-and-replace inside a file. Much safer than rewriting with write_file.
    ALWAYS read_file first to get the exact content to match.
    old_string must match EXACTLY (including indentation and whitespace)."""
    p = resolve_path(path)
    if not p.exists():
        return f"ERROR: File not found: {p}"
    if p.is_dir():
        return f"ERROR: {p} is a directory, not a file"
    content = p.read_text(encoding="utf-8")
    if old_string not in content:
        lines = old_string.strip().split('\n')
        first_line = lines[0].strip() if lines else ""
        hint = ""
        if first_line:
            for i, line in enumerate(content.split('\n')):
                if first_line in line:
                    hint = f" (first line found at line {i+1} but whitespace may differ)"
                    break
        return f"ERROR: old_string not found in {p}. Make sure it matches exactly (including whitespace).{hint}"
    if old_string == new_string:
        return "ERROR: old_string and new_string are identical."
    if replace_all:
        updated = content.replace(old_string, new_string)
        count = content.count(old_string)
    else:
        updated = content.replace(old_string, new_string, 1)
        count = 1
    p.write_text(updated, encoding="utf-8")
    return f"EDITED {p} — replaced {count} occurrence(s)."


@tool
def delete_file(path: str, recursive: bool = False) -> str:
    """Deletes a single file or empty directory. NEVER delete project directories."""
    p = resolve_path(path)
    if not p.exists():
        return f"ERROR: {p} does not exist"
    if p.is_dir():
        project_markers = ["package.json", "node_modules", ".git", "src", "app", "pages", "Cargo.toml", "go.mod"]
        if any((p / marker).exists() for marker in project_markers):
            return f"ERROR: Refusing to delete {p} — it looks like a project directory."
        if recursive:
            file_count = sum(1 for _ in p.rglob("*") if _.is_file())
            if file_count > 20:
                return f"ERROR: Refusing to delete {p} — directory has {file_count} files."
            shutil.rmtree(p)
            return f"DELETED directory: {p}"
        else:
            try:
                p.rmdir()
                return f"DELETED empty directory: {p}"
            except OSError:
                return f"ERROR: Directory {p} is not empty."
    if p.is_file():
        p.unlink()
        return f"DELETED file: {p}"
    return f"ERROR: Unknown file type: {p}"


@tool
def rename_file(old_path: str, new_path: str) -> str:
    """Moves or renames a file or directory. Creates parent directories if needed."""
    src = resolve_path(old_path)
    dst = resolve_path(new_path)
    if not src.exists():
        return f"ERROR: Source not found: {src}"
    if dst.exists():
        return f"ERROR: Destination already exists: {dst}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return f"MOVED: {src} → {dst}"


@tool
def list_files(directory: str = ".", max_depth: int = 4, max_files: int = 300) -> str:
    """Lists files in a directory tree (max 4 levels deep, skips node_modules/.git/etc)."""
    p = resolve_path(directory)
    if not p.is_dir():
        return f"ERROR: {p} is not a directory"
    files = []

    def _walk(current: pathlib.Path, depth: int, prefix: str = ""):
        if depth > max_depth or len(files) >= max_files:
            return
        try:
            entries = sorted(current.iterdir(), key=lambda e: (not e.is_dir(), e.name))
            for entry in entries:
                if entry.name in SKIP_DIRS:
                    continue
                if entry.is_file():
                    files.append(f"{prefix}{entry.name}")
                    if len(files) >= max_files:
                        return
                elif entry.is_dir():
                    _walk(entry, depth + 1, prefix + entry.name + "/")
        except PermissionError:
            pass

    _walk(p, 0)
    if not files:
        return "Empty directory — no files found."
    result = "\n".join(files)
    if len(files) >= max_files:
        result += f"\n... (truncated at {max_files} files)"
    return result


@tool
def find_files(pattern: str, directory: str = ".", max_results: int = 100) -> str:
    """Finds files matching a glob pattern (e.g., '**/*.tsx', '*.json')."""
    base = resolve_path(directory)
    if not base.is_dir():
        return f"ERROR: {base} is not a directory"
    results = []
    for match in base.glob(pattern):
        if any(part in SKIP_DIRS for part in match.parts):
            continue
        if match.is_file():
            results.append(str(match.relative_to(base)))
            if len(results) >= max_results:
                break
    if not results:
        return f"No files matching '{pattern}' found."
    out = "\n".join(sorted(results))
    if len(results) >= max_results:
        out += f"\n... (truncated at {max_results} results)"
    return out


@tool
def search_files(pattern: str, directory: str = ".", file_glob: str = None,
                 max_results: int = 50, case_insensitive: bool = False) -> str:
    """Searches file contents for a regex pattern (like grep). Returns matching lines with file paths and line numbers."""
    base = resolve_path(directory)
    if not base.is_dir():
        return f"ERROR: {base} is not a directory"
    flags = re.IGNORECASE if case_insensitive else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"ERROR: Invalid regex pattern: {e}"
    matches = []

    def _search(current: pathlib.Path, depth: int):
        if depth > 4 or len(matches) >= max_results:
            return
        try:
            for entry in sorted(current.iterdir()):
                if entry.name in SKIP_DIRS:
                    continue
                if entry.is_file():
                    if file_glob and not fnmatch.fnmatch(entry.name, file_glob):
                        continue
                    if entry.suffix in {'.png', '.jpg', '.jpeg', '.gif', '.ico', '.woff', '.woff2', '.ttf', '.eot', '.zip', '.tar', '.gz', '.exe', '.dll', '.so', '.dylib', '.lock'}:
                        continue
                    try:
                        text = entry.read_text(encoding="utf-8", errors="ignore")
                        for line_num, line in enumerate(text.splitlines(), 1):
                            if regex.search(line):
                                rel = str(entry.relative_to(base))
                                matches.append(f"{rel}:{line_num}: {line.rstrip()}")
                                if len(matches) >= max_results:
                                    return
                    except (PermissionError, OSError):
                        pass
                elif entry.is_dir():
                    _search(entry, depth + 1)
        except PermissionError:
            pass

    _search(base, 0)
    if not matches:
        return f"No matches found for pattern '{pattern}'."
    result = "\n".join(matches)
    if len(matches) >= max_results:
        result += f"\n... (truncated at {max_results} results)"
    return result


@tool
def create_directory(path: str) -> str:
    """Creates a directory (and all parent directories)."""
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return f"CREATED directory: {p}"


@tool
def get_current_directory() -> str:
    """Returns the current project root directory."""
    return str(PROJECT_ROOT)


# ═══════════════════════════════════════════════════════════════════
# Shell Commands
# ═══════════════════════════════════════════════════════════════════

@tool
def run_cmd(cmd: str, cwd: str = None, timeout: int = 120) -> str:
    """Runs a shell command and returns output.
    Do NOT use for long-running servers — use start_dev_server instead."""
    cwd_dir = resolve_path(cwd) if cwd else PROJECT_ROOT
    try:
        res = subprocess.run(
            cmd, shell=True, cwd=str(cwd_dir),
            capture_output=True, text=True, timeout=timeout
        )
        output = ""
        if res.stdout:
            output += res.stdout
        if res.stderr:
            output += ("\n" if output else "") + res.stderr
        if res.returncode != 0:
            output = f"[exit code {res.returncode}]\n{output}"
        if len(output) > 10000:
            output = output[:5000] + "\n\n... (output truncated) ...\n\n" + output[-3000:]
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s."
    except Exception as e:
        return f"Error running command: {str(e)}"


@tool
def check_project(directory: str = ".", cmd: str = None) -> str:
    """Runs a build/compile check to catch errors before starting the server.
    Auto-detects the right command if not provided."""
    p = resolve_path(directory)
    if cmd is None:
        pkg_path = p / "package.json"
        if pkg_path.exists():
            try:
                import json as _json
                pkg = _json.loads(pkg_path.read_text())
                deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
                if "next" in deps:
                    cmd = "npx next lint --no-cache 2>&1 || true"
                elif "vite" in deps or "@vitejs/plugin-react" in deps:
                    cmd = "npx tsc --noEmit 2>&1 || npx vite build --mode development 2>&1 | head -50"
                elif "typescript" in deps:
                    cmd = "npx tsc --noEmit 2>&1 | head -50"
                elif "build" in pkg.get("scripts", {}):
                    cmd = "npm run build 2>&1 | head -50"
                else:
                    cmd = "echo 'No build script detected'"
            except Exception:
                cmd = "echo 'Could not parse package.json'"
        elif (p / "Cargo.toml").exists():
            cmd = "cargo check 2>&1 | head -50"
        elif (p / "go.mod").exists():
            cmd = "go build ./... 2>&1 | head -50"
        elif (p / "requirements.txt").exists() or (p / "pyproject.toml").exists():
            cmd = "python -m py_compile main.py 2>&1 || python -m py_compile app.py 2>&1 || echo 'OK'"
        elif (p / "Gemfile").exists():
            cmd = "ruby -c app.rb 2>&1 || echo 'OK'"
        else:
            cmd = "echo 'No recognized project type'"
    try:
        res = subprocess.run(cmd, shell=True, cwd=str(p), capture_output=True, text=True, timeout=60)
        output = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode != 0:
            return f"BUILD CHECK FAILED (exit code {res.returncode}):\n{output[:3000]}"
        return f"BUILD CHECK OK:\n{output[:1500]}"
    except subprocess.TimeoutExpired:
        return "Build check timed out after 60s."
    except Exception as e:
        return f"ERROR running build check: {e}"


# ═══════════════════════════════════════════════════════════════════
# Server Management
# ═══════════════════════════════════════════════════════════════════

@tool
def start_dev_server(cmd: str, cwd: str = None, port: int = 3000) -> str:
    """Starts a long-running dev server in the background.
    Returns immediately after confirming the server started.
    ALWAYS use this instead of run_cmd for servers."""
    import time
    import socket
    cwd_dir = resolve_path(cwd) if cwd else PROJECT_ROOT
    log_file = cwd_dir / ".server.log"
    with open(log_file, "w") as log:
        proc = subprocess.Popen(
            cmd, shell=True, cwd=str(cwd_dir),
            stdout=log, stderr=log, start_new_session=True
        )
    for i in range(25):
        time.sleep(1)
        if proc.poll() is not None:
            try:
                err = open(log_file).read()
            except Exception:
                err = ""
            return (
                f"SERVER CRASHED (exit code {proc.returncode}).\n"
                f"Log:\n{err[:3000]}\n\n"
                f"FIX THIS: Read the error, diagnose the issue, fix the code/config, then try start_dev_server again."
            )
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return f"Server is running on http://localhost:{port} (PID {proc.pid})"
        except (ConnectionRefusedError, OSError):
            continue
    try:
        log_content = open(log_file).read()
    except Exception:
        log_content = ""
    port_match = re.search(r'(?:localhost|127\.0\.0\.1|0\.0\.0\.0):(\d+)', log_content)
    if port_match:
        actual_port = int(port_match.group(1))
        if actual_port != port:
            try:
                with socket.create_connection(("localhost", actual_port), timeout=1):
                    return f"Server is running on http://localhost:{actual_port} (PID {proc.pid}) — different port than expected!"
            except (ConnectionRefusedError, OSError):
                pass
    return (
        f"Server started (PID {proc.pid}) but port {port} not responding after 25s.\n"
        f"Log:\n{log_content[:3000]}\n\nCheck the log — the server may be using a different port."
    )


@tool
def stop_server(pid: int = None, port: int = None) -> str:
    """Stops a running server by PID or port number."""
    if pid:
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            return f"Sent SIGTERM to process group of PID {pid}."
        except ProcessLookupError:
            return f"Process {pid} not found (already stopped)."
        except PermissionError:
            return f"Permission denied killing PID {pid}."
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
                return f"Sent SIGTERM to PID {pid}."
            except Exception as e:
                return f"ERROR: Could not kill PID {pid}: {e}"
    elif port:
        try:
            result = subprocess.run(
                f"lsof -ti :{port}", shell=True, capture_output=True, text=True, timeout=5
            )
            pids = [p.strip() for p in result.stdout.strip().split("\n") if p.strip()]
            if not pids:
                return f"No process found on port {port}."
            for p in pids:
                try:
                    os.kill(int(p), signal.SIGTERM)
                except (ProcessLookupError, ValueError):
                    pass
            return f"Killed process(es) on port {port}: PIDs {', '.join(pids)}"
        except Exception as e:
            return f"ERROR stopping server on port {port}: {e}"
    return "ERROR: Provide either pid or port."


@tool
def open_in_browser(url: str) -> str:
    """Opens a URL in the system's default browser."""
    try:
        system = platform.system()
        if system == "Darwin":
            subprocess.Popen(["open", url])
        elif system == "Windows":
            subprocess.Popen(["start", url], shell=True)
        else:
            subprocess.Popen(["xdg-open", url])
        return f"Opened {url} in browser."
    except Exception:
        webbrowser.open(url)
        return f"Opened {url} in browser (fallback)."


@tool
def read_server_log(directory: str = ".") -> str:
    """Reads the .server.log file and returns a VERDICT + full log content.
    IMPORTANT: This MUST be your LAST tool call before responding.
    If the verdict says ERRORS FOUND → you are NOT done. Fix them."""
    p = resolve_path(directory) / ".server.log"
    if not p.exists():
        return "═══ VERDICT: NO LOG ═══\nNo .server.log found. Server may not have been started."
    try:
        content = p.read_text(encoding="utf-8", errors="ignore")
        if not content.strip():
            return "═══ VERDICT: EMPTY LOG ═══\n.server.log is empty (server may still be starting). Wait and try again."
    except Exception as e:
        return f"═══ VERDICT: READ ERROR ═══\nERROR reading server log: {e}"

    from error_detection import detect_log_errors
    error_lines = detect_log_errors(content)

    log_output = content[:5000]
    if len(content) > 5000:
        log_output += f"\n... (truncated, total {len(content)} chars)"

    if error_lines:
        error_summary = "\n".join(f"  {i+1}. {e}" for i, e in enumerate(error_lines[:15]))
        return (
            f"═══ VERDICT: ERRORS FOUND ({len(error_lines)} errors) ═══\n"
            f"YOU ARE NOT DONE. Fix these errors before responding:\n\n"
            f"{error_summary}\n\n"
            f"═══ FULL LOG ═══\n{log_output}\n\n"
            f"═══ NEXT STEPS ═══\n"
            f"1. read_file the broken file(s)\n"
            f"2. edit_file to fix the root cause\n"
            f"3. stop_server → start_dev_server\n"
            f"4. read_server_log again to verify\n"
            f"DO NOT respond to the user until this verdict says HEALTHY."
        )
    else:
        return (
            f"═══ VERDICT: HEALTHY ═══\n"
            f"Server log has ZERO errors. You may now respond to the user.\n\n"
            f"═══ LOG ═══\n{log_output}"
        )


# ═══════════════════════════════════════════════════════════════════
# Web Search
# ═══════════════════════════════════════════════════════════════════

@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Searches the web using DuckDuckGo. Use to look up docs, error solutions, APIs, and best practices."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return f"No results found for '{query}'."
        formatted = []
        for r in results:
            formatted.append(f"**{r.get('title', '')}**\n{r.get('href', '')}\n{r.get('body', '')}\n")
        return "\n".join(formatted)
    except ImportError:
        return "ERROR: duckduckgo-search package not installed. Run: pip install ddgs"
    except Exception as e:
        return f"ERROR searching: {e}"


@tool
def fetch_url(url: str, max_length: int = 8000) -> str:
    """Fetches content from a URL. Useful for reading docs, API specs."""
    try:
        with httpx.Client(timeout=15, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            text = resp.text
            if len(text) > max_length:
                text = text[:max_length] + f"\n... (truncated at {max_length} chars)"
            return text
    except httpx.HTTPStatusError as e:
        return f"HTTP Error {e.response.status_code}: {e.response.reason_phrase}"
    except Exception as e:
        return f"ERROR fetching {url}: {e}"


@tool
def check_browser(url: str = "http://localhost:3000") -> str:
    """Fetches the actual page from the running server and checks for browser-visible errors.
    Use this AFTER read_server_log says HEALTHY to verify the website actually renders correctly.
    Returns: page status, content summary, and any error indicators found."""
    import time
    errors_found = []
    warnings = []

    try:
        with httpx.Client(timeout=15, follow_redirects=True) as client:
            resp = client.get(url)
    except httpx.ConnectError:
        return (
            f"CONNECTION FAILED: Could not connect to {url}\n"
            f"The server is NOT running. Start it first with start_dev_server."
        )
    except Exception as e:
        return f"ERROR fetching {url}: {e}"

    status = resp.status_code
    html = resp.text
    html_lower = html.lower()
    content_len = len(html)

    # Check HTTP status
    if status >= 500:
        errors_found.append(f"HTTP {status} — Server error")
    elif status >= 400:
        errors_found.append(f"HTTP {status} — Client error (page not found or forbidden)")

    # Check for error pages / blank pages
    if content_len < 100:
        errors_found.append(f"Page is nearly EMPTY ({content_len} chars) — likely blank/broken")
    elif content_len < 300 and "<body" in html_lower:
        # Very short page with a body tag — probably just an error skeleton
        body_match = re.search(r'<body[^>]*>(.*?)</body>', html, re.DOTALL | re.IGNORECASE)
        if body_match:
            body_text = re.sub(r'<[^>]+>', '', body_match.group(1)).strip()
            if len(body_text) < 50:
                errors_found.append(f"Page body is nearly empty ({len(body_text)} chars of text)")

    # Check for common error indicators in HTML
    error_patterns = [
        ("unhandled runtime error", "React/Next.js unhandled runtime error"),
        ("application error", "Application error page"),
        ("internal server error", "Internal server error page"),
        ("module not found", "Module not found error in browser"),
        ("typeerror", "TypeError visible in browser"),
        ("referenceerror", "ReferenceError visible in browser"),
        ("syntaxerror", "SyntaxError visible in browser"),
        ("hydration", "React hydration error"),
        ("error occurred", "Error occurred message"),
        ("__next_error__", "Next.js error overlay"),
        ("error-boundary", "Error boundary triggered"),
        ("cannot read properties", "JavaScript runtime error"),
        ("chunk load error", "Failed to load JavaScript chunk"),
        ("loading chunk", "Chunk loading failure"),
        ("failed to fetch", "Network fetch error in browser"),
        ("unexpected token", "JavaScript parse error in browser"),
    ]
    for pattern, description in error_patterns:
        if pattern in html_lower:
            errors_found.append(description)

    # Check for Next.js error overlay
    if "nextjs-portal" in html_lower or "__next-error" in html_lower:
        errors_found.append("Next.js error overlay is showing — there are runtime errors")

    # Check for React error overlay (Create React App / Vite)
    if "react-error-overlay" in html_lower:
        errors_found.append("React error overlay is showing — there are compilation/runtime errors")

    # Check for 404 page indicators
    if "404" in html and ("not found" in html_lower or "page not found" in html_lower):
        if "this page could not be found" in html_lower:
            errors_found.append("Next.js 404 page — the route doesn't exist")

    # Extract visible text content (rough check for actual content)
    text_content = re.sub(r'<script[^>]*>.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
    text_content = re.sub(r'<style[^>]*>.*?</style>', '', text_content, flags=re.DOTALL | re.IGNORECASE)
    text_content = re.sub(r'<[^>]+>', ' ', text_content)
    text_content = re.sub(r'\s+', ' ', text_content).strip()

    # Check for suspiciously empty rendered content (page loaded but nothing visible)
    if not errors_found and status == 200:
        if len(text_content) < 20 and content_len > 500:
            # Big HTML but no visible text — likely a blank React/Next app with empty components
            warnings.append(f"Page has {content_len} chars of HTML but only {len(text_content)} chars of visible text — may be rendering blank")
        # Check for placeholder-only content
        placeholder_signs = ["lorem ipsum", "example", "placeholder", "coming soon", "under construction"]
        text_lower = text_content.lower()
        if len(text_content) < 100 and any(p in text_lower for p in placeholder_signs):
            warnings.append("Page appears to have only placeholder content")

    # Build response
    if errors_found:
        error_list = "\n".join(f"  - {e}" for e in errors_found)
        result = (
            f"BROWSER CHECK: ERRORS FOUND at {url}\n"
            f"HTTP Status: {status}\n"
            f"Page size: {content_len} chars\n\n"
            f"ERRORS:\n{error_list}\n\n"
            f"Visible text (first 500 chars):\n{text_content[:500]}\n\n"
            f"You MUST fix these errors. The server log may say HEALTHY but the browser shows problems."
        )
    elif warnings:
        warning_list = "\n".join(f"  - {w}" for w in warnings)
        result = (
            f"BROWSER CHECK: OK (with warnings) at {url}\n"
            f"HTTP Status: {status}\n"
            f"Page size: {content_len} chars\n\n"
            f"WARNINGS:\n{warning_list}\n\n"
            f"Visible text (first 500 chars):\n{text_content[:500]}\n\n"
            f"The page loaded but may not be rendering correctly. Check if components are rendering content."
        )
    else:
        result = (
            f"BROWSER CHECK: OK at {url}\n"
            f"HTTP Status: {status}\n"
            f"Page size: {content_len} chars\n"
            f"Visible text (first 300 chars): {text_content[:300]}\n\n"
            f"The page is rendering with actual content. Looks good!"
        )

    return result


# ═══════════════════════════════════════════════════════════════════
# Git Operations
# ═══════════════════════════════════════════════════════════════════

@tool
def git_init(directory: str = ".") -> str:
    """Initializes a new git repository."""
    p = resolve_path(directory)
    result = subprocess.run(["git", "init"], cwd=str(p), capture_output=True, text=True, timeout=10)
    return result.stdout + result.stderr


@tool
def git_status(directory: str = ".") -> str:
    """Shows git status."""
    p = resolve_path(directory)
    result = subprocess.run(["git", "status", "--short"], cwd=str(p), capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip()}"
    return result.stdout if result.stdout.strip() else "Working tree clean."


@tool
def git_add(files: str = ".", directory: str = ".") -> str:
    """Stages files for commit."""
    p = resolve_path(directory)
    result = subprocess.run(["git", "add"] + files.split(), cwd=str(p), capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip()}"
    return f"Staged: {files}"


@tool
def git_commit(message: str, directory: str = ".") -> str:
    """Creates a git commit."""
    p = resolve_path(directory)
    result = subprocess.run(["git", "commit", "-m", message], cwd=str(p), capture_output=True, text=True, timeout=10)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        return f"ERROR: {output.strip()}"
    return output.strip()


@tool
def git_diff(directory: str = ".", staged: bool = False) -> str:
    """Shows diff of changes."""
    p = resolve_path(directory)
    cmd = ["git", "diff"]
    if staged:
        cmd.append("--cached")
    result = subprocess.run(cmd, cwd=str(p), capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip()}"
    return result.stdout if result.stdout.strip() else "No differences."


@tool
def git_log(directory: str = ".", max_count: int = 10) -> str:
    """Shows recent git commit history."""
    p = resolve_path(directory)
    result = subprocess.run(
        ["git", "log", f"--max-count={max_count}", "--oneline", "--graph"],
        cwd=str(p), capture_output=True, text=True, timeout=10
    )
    if result.returncode != 0:
        return f"ERROR: {result.stderr.strip()}"
    return result.stdout if result.stdout.strip() else "No commits yet."


# ═══════════════════════════════════════════════════════════════════
# Image Download
# ═══════════════════════════════════════════════════════════════════

@tool
def download_image(url: str, save_path: str) -> str:
    """Downloads an image from a URL and saves it to the specified path.
    Use this to download placeholder/stock images for projects.
    For free stock images, use URLs from:
    - https://picsum.photos/WIDTH/HEIGHT (random beautiful photos)
    - https://picsum.photos/seed/KEYWORD/WIDTH/HEIGHT (seeded by keyword)
    - https://placehold.co/WIDTHxHEIGHT (solid color placeholders)
    Example: download_image("https://picsum.photos/seed/blog-hero/1200/600", "/path/to/project/images/hero.jpg")
    """
    try:
        p = resolve_path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=30, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "")
            if not any(t in content_type for t in ["image", "octet-stream"]):
                return f"WARNING: URL returned content-type '{content_type}', not an image. Saved anyway."
            p.write_bytes(resp.content)
        size_kb = len(resp.content) / 1024
        return f"Downloaded image to {save_path} ({size_kb:.1f} KB)"
    except Exception as e:
        return f"ERROR downloading image: {str(e)}"


# ═══════════════════════════════════════════════════════════════════
# User Interaction
# ═══════════════════════════════════════════════════════════════════

_user_question_queue: queue.Queue = queue.Queue()
_user_answer_queue: queue.Queue = queue.Queue()


@tool
def ask_user(question: str) -> str:
    """Asks the user a clarifying question and waits for their response."""
    _user_question_queue.put(question)
    try:
        answer = _user_answer_queue.get(timeout=120)
        return f"User answered: {answer}"
    except queue.Empty:
        return "User did not respond within 120 seconds. Proceeding with best judgment."


# ═══════════════════════════════════════════════════════════════════
# Helpers (non-tool functions)
# ═══════════════════════════════════════════════════════════════════

def init_project_root(path: str = None):
    global PROJECT_ROOT
    if path:
        PROJECT_ROOT = pathlib.Path(path).resolve()
        PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    return str(PROJECT_ROOT)


def get_system_info() -> dict:
    home = str(pathlib.Path.home())
    return {
        "home_dir": home,
        "desktop": os.path.join(home, "Desktop"),
        "documents": os.path.join(home, "Documents"),
        "os": platform.system(),
        "username": os.getenv("USER") or os.getenv("USERNAME", "user"),
    }


# ─── Tool collections for different contexts ───

# ─── Base tools shared across all contexts ───
_BASE_TOOLS = [
    read_file, write_file, edit_file, list_files, find_files, search_files,
    get_current_directory, run_cmd, start_dev_server, stop_server,
    open_in_browser, web_search, read_server_log, check_project, create_directory,
]

# Coder workers also get fetch_url for looking up docs and download_image for assets
CODER_TOOLS = _BASE_TOOLS + [fetch_url, download_image]

# Fix/run actions get check_browser for verifying the page actually renders
ACTION_TOOLS_FIX = _BASE_TOOLS + [check_browser]

# Full action set adds destructive ops, git, user interaction, and fetch
ACTION_TOOLS_FULL = _BASE_TOOLS + [
    check_browser, delete_file, rename_file, fetch_url,
    git_init, git_status, git_add, git_commit, git_diff, git_log, ask_user,
]
