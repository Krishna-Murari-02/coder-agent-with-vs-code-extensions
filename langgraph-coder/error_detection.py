"""
Shared error detection logic — single source of truth.
Used by both tools.py (read_server_log) and nodes.py (safety net checks).
"""

# Keywords that indicate real errors in server/build logs
ERROR_KEYWORDS = [
    "error", "typeerror", "referenceerror", "syntaxerror", "rangeerror",
    "failed", "cannot find", "module not found", "is not a function",
    "is not defined", "unexpected token", "unhandled", "uncaught",
    "fatal", "panic", "traceback", "importerror", "modulenotfounderror",
    "nameerror", "attributeerror", "keyerror", "valueerror", "runtimeerror",
    "enoent", "eacces", "eaddrinuse", "segmentation fault",
    "missing script", "exited with code", "server crashed",
    "build failed", "compilation failed", "compile error",
    "hydration", "invalid hook call", "objects are not valid as a react child",
    "cannot read properties of", "undefined is not", "null is not",
    "not a module", "does not exist", "no such file",
    "unable to acquire lock", "is another instance",
    "unknown or unexpected option",
]

# Patterns that look like errors but aren't
IGNORE_PATTERNS = [
    "0 error", "no error", "errors: 0", "error boundary",
    "error handling", "error page", "error.tsx", "error.jsx", "error.js",
    "errorboundary", "errorhandler", "errorprovider", "errorcontext",
    "linting and checking", "compiled successfully", "ready in",
    "listening on", "started server", "watching for",
    "fast refresh", "hmr", "compiled client",
    "compiled in", "compiling", "building",
    "warn", "warning", "deprecat",
    "next.js", "turbopack",  # Next.js startup info lines
    "local:", "network:",  # Server URL output lines
    "environments:", "ready",
    "generating static pages", "collecting page data",
    "creating an optimized production",
    "route (app)", "route (pages)",  # Next.js route listing
    "○", "●", "ƒ", "λ",  # Next.js route symbols
    "info  -", "event -", "wait  -",  # Next.js info messages
    "using ", "with ",  # "using webpack", "with turbopack" etc.
    "experimental", "feature",
    "node_modules",  # File paths in node_modules
    "at object.", "at module.", "at async",  # Stack trace noise without actual error
    ".server.log",  # References to the log file itself
]


def detect_log_errors(log_content: str) -> list[str]:
    """Detect real errors in log content. Returns list of error lines."""
    if not log_content:
        return []

    # Quick check: if log contains clear healthy indicators, return no errors
    lower_content = log_content.lower()
    healthy_indicators = ["compiled successfully", "ready in", "started server on"]
    has_healthy = any(h in lower_content for h in healthy_indicators)

    errors = []
    for line in log_content.splitlines():
        ll = line.lower().strip()
        if not ll or len(ll) < 5:
            continue
        if any(ip in ll for ip in IGNORE_PATTERNS):
            continue
        # Skip lines that are just file paths or stack traces without error context
        if ll.startswith("at ") or ll.startswith("(/") or ll.startswith("(node:"):
            continue
        if any(kw in ll for kw in ERROR_KEYWORDS):
            errors.append(line.strip())

    # If we found "errors" but the server also shows healthy indicators,
    # filter more aggressively — these are likely false positives
    if has_healthy and errors:
        real_errors = []
        for err in errors:
            el = err.lower()
            # Only keep errors that have strong error indicators
            is_strong = any(kw in el for kw in [
                "typeerror", "referenceerror", "syntaxerror", "rangeerror",
                "module not found", "cannot find module", "importerror",
                "server crashed", "build failed", "compilation failed",
                "unhandled", "uncaught", "fatal", "panic", "segmentation",
                "eaddrinuse", "unable to acquire lock", "unknown or unexpected option",
                "exited with code",
            ])
            if is_strong:
                real_errors.append(err)
        return real_errors

    return errors
