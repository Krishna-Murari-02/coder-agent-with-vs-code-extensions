"""
All LangGraph node functions for the Coder Agent.
Each node is a pure function: takes state → returns partial state update.
Follows the same clean pattern as the blog-writer agent.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import shutil
import subprocess
import pathlib
import time
from typing import List

# from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.prebuilt import create_react_agent
from langgraph.types import Send
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from error_detection import detect_log_errors
from schemas import (
    ProjectState, RouterDecision, Plan, TaskPlan, ImplementationTask,
    ErrorAnalysis, ActionAnalysis, CoderWorkerPayload,
)
from prompts import (
    router_prompt, planner_system, ARCHITECT_SYSTEM, CODER_SYSTEM,
    action_system, ERROR_ANALYZER_SYSTEM, FIX_PROTOCOL, RUN_PROTOCOL,
)
from dotenv import load_dotenv
load_dotenv()

from tools import (
    init_project_root, get_system_info,
    read_file, write_file, edit_file, list_files, find_files, search_files,
    get_current_directory, run_cmd, start_dev_server, stop_server,
    open_in_browser, delete_file, rename_file, fetch_url, web_search,
    git_init, git_status, git_add, git_commit, git_diff, git_log, ask_user,
    read_server_log, check_project, create_directory, check_browser,
    CODER_TOOLS, ACTION_TOOLS_FIX, ACTION_TOOLS_FULL,
)

# ─── Logging ───
logger = logging.getLogger("langgraph_coder")

# ─── Configurable LLMs (multi-model strategy) ───
# --- OpenAI (commented out) ---
# # Thinker: deep reasoning for planning & architecture (o4-mini is best for reasoning)
# # Coder: fast, precise code generation (gpt-4.1 is best for coding)
# # Quick: fast classification & simple analysis (gpt-4.1-mini is cheapest)
# LLM_THINKER_MODEL = os.getenv("LLM_THINKER_MODEL", "o4-mini")
# LLM_CODER_MODEL = os.getenv("LLM_CODER_MODEL", "gpt-4.1")
# LLM_QUICK_MODEL = os.getenv("LLM_QUICK_MODEL", "gpt-4.1-mini")
#
# llm_thinker = ChatOpenAI(model=LLM_THINKER_MODEL)
# llm_coder = ChatOpenAI(model=LLM_CODER_MODEL)
# llm_quick = ChatOpenAI(model=LLM_QUICK_MODEL)

# --- Anthropic (active) ---
# Thinker: deep reasoning for planning & architecture
# Coder: fast, precise code generation
# Quick: fast classification & simple analysis
LLM_THINKER_MODEL = os.getenv("LLM_THINKER_MODEL", "claude-sonnet-4-5-20250514")
LLM_CODER_MODEL = os.getenv("LLM_CODER_MODEL", "claude-sonnet-4-5-20250514")
LLM_QUICK_MODEL = os.getenv("LLM_QUICK_MODEL", "claude-haiku-4-5-20251001")

llm_thinker = ChatAnthropic(model=LLM_THINKER_MODEL)
llm_coder = ChatAnthropic(model=LLM_CODER_MODEL)
llm_quick = ChatAnthropic(model=LLM_QUICK_MODEL)

# Backward compat: default llm for anything not yet specialized
llm = llm_coder
SYSTEM_INFO = get_system_info()


# ─── LLM call helper with retry ───
def _invoke_structured(schema, messages, model=None):
    """Invoke LLM with structured output and automatic retry on transient failures."""
    target_llm = model or llm
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((TimeoutError, ConnectionError, OSError)),
        reraise=True,
    )
    def _call():
        return target_llm.with_structured_output(schema).invoke(messages)
    return _call()


def _get_last_project(state: ProjectState) -> dict:
    """Get last generated project info from state (replaces global mutable)."""
    return state.get("last_generated_project") or {"dir": None, "name": None, "techstack": None}


# ═══════════════════════════════════════════════════════════════════
# 1) Router Node — Classify intent with structured output
# ═══════════════════════════════════════════════════════════════════

def router_node(state: ProjectState) -> dict:
    """Classifies user intent: generate a new project or act on existing one.
    Uses llm.with_structured_output(RouterDecision) for clean routing."""

    user_prompt = state["user_prompt"]
    project_dir = state.get("project_dir")
    conversation_history = state.get("conversation_history", [])
    last_project = _get_last_project(state)

    # Use last generated project dir for follow-up actions
    effective_dir = last_project.get("dir") or project_dir

    if effective_dir:
        init_project_root(effective_dir)
        existing_files = list_files.invoke({"directory": effective_dir})
    else:
        existing_files = "No project directory set."

    # Add conversation context for follow-up requests
    context_prompt = user_prompt
    if conversation_history:
        recent = conversation_history[-4:]
        summary = " | ".join(f"{m['role']}: {m['content'][:100]}" for m in recent if m.get('content'))
        context_prompt = f"{user_prompt}\n\nRecent conversation: {summary}"

    # ─── Structured output routing ───
    decision = _invoke_structured(RouterDecision, router_prompt(context_prompt, existing_files), model=llm_quick)
    if decision is None:
        raise ValueError("Router did not return a valid response.")

    return {
        "intent": decision.intent,
        "existing_files": existing_files,
        "current_stage": "routing",
        "project_dir": effective_dir,
    }


def route_by_intent(state: ProjectState) -> str:
    """Conditional edge: route to 'planner' or 'action_agent'."""
    return "planner" if state.get("intent") == "generate" else "action_agent"


# ═══════════════════════════════════════════════════════════════════
# 2) Planner Node — Deep-thinking project plan (structured output)
# ═══════════════════════════════════════════════════════════════════

def planner_node(state: ProjectState) -> dict:
    """Converts user prompt into a structured Plan using deep product thinking.
    Uses llm.with_structured_output(Plan)."""

    user_prompt = state["user_prompt"]
    project_dir = state.get("project_dir")

    plan = _invoke_structured(Plan, [
        SystemMessage(content=planner_system(SYSTEM_INFO, project_dir)),
        HumanMessage(content=f"User request: {user_prompt}"),
    ], model=llm_thinker)
    if plan is None:
        raise ValueError("Planner did not return a valid response.")

    # Use the LLM-provided project_root directly
    project_root = plan.project_root

    # Safety check: prevent scaffolding into top-level dirs like Desktop, Downloads, Home
    dangerous_dirs = {
        SYSTEM_INFO.get('desktop', ''), SYSTEM_INFO.get('documents', ''),
        SYSTEM_INFO.get('home_dir', ''), os.path.expanduser('~/Downloads'),
        os.path.expanduser('~/Desktop'), os.path.expanduser('~/Documents'),
        os.path.expanduser('~'),
    }
    if project_root.rstrip('/') in {d.rstrip('/') for d in dangerous_dirs if d}:
        # LLM returned a top-level dir — append the project name
        project_root = os.path.join(project_root, plan.name)
        plan.project_root = project_root
        logger.warning("Project root was a top-level dir, fixed to: %s", project_root)

    # Only create the PARENT directory, not the project root itself.
    # Scaffold commands (npx create-next-app, etc.) will create the project dir
    # and fail with ENOTEMPTY if it already exists.
    parent_dir = os.path.dirname(project_root)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    init_project_root(parent_dir or project_root)

    last_project = {
        "dir": project_root,
        "name": plan.name,
        "techstack": plan.techstack,
    }

    return {
        "plan": plan,
        "current_stage": "planning",
        "project_dir": project_root,
        "last_generated_project": last_project,
    }


# ═══════════════════════════════════════════════════════════════════
# 3) Architect Node — Break plan into ordered tasks (structured output)
# ═══════════════════════════════════════════════════════════════════

def architect_node(state: ProjectState) -> dict:
    """Creates TaskPlan from Plan. Guarantees scaffolding as step 1."""

    plan: Plan = state["plan"]
    project_dir = state.get("project_dir", "")

    task_plan = _invoke_structured(TaskPlan, [
        SystemMessage(content=ARCHITECT_SYSTEM),
        HumanMessage(content=f"Plan:\n{plan.model_dump_json()}"),
    ], model=llm_thinker)
    if task_plan is None:
        raise ValueError("Architect did not return a valid response.")

    # ─── Guarantee scaffolding as task 1 ───
    tasks = task_plan.tasks
    tech = plan.techstack.lower()
    project_name = plan.name.replace(" ", "-").lower()
    parent_dir = os.path.dirname(plan.project_root)

    scaffold_keywords = [
        'scaffold', 'create', 'init', 'setup', 'bootstrap', 'new project',
        'npm create', 'npx create', 'django-admin', 'go mod init', 'cargo new',
    ]
    has_scaffold = any(
        any(kw in t.description.lower() for kw in scaffold_keywords)
        for t in tasks[:2]
    )
    is_static = all(kw not in tech for kw in [
        'react', 'next', 'vue', 'angular', 'svelte', 'express', 'node',
        'fastapi', 'flask', 'django', 'go', 'rust', 'rails', 'sinatra',
    ])

    if not has_scaffold and not is_static:
        scaffold_task = ImplementationTask(
            id=0,
            filepath=parent_dir,
            description=(
                f"Scaffold a {plan.techstack} project named '{project_name}' in '{parent_dir}'. "
                f"IMPORTANT: If the directory '{plan.project_root}' already exists, "
                f"remove it first with run_cmd('rm -rf {plan.project_root}'). "
                f"FIRST web_search for the latest {plan.techstack} setup guide, "
                f"THEN run the scaffold commands. Install all required dependencies."
            ),
            is_command=True,
            depends_on=[],
        )
        # Re-number existing tasks
        for t in tasks:
            t.id += 1
            t.depends_on = [d + 1 for d in t.depends_on]
        task_plan.tasks = [scaffold_task] + tasks

    return {
        "task_plan": task_plan,
        "current_task_idx": 0,
        "current_stage": "architecture",
    }


# ═══════════════════════════════════════════════════════════════════
# 4) Coder Fan-out — Wave-based execution respecting dependencies
# ═══════════════════════════════════════════════════════════════════

def coder_fanout(state: ProjectState):
    """Fan-out: Send tasks to coder_worker nodes in dependency order.
    Tasks with no unmet dependencies run in the same wave (parallel).
    Tasks are ordered so prerequisites complete before dependents."""

    task_plan: TaskPlan = state["task_plan"]
    plan: Plan = state["plan"]
    project_dir = state.get("project_dir", "")

    # Build dependency-ordered list using topological sort
    tasks_by_id = {t.id: t for t in task_plan.tasks}
    ordered = _topological_sort(task_plan.tasks)

    return [
        Send(
            "coder_worker",
            {
                "task": tasks_by_id[task_id].model_dump(),
                "plan": plan.model_dump(),
                "project_dir": project_dir,
                "system_info": SYSTEM_INFO,
            },
        )
        for task_id in ordered
    ]


def _topological_sort(tasks: list[ImplementationTask]) -> list[int]:
    """Topological sort of tasks by depends_on. Tasks with no deps come first."""
    task_ids = {t.id for t in tasks}
    in_degree = {t.id: 0 for t in tasks}
    dependents = {t.id: [] for t in tasks}

    for t in tasks:
        for dep in t.depends_on:
            if dep in task_ids:
                in_degree[t.id] += 1
                dependents[dep].append(t.id)

    # Start with tasks that have no dependencies
    queue = sorted([tid for tid, deg in in_degree.items() if deg == 0])
    result = []

    while queue:
        current = queue.pop(0)
        result.append(current)
        for dep_id in sorted(dependents[current]):
            in_degree[dep_id] -= 1
            if in_degree[dep_id] == 0:
                queue.append(dep_id)

    # Add any remaining tasks (in case of circular deps)
    remaining = sorted(set(task_ids) - set(result))
    result.extend(remaining)

    return result


# ═══════════════════════════════════════════════════════════════════
# 5) Coder Worker — Execute one task
# ═══════════════════════════════════════════════════════════════════

async def coder_worker(payload: dict) -> dict:
    """Executes a single coding task using a react agent with tools.
    Receives payload via Send(), returns results."""

    task = ImplementationTask(**payload["task"])
    plan = Plan(**payload["plan"])
    project_dir = payload.get("project_dir", "")

    # Build context about the project — include ALL planned files so worker
    # knows what other files exist and can match imports/exports correctly
    other_files = "\n".join(
        f"  - {f['path']} — {f['purpose']}"
        for f in plan.model_dump().get("files", [])
        if f['path'] != task.filepath
    )
    # Detect file type for cross-reference instructions
    filepath_lower = task.filepath.lower()
    is_html = filepath_lower.endswith(('.html', '.htm'))
    is_component = filepath_lower.endswith(('.tsx', '.jsx', '.vue', '.svelte'))

    cross_ref_instruction = ""
    if is_html:
        # Find CSS and JS files in the plan
        css_files = [f['path'] for f in plan.model_dump().get("files", [])
                     if f['path'].endswith(('.css', '.scss', '.less'))]
        js_files = [f['path'] for f in plan.model_dump().get("files", [])
                    if f['path'].endswith(('.js', '.ts')) and not f['path'].endswith(('.test.js', '.spec.js'))]
        html_files = [f['path'] for f in plan.model_dump().get("files", [])
                      if f['path'].endswith(('.html', '.htm')) and f['path'] != task.filepath]

        cross_ref_instruction = (
            f"\n\nCRITICAL — CROSS-FILE LINKING (you MUST do this):\n"
            f"This is an HTML file. You MUST include these tags in the <head> and before </body>:\n"
        )
        if css_files:
            for css in css_files:
                rel_path = os.path.relpath(css, os.path.dirname(task.filepath)) if os.path.dirname(task.filepath) else css
                cross_ref_instruction += f"  - <link rel=\"stylesheet\" href=\"{rel_path}\">\n"
        if js_files:
            for js in js_files:
                rel_path = os.path.relpath(js, os.path.dirname(task.filepath)) if os.path.dirname(task.filepath) else js
                cross_ref_instruction += f"  - <script src=\"{rel_path}\"></script> (before </body>)\n"
        if html_files:
            cross_ref_instruction += f"  - Navigation links to other pages:\n"
            for html in html_files:
                page_name = os.path.basename(html).replace('.html', '').replace('-', ' ').title()
                rel_path = os.path.relpath(html, os.path.dirname(task.filepath)) if os.path.dirname(task.filepath) else html
                cross_ref_instruction += f"    <a href=\"{rel_path}\">{page_name}</a>\n"
        cross_ref_instruction += "  DO NOT skip these links. The page will look broken without CSS and have no interactivity without JS.\n"

    elif is_component:
        cross_ref_instruction = (
            f"\n\nCRITICAL — IMPORTS:\n"
            f"Check the OTHER FILES list above. If your component uses another component from this project,\n"
            f"you MUST import it with the correct relative path. read_file the other file first if unsure.\n"
        )

    plan_context = (
        f"\n\nPROJECT CONTEXT: Building '{plan.name}' with {plan.techstack}.\n"
        f"Description: {plan.description}\n"
        f"Task {task.id + 1}: {task.filepath}\n"
        f"\nOTHER FILES IN THIS PROJECT (match your imports/exports to these):\n{other_files}\n"
        f"\nIMPORTANT: When you import from another file in this project, make sure:\n"
        f"  - The import path matches the actual file path above\n"
        f"  - The exported names match what that file actually exports\n"
        f"  - If unsure, read_file the other file first to check its exports\n"
        f"{cross_ref_instruction}"
    )

    if task.is_command:
        instruction = (
            "Run the commands described in the task using run_cmd. "
            "Use web_search if unsure about the exact commands. "
            "After running, VERIFY the command succeeded. "
            "If it failed, read the error, web_search for the fix, and retry."
        )
        existing_content = ""
    else:
        existing_content = read_file.invoke({"path": task.filepath})
        instruction = (
            "Write the COMPLETE, FULL file content using write_file.\n"
            "CRITICAL: Every line of code must be REAL, FUNCTIONAL code. NEVER write:\n"
            "  - HTML comments as placeholders like '<!-- Content here -->' or '<!-- Add content -->'\n"
            "  - JS/TS comments like '// TODO', '// implement later', '// add more here'\n"
            "  - Python stubs like 'pass' or '...'\n"
            "  - Empty HTML body tags with just a comment inside\n"
            "  - Abbreviated content like '/* rest of styles */' or '// similar to above'\n"
            "Instead, write EVERY element, EVERY component, EVERY style rule, EVERY function body.\n"
            "If the task says 'blog post page' — write the FULL HTML/JSX with headings, paragraphs,\n"
            "images, sidebar, author section, ALL of it. Not a skeleton with comments.\n"
            "After writing, VERIFY the file compiles/is valid. "
            "If errors → read error → edit_file to fix → verify again. Repeat until ZERO errors."
        )

    user_prompt = (
        f"Task: {task.description}\n"
        f"File: {task.filepath}\n"
        f"Existing content:\n{existing_content}\n\n"
        f"{instruction}"
        f"{plan_context}"
    )

    # ─── Run the react agent for this task (uses coder model) ───
    try:
        react_agent = create_react_agent(llm_coder, CODER_TOOLS)
        result = await react_agent.ainvoke(
            {"messages": [
                {"role": "system", "content": CODER_SYSTEM},
                {"role": "user", "content": user_prompt},
            ]},
            {"recursion_limit": 40},
        )
    except Exception as e:
        logger.error("Coder worker failed on %s: %s", task.filepath, e, exc_info=True)
        return {"completed_files": [f"ERROR on {task.filepath}: {str(e)[:200]}"]}

    # Post-scaffold: clean stale cache
    if task.is_command and any(kw in task.description.lower() for kw in ['scaffold', 'create', 'init', 'setup', 'npx']):
        _clean_stale_cache(project_dir or task.filepath)

    return {"completed_files": [task.filepath]}


# ═══════════════════════════════════════════════════════════════════
# 6) Merger Node — Collect results + write PROJECT_INFO.md
# ═══════════════════════════════════════════════════════════════════

def merger_node(state: ProjectState) -> dict:
    """Merges all coder worker results. Writes PROJECT_INFO.md summarizing what was built."""

    plan: Plan = state.get("plan")
    task_plan: TaskPlan = state.get("task_plan")
    last_project = _get_last_project(state)
    project_dir = state.get("project_dir") or last_project.get("dir")

    if plan and project_dir:
        _write_project_info(plan, task_plan, project_dir)

    completed = state.get("completed_files", [])
    return {
        "current_stage": "merging",
        "progress": f"{len(completed)}/{len(task_plan.tasks) if task_plan else '?'}",
    }


# ═══════════════════════════════════════════════════════════════════
# 7) Runner Node — Install deps + start server
# ═══════════════════════════════════════════════════════════════════

async def runner_node(state: ProjectState) -> dict:
    """Installs dependencies and starts the dev server.
    Part of the verify-fix subgraph."""

    last_project = _get_last_project(state)
    project_dir = state.get("project_dir") or last_project.get("dir")
    if not project_dir:
        return {"verdict": "NO_PROJECT", "current_stage": "running"}

    project_info = _detect_project_type(project_dir)
    ports = project_info.get("ports", [3000])

    # Kill old servers
    _kill_ports(ports)

    # Clean up stale lock files and cache (e.g. .next/dev/lock)
    _clean_stale_cache(project_dir, project_info)

    # Install deps
    install_cmd = project_info.get("install_cmd")
    if install_cmd:
        run_cmd.invoke({"cmd": install_cmd, "cwd": project_dir})

    # Start server
    dev_cmd = project_info.get("dev_cmd")
    if dev_cmd:
        primary_port = ports[0] if ports else 3000
        start_dev_server.invoke({
            "cmd": dev_cmd, "cwd": project_dir, "port": primary_port
        })

        # Read server log to get verdict
        await asyncio.sleep(3)
        log_result = read_server_log.invoke({"directory": project_dir})

        verdict = "HEALTHY" if "VERDICT: HEALTHY" in log_result else "ERRORS_FOUND"
        return {
            "server_log": log_result,
            "verdict": verdict,
            "current_stage": "running",
            "fix_attempts": 0,
        }

    return {"verdict": "NO_SERVER", "current_stage": "running"}


# ═══════════════════════════════════════════════════════════════════
# 8) Verifier Node — Check server log + structured error analysis
# ═══════════════════════════════════════════════════════════════════

def verifier_node(state: ProjectState) -> dict:
    """Reads server log and analyzes errors with structured output."""

    last_project = _get_last_project(state)
    project_dir = state.get("project_dir") or last_project.get("dir")
    if not project_dir:
        return {"verdict": "NO_PROJECT"}

    log_result = read_server_log.invoke({"directory": project_dir})

    if "VERDICT: HEALTHY" in log_result:
        return {
            "server_log": log_result,
            "verdict": "HEALTHY",
            "error_analysis": None,
        }

    if "VERDICT: ERRORS FOUND" in log_result:
        try:
            analysis = _invoke_structured(ErrorAnalysis, [
                SystemMessage(content=ERROR_ANALYZER_SYSTEM),
                HumanMessage(content=f"Server log:\n{log_result[:4000]}"),
            ], model=llm_quick)
        except Exception:
            logger.warning("Error analysis failed, using fallback", exc_info=True)
            analysis = ErrorAnalysis(
                has_errors=True,
                errors=["Could not parse errors from log"],
                root_cause="Unknown",
                fix_suggestion="Read the server log manually",
            )

        return {
            "server_log": log_result,
            "verdict": "ERRORS_FOUND" if analysis.has_errors else "HEALTHY",
            "error_analysis": analysis,
        }

    return {"server_log": log_result, "verdict": "UNKNOWN"}


def should_fix(state: ProjectState) -> str:
    """Conditional edge: fix errors or finish."""
    verdict = state.get("verdict", "")
    fix_attempts = state.get("fix_attempts", 0)

    if verdict in ("HEALTHY", "NO_SERVER", "NO_PROJECT"):
        return "done"
    if fix_attempts >= 3:
        return "done"  # Give up after 3 attempts
    return "fix"


# ═══════════════════════════════════════════════════════════════════
# 9) Fixer Node — Fix errors using react agent
# ═══════════════════════════════════════════════════════════════════

async def fixer_node(state: ProjectState) -> dict:
    """Fixes errors found by verifier. Uses react agent with tools."""

    last_project = _get_last_project(state)
    project_dir = state.get("project_dir") or last_project.get("dir")
    error_analysis = state.get("error_analysis")
    server_log = state.get("server_log", "")
    fix_attempts = state.get("fix_attempts", 0)

    project_info = _detect_project_type(project_dir) if project_dir else {}
    framework = project_info.get("framework", "unknown")

    # Build fix prompt with error context
    error_ctx = ""
    files_to_check = []
    if error_analysis:
        files_to_check = error_analysis.files_to_check
        error_ctx = (
            f"ROOT CAUSE: {error_analysis.root_cause}\n"
            f"SUGGESTION: {error_analysis.fix_suggestion}\n"
            f"FILES TO CHECK: {', '.join(error_analysis.files_to_check)}\n"
            f"ERRORS:\n" + "\n".join(f"  - {e}" for e in error_analysis.errors[:10])
        )
    else:
        error_ctx = f"Server log shows errors:\n{server_log[:2000]}"

    # Pre-scan import chains for broken files so LLM has this context upfront
    import_chain_ctx = ""
    if project_dir and files_to_check:
        import_chain_ctx = _scan_import_chain(project_dir, files_to_check)
    if not import_chain_ctx and project_dir:
        # Try extracting file paths from server log
        file_matches = re.findall(r'([a-zA-Z_./\\]+\.\w{1,4})', server_log[:2000])
        unique_files = [f for f in set(file_matches)
                       if not any(skip in f for skip in ['node_modules', '.next', '__pycache__'])]
        if unique_files:
            import_chain_ctx = _scan_import_chain(project_dir, unique_files[:5])

    fix_prompt = (
        f"FIX ATTEMPT {fix_attempts + 1}/3\n\n"
        f"{error_ctx}\n\n"
        f"Framework: {framework}\n"
        f"Project dir: {project_dir}\n\n"
        f"FIX THESE ERRORS NOW — DEPENDENCY-AWARE APPROACH:\n"
        f"1. web_search EACH error message + '{framework}' (MANDATORY — do this FIRST)\n"
        f"2. read_file the broken file(s)\n"
        f"3. BEFORE fixing: search_files(pattern='from.*<broken_file>|import.*<broken_file>') "
        f"to find ALL files that import the broken file\n"
        f"4. edit_file to fix the ROOT CAUSE\n"
        f"5. IMMEDIATELY read and update EVERY file that imports the fixed file "
        f"(check if exports/signatures/types changed)\n"
        f"6. Only AFTER fixing root + all dependents: stop_server → start_dev_server\n"
        f"7. read_server_log → check the VERDICT\n"
        f"DO NOT restart the server until you've traced and fixed ALL import chains.\n"
        f"Keep fixing until VERDICT says HEALTHY.\n"
    )
    if import_chain_ctx:
        fix_prompt += f"\n{import_chain_ctx}\n"
    fix_prompt += FIX_PROTOCOL

    existing_files = state.get("existing_files", "")
    system_prompt = action_system(
        existing_files, project_dir, SYSTEM_INFO,
        last_project, project_info
    )

    # Run the fixer react agent (uses coder model for precise fixes)
    react_agent = create_react_agent(llm_coder, ACTION_TOOLS_FIX)
    try:
        await react_agent.ainvoke(
            {"messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": fix_prompt},
            ]},
            {"recursion_limit": 80},
        )
    except Exception as e:
        logger.error("Fixer agent failed (attempt %d): %s", fix_attempts + 1, e, exc_info=True)

    # Re-read server log after fixing
    await asyncio.sleep(3)
    log_result = read_server_log.invoke({"directory": project_dir})
    verdict = "HEALTHY" if "VERDICT: HEALTHY" in log_result else "ERRORS_FOUND"

    return {
        "server_log": log_result,
        "verdict": verdict,
        "fix_attempts": fix_attempts + 1,
        "current_stage": "fixing",
    }


# ═══════════════════════════════════════════════════════════════════
# 10) Finalizer Node — Generate response
# ═══════════════════════════════════════════════════════════════════

def finalizer_node(state: ProjectState) -> dict:
    """Generates the final response after project generation is complete."""
    plan: Plan = state.get("plan")
    verdict = state.get("verdict", "")
    completed = state.get("completed_files", [])
    last_project = _get_last_project(state)
    project_dir = state.get("project_dir") or last_project.get("dir")

    if plan:
        response = (
            f"Built **{plan.name}** ({plan.techstack})\n\n"
            f"{plan.description}\n\n"
            f"**Features:** {', '.join(plan.features[:5])}\n"
            f"**Files created:** {len(completed)}\n"
            f"**Location:** `{project_dir}`\n"
        )
        if verdict == "HEALTHY":
            response += "\nServer is running and healthy!"
        elif verdict == "ERRORS_FOUND":
            response += "\nSome errors remain in the server log — may need manual review."
    else:
        response = "Project generation completed."

    return {
        "response": response,
        "status": "DONE",
        "current_stage": "completed",
    }


# ═══════════════════════════════════════════════════════════════════
# 11) Action Agent Node — Handle run/fix/modify requests
# ═══════════════════════════════════════════════════════════════════

async def action_agent_node(state: ProjectState) -> dict:
    """Action agent: handles run/fix/modify/deploy on existing projects.
    Uses react agent with safety net retries."""

    user_prompt = state["user_prompt"]
    existing_files = state.get("existing_files", "")
    project_dir = state.get("project_dir")
    conversation_history = state.get("conversation_history", [])
    last_project = _get_last_project(state)

    project_info = _detect_project_type(project_dir) if project_dir else {}
    system_prompt = action_system(
        existing_files, project_dir, SYSTEM_INFO,
        last_project, project_info
    )

    # Detect request type
    prompt_lower = user_prompt.lower()
    is_run_request = any(kw in prompt_lower for kw in ["run", "start", "launch", "serve", "dev server"])
    is_fix_request = any(kw in prompt_lower for kw in [
        "error", "fix", "not working", "broken", "crash", "failed",
        "typeerror", "referenceerror", "syntaxerror", "cannot find",
        "module not found", "is not a function", "is not defined",
        "not showing", "not displaying", "blank", "empty page",
        "white page", "not rendering", "doesn't show",
        "problem", "issue", "check", "wrong", "doesn't work", "bug",
    ])

    # Select tools
    if is_run_request or is_fix_request:
        tools = ACTION_TOOLS_FIX
    else:
        tools = ACTION_TOOLS_FULL

    # Pre-run cleanup: kill old servers and clean stale cache before agent starts
    if is_run_request and project_dir:
        _kill_ports(project_info.get("ports"))
        _clean_stale_cache(project_dir, project_info)

    # Pre-research for fix requests
    pre_research = ""
    if is_fix_request and project_dir:
        pre_research = _do_error_research(user_prompt, project_dir, project_info)

    # Build conversation history
    history_msgs = []
    if conversation_history:
        for msg in conversation_history[-20:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant") and content:
                history_msgs.append({"role": role, "content": content})

    # Build prompt
    prompt = user_prompt
    if pre_research:
        prompt += f"\n\nPRE-RESEARCH:\n{pre_research}"
    if is_run_request:
        prompt += RUN_PROTOCOL + FIX_PROTOCOL
    elif is_fix_request:
        prompt += FIX_PROTOCOL

    # ─── Main agent run with safety net retries ───
    MAX_SAFETY_RETRIES = 3
    final_message = ""
    tool_calls_log = []
    pending_browser_errors = ""  # Browser errors to feed into next retry

    for safety_attempt in range(MAX_SAFETY_RETRIES):
        react_agent = create_react_agent(llm_coder, tools)

        if safety_attempt == 0:
            messages = [
                {"role": "system", "content": system_prompt},
                *history_msgs,
                {"role": "user", "content": prompt},
            ]
        else:
            # Check errors BEFORE killing ports — don't kill a healthy server
            log_content = _read_project_log(project_dir) if project_dir else ""
            log_errors = detect_log_errors(log_content)

            already_tried = "\n".join(f"  - {s}" for s in dict.fromkeys(tool_calls_log[-20:]))

            # Case 1: Browser errors but server log is healthy
            if not log_errors and pending_browser_errors:
                retry_prompt = (
                    f"{user_prompt}\n\n"
                    f"=== BROWSER ERROR RETRY {safety_attempt}/{MAX_SAFETY_RETRIES} ===\n"
                    f"Server log says HEALTHY, but the website has browser-visible errors:\n\n"
                    f"{pending_browser_errors}\n\n"
                    f"=== WHAT YOU ALREADY TRIED ===\n{already_tried}\n\n"
                    f"You MUST:\n"
                    f"1. web_search the browser error to find the correct fix\n"
                    f"2. Read the relevant source files causing the browser error\n"
                    f"3. Fix the code — these are typically React rendering errors, missing data, or hydration issues\n"
                    f"4. Restart the server and verify with BOTH read_server_log AND check_browser\n"
                    f"5. Keep going until BOTH are clean\n"
                    + FIX_PROTOCOL
                )
                pending_browser_errors = ""  # Clear after using

            # Case 2: No log errors and no browser errors — we're done
            elif not log_errors:
                break

            # Case 3: Server log has errors
            else:
                _kill_ports(project_info.get("ports"))
                pending_browser_errors = ""  # Clear — log errors take priority

                retry_prompt = (
                    f"{user_prompt}\n\n"
                    f"=== SAFETY RETRY {safety_attempt}/{MAX_SAFETY_RETRIES} ===\n"
                    f"You said done, but server log STILL has {len(log_errors)} error(s):\n\n"
                )
                for i, err in enumerate(log_errors[:15], 1):
                    retry_prompt += f"  {i}. {err}\n"
                # Pre-scan import chains for remaining errors
                retry_import_ctx = ""
                if project_dir:
                    error_files = []
                    for err in log_errors[:10]:
                        file_matches = re.findall(r'([a-zA-Z_./\\]+\.\w{1,4})', err)
                        error_files.extend(f for f in file_matches
                                          if not any(skip in f for skip in ['node_modules', '.next']))
                    if error_files:
                        retry_import_ctx = _scan_import_chain(project_dir, list(set(error_files))[:5])

                retry_prompt += (
                    f"\n=== WHAT YOU ALREADY TRIED (DO NOT REPEAT THESE) ===\n"
                    f"{already_tried}\n\n"
                    f"The above fixes DID NOT WORK. You MUST try a DIFFERENT approach.\n"
                    f"For each error:\n"
                    f"1. web_search the EXACT error message to find the real solution\n"
                    f"2. Read the actual broken file before editing\n"
                    f"3. TRACE IMPORTS: search_files to find ALL files that import the broken file\n"
                    f"4. Fix the ROOT CAUSE + update ALL importing files in ONE pass\n"
                    f"5. If error mentions a module/package → npm install it\n"
                    f"6. If error mentions prisma → run npx prisma generate\n"
                    f"DO NOT restart the server until you've fixed the root + ALL dependent files.\n"
                    f"Keep going until VERDICT says HEALTHY AND check_browser says OK.\n"
                )
                if retry_import_ctx:
                    retry_prompt += f"\n{retry_import_ctx}\n"
                retry_prompt += FIX_PROTOCOL

            messages = [
                {"role": "system", "content": system_prompt},
                *history_msgs,
                {"role": "user", "content": retry_prompt},
            ]

        result = await react_agent.ainvoke(
            {"messages": messages},
            {"recursion_limit": 100},
        )

        # ─── Extract tool calls log for transparency ───
        for msg in result.get("messages", []):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_name = tc.get("name", "unknown")
                    tool_args = tc.get("args", {})
                    if tool_name in ("read_file", "read_server_log"):
                        tool_calls_log.append(f"read `{tool_args.get('path', tool_args.get('directory', ''))}`")
                    elif tool_name == "edit_file":
                        tool_calls_log.append(f"edited `{tool_args.get('path', '')}`")
                    elif tool_name == "write_file":
                        tool_calls_log.append(f"wrote `{tool_args.get('path', '')}`")
                    elif tool_name == "run_cmd":
                        tool_calls_log.append(f"ran `{tool_args.get('cmd', '')[:60]}`")
                    elif tool_name == "start_dev_server":
                        tool_calls_log.append(f"started server: `{tool_args.get('cmd', '')[:40]}`")
                    elif tool_name == "stop_server":
                        tool_calls_log.append(f"stopped server on port {tool_args.get('port', '')}")
                    elif tool_name == "web_search":
                        tool_calls_log.append(f"searched: \"{tool_args.get('query', '')[:50]}\"")
                    elif tool_name == "open_in_browser":
                        tool_calls_log.append(f"opened {tool_args.get('url', '')}")
                    else:
                        tool_calls_log.append(f"called {tool_name}")

        # Extract final message
        final_message = ""
        for msg in reversed(result.get("messages", [])):
            if hasattr(msg, "content") and isinstance(msg.content, str) and msg.content:
                final_message = msg.content
                break

        # Check if agent used tools — if not, it may have hallucinated
        if not _agent_used_tools(result) and safety_attempt < MAX_SAFETY_RETRIES - 1:
            # Only auto-recover if we confirmed there are real errors
            if project_dir:
                log_content = _read_project_log(project_dir)
                log_errors = detect_log_errors(log_content)
                if log_errors:
                    _auto_recover(project_dir)
                else:
                    break  # Server is healthy, agent just didn't use tools — that's ok
            continue

        # For non-fix/run, return immediately
        if not (is_run_request or is_fix_request):
            break

        # ─── Safety net: ALWAYS verify server log after agent finishes ───
        if project_dir:
            await asyncio.sleep(3)
            log_content = _read_project_log(project_dir)
            log_errors = detect_log_errors(log_content)

            if not log_errors:
                # Also verify the page actually renders in the browser
                browser_ok = True
                browser_errors = ""
                if is_run_request:
                    try:
                        ports = project_info.get("ports", [3000])
                        port = ports[0] if ports else 3000
                        browser_result = check_browser.invoke({"url": f"http://localhost:{port}"})
                        if "ERRORS FOUND" in browser_result:
                            browser_ok = False
                            browser_errors = browser_result
                            logger.warning("Server log healthy but browser shows errors")
                    except Exception:
                        pass

                if browser_ok:
                    if "VERDICT" not in final_message.upper() and "HEALTHY" not in final_message.upper():
                        final_message += "\n\n**Server Log Verdict:** HEALTHY (0 errors)"
                    break

                # Browser has errors — store them and retry
                if not browser_ok:
                    if safety_attempt < MAX_SAFETY_RETRIES - 1:
                        tool_calls_log.append(f"SAFETY NET: Server log HEALTHY but browser shows errors, retrying...")
                        pending_browser_errors = browser_errors
                        continue
                    else:
                        # Last attempt — report browser errors
                        final_message = (
                            f"**Server log is HEALTHY** but the browser still shows errors after {MAX_SAFETY_RETRIES} fix cycles:\n\n"
                            f"{browser_errors}\n\n"
                            f"**What I tried:**\n"
                            + "\n".join(f"- {step}" for step in tool_calls_log[-15:])
                            + "\n\nThe server is running but the page has rendering issues that need investigation."
                        )
                        break

            # Errors still exist — prepare for retry
            if log_errors and safety_attempt < MAX_SAFETY_RETRIES - 1:
                # Only do full auto-recover on last retry before giving up
                if safety_attempt >= 1:
                    _kill_ports(project_info.get("ports"))
                    _auto_recover(project_dir)
                tool_calls_log.append(f"SAFETY NET: Found {len(log_errors)} remaining errors, retrying...")
                continue
            elif log_errors:
                error_report = "\n".join(f"  - {e}" for e in log_errors[:8])
                final_message = (
                    f"**Attempted {MAX_SAFETY_RETRIES} fix cycles** but {len(log_errors)} error(s) remain:\n\n"
                    f"{error_report}\n\n"
                    f"**What I tried:**\n"
                    + "\n".join(f"- {step}" for step in tool_calls_log[-15:])
                    + "\n\nThese errors may need manual investigation."
                )
                break
        else:
            break

    # ─── Build transparent response with tool call summary ───
    if tool_calls_log and "what I did" not in final_message.lower() and "here's what" not in final_message.lower():
        summary_lines = []
        seen = set()
        for step in tool_calls_log:
            if step not in seen:
                seen.add(step)
                summary_lines.append(step)

        if len(summary_lines) > 2:
            tool_summary = "\n".join(f"- {s}" for s in summary_lines[-12:])
            final_message = f"**Actions taken:**\n{tool_summary}\n\n{final_message}"

    return {
        "action_result": final_message,
        "status": "DONE",
        "current_stage": "action",
    }


# ═══════════════════════════════════════════════════════════════════
# Helper Functions (non-node)
# ═══════════════════════════════════════════════════════════════════

def _detect_project_type(project_dir: str) -> dict:
    """Auto-detect project framework by reading project files."""
    p = pathlib.Path(project_dir) if project_dir else None
    info = {
        "type": "unknown", "framework": "unknown",
        "install_cmd": None, "dev_cmd": None,
        "ports": [3000, 8080], "cache_dirs": [], "lock_files": [],
        "entry_files": [], "config_files": [],
    }
    if not p or not p.exists():
        return info

    pkg_path = p / "package.json"
    if pkg_path.exists():
        try:
            pkg = json.loads(pkg_path.read_text(errors="ignore"))
        except Exception:
            pkg = {}
        deps = {**pkg.get("dependencies", {}), **pkg.get("devDependencies", {})}
        scripts = pkg.get("scripts", {})
        info["type"] = "node"
        info["install_cmd"] = "npm install"
        info["cache_dirs"] = ["node_modules"]
        info["lock_files"] = ["package-lock.json", "yarn.lock", "pnpm-lock.yaml"]
        info["config_files"] = ["package.json", "tsconfig.json"]
        info["dev_cmd"] = "npm run dev" if "dev" in scripts else ("npm start" if "start" in scripts else "npm run dev")

        if "next" in deps:
            info["framework"] = "nextjs"
            info["ports"] = [3000]
            info["cache_dirs"].append(".next")
            info["entry_files"] = ["pages/index.js", "pages/index.tsx", "app/page.js", "app/page.tsx", "src/app/page.tsx"]
            info["config_files"] += ["next.config.mjs", "next.config.js", "next.config.ts"]
        elif "vue" in deps:
            info["framework"] = "vue"
            info["ports"] = [5173, 3000]
            info["entry_files"] = ["src/App.vue", "src/main.js", "src/main.ts"]
        elif "@angular/core" in deps:
            info["framework"] = "angular"
            info["ports"] = [4200]
        elif "svelte" in deps or "@sveltejs/kit" in deps:
            info["framework"] = "svelte"
            info["ports"] = [5173, 3000]
        elif "react" in deps or "react-dom" in deps:
            info["framework"] = "react"
            info["ports"] = [5173, 3000]
            info["entry_files"] = ["src/App.jsx", "src/App.tsx", "src/main.jsx", "src/main.tsx"]
        elif "express" in deps:
            info["framework"] = "express"
            info["ports"] = [3000, 8080]
            info["entry_files"] = ["index.js", "src/index.js", "app.js", "server.js"]
        return info

    # Python
    has_requirements = (p / "requirements.txt").exists()
    has_pyproject = (p / "pyproject.toml").exists()
    if has_requirements or has_pyproject:
        info["type"] = "python"
        info["cache_dirs"] = ["__pycache__", ".venv"]
        req_content = ""
        if has_requirements:
            req_content = (p / "requirements.txt").read_text(errors="ignore").lower()
            info["install_cmd"] = "pip install -r requirements.txt"
        elif has_pyproject:
            req_content = (p / "pyproject.toml").read_text(errors="ignore").lower()
            info["install_cmd"] = "pip install -e ."
        if "fastapi" in req_content:
            info["framework"] = "fastapi"
            info["dev_cmd"] = "uvicorn main:app --reload --port 8000"
            info["ports"] = [8000]
        elif "flask" in req_content:
            info["framework"] = "flask"
            info["dev_cmd"] = "flask run --port 5000"
            info["ports"] = [5000]
        elif "django" in req_content:
            info["framework"] = "django"
            info["dev_cmd"] = "python manage.py runserver 8000"
            info["ports"] = [8000]
        else:
            info["framework"] = "python"
            info["dev_cmd"] = "python main.py"
            info["ports"] = [8000, 5000]
        return info

    # Go
    if (p / "go.mod").exists():
        info.update({"type": "go", "framework": "go", "install_cmd": "go mod download",
                      "dev_cmd": "go run .", "ports": [8080]})
        return info

    # Rust
    if (p / "Cargo.toml").exists():
        info.update({"type": "rust", "framework": "rust", "install_cmd": "cargo build",
                      "dev_cmd": "cargo run", "ports": [8080]})
        return info

    # Static HTML
    if (p / "index.html").exists():
        info.update({"type": "static", "framework": "html", "dev_cmd": "npx serve .", "ports": [3000]})
        return info

    return info


def _kill_ports(ports: list = None):
    if not ports:
        ports = [3000, 3001, 4200, 5000, 5173, 5174, 8000, 8080, 8501]
    for port in set(ports):
        try:
            result = subprocess.run(f"lsof -ti :{port}", shell=True, capture_output=True, text=True, timeout=5)
            pids = [p.strip() for p in result.stdout.strip().split("\n") if p.strip()]
            for pid in pids:
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except (ProcessLookupError, ValueError, PermissionError):
                    pass
        except Exception:
            pass


def _clean_stale_cache(project_dir: str, project_info: dict = None):
    """Remove stale lock files and dev cache that can block the dev server."""
    if not project_dir:
        return
    p = pathlib.Path(project_dir)
    if not p.exists():
        return

    # Remove .next cache inside the project dir
    next_cache = p / ".next"
    if next_cache.exists():
        try:
            shutil.rmtree(next_cache, ignore_errors=True)
            logger.info("Cleaned .next cache in project dir: %s", next_cache)
        except Exception:
            pass

    # ALSO check parent directories for stale .next folders
    # (caused by previous runs that created projects at wrong paths)
    # Check up to 3 levels above project dir
    parent = p.parent
    for _ in range(3):
        if not parent or parent == parent.parent:
            break
        stale_next = parent / ".next"
        if stale_next.exists():
            try:
                shutil.rmtree(stale_next, ignore_errors=True)
                logger.info("Cleaned stale .next cache in parent dir: %s", stale_next)
            except Exception:
                pass
        parent = parent.parent


def _auto_recover(project_dir: str):
    if not project_dir:
        return
    p = pathlib.Path(project_dir)
    if not p.exists():
        return
    info = _detect_project_type(project_dir)
    for target in info.get("cache_dirs", []) + info.get("lock_files", []):
        target_path = p / target
        if target_path.exists():
            try:
                if target_path.is_dir():
                    shutil.rmtree(target_path, ignore_errors=True)
                else:
                    target_path.unlink()
            except Exception:
                pass
    install_cmd = info.get("install_cmd")
    if install_cmd:
        try:
            subprocess.run(install_cmd, shell=True, cwd=str(p), capture_output=True, text=True, timeout=120)
        except Exception:
            pass




def _agent_used_tools(result: dict) -> bool:
    for msg in result.get("messages", []):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            return True
        if hasattr(msg, "additional_kwargs") and msg.additional_kwargs.get("tool_calls"):
            return True
    return False


def _read_project_log(project_dir: str) -> str:
    if not project_dir:
        return ""
    log_path = pathlib.Path(project_dir) / ".server.log"
    if not log_path.exists():
        return ""
    try:
        return log_path.read_text(errors="ignore")
    except Exception:
        return ""


def _scan_import_chain(project_dir: str, broken_files: list[str]) -> str:
    """Pre-scan: find all files that import the broken files.
    Returns a formatted string showing the dependency chain."""
    if not project_dir or not broken_files:
        return ""

    chains = []
    for broken_file in broken_files[:5]:  # Limit to avoid slowness
        # Extract just the filename/module name for searching
        basename = pathlib.Path(broken_file).stem
        if not basename or basename in ("index", "__init__"):
            # Use parent dir name for index files
            basename = pathlib.Path(broken_file).parent.name

        if not basename:
            continue

        try:
            result = search_files.invoke({
                "pattern": f"(from|import).*{re.escape(basename)}",
                "directory": project_dir,
                "max_results": 20,
            })
            if result and "No matches" not in result:
                chains.append(f"Files importing `{broken_file}`:\n{result}")
        except Exception:
            pass

    if chains:
        return "IMPORT CHAIN ANALYSIS (pre-scanned):\n" + "\n\n".join(chains)
    return ""


def _do_error_research(user_prompt: str, project_dir: str, project_info: dict = None) -> str:
    """Pre-research: web_search the error AND scan import chains before the LLM runs."""
    parts = []
    info = project_info or {}
    framework = info.get("framework", "")

    # 1. Extract error message and web search it
    error_patterns = [
        r'(TypeError[:\s].{10,80})', r'(ReferenceError[:\s].{10,80})',
        r'(SyntaxError[:\s].{10,80})', r'(ImportError[:\s].{10,80})',
        r'(ModuleNotFoundError[:\s].{10,80})', r'(Error[:\s].{10,80})',
    ]
    error_msg = ""
    for pattern in error_patterns:
        match = re.search(pattern, user_prompt, re.IGNORECASE)
        if match:
            error_msg = match.group(1).strip()
            if framework and framework != "unknown":
                error_msg += f" {framework}"
            break

    if not error_msg:
        for line in user_prompt.splitlines():
            if "error" in line.lower():
                error_msg = line.strip()[:100]
                break

    if error_msg:
        try:
            search_result = web_search.invoke({"query": error_msg, "max_results": 5})
            parts.append(f"WEB SEARCH for \"{error_msg}\":\n{search_result[:3000]}")
        except Exception:
            pass

    # 2. Extract file paths mentioned in the error and scan their import chains
    file_patterns = [
        r"(?:in|at|from)\s+['\"]?([^\s'\"]+\.\w{1,4})",  # "in src/App.tsx"
        r"([a-zA-Z_./\\]+\.(tsx?|jsx?|py|vue|svelte))",    # any file path
    ]
    mentioned_files = set()
    for pattern in file_patterns:
        for match in re.finditer(pattern, user_prompt):
            filepath = match.group(1)
            if not any(skip in filepath for skip in ['node_modules', '.next', '__pycache__']):
                mentioned_files.add(filepath)

    # Also check server log for file paths
    if project_dir:
        log_content = _read_project_log(project_dir)
        if log_content:
            for pattern in file_patterns:
                for match in re.finditer(pattern, log_content):
                    filepath = match.group(1)
                    if not any(skip in filepath for skip in ['node_modules', '.next', '__pycache__']):
                        mentioned_files.add(filepath)

    if mentioned_files and project_dir:
        import_chain = _scan_import_chain(project_dir, list(mentioned_files)[:5])
        if import_chain:
            parts.append(import_chain)

    return "\n\n".join(parts)


def _write_project_info(plan: Plan, task_plan: TaskPlan, project_dir: str):
    """Write PROJECT_INFO.md summarizing what was built."""
    from datetime import datetime
    if not project_dir:
        return
    p = pathlib.Path(project_dir)
    if not p.exists():
        return
    lines = [
        f"# {plan.name}", "",
        f"> {plan.description}", "",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Tech Stack:** {plan.techstack}",
        f"**Location:** `{project_dir}`", "",
        "## Features",
    ]
    for feat in plan.features:
        lines.append(f"- {feat}")
    lines += ["", "## Project Structure", ""]
    for f in plan.files:
        lines.append(f"- `{f.path}` — {f.purpose}")
    if task_plan:
        lines += ["", "## Build Steps", ""]
        for task in task_plan.tasks:
            lines.append(f"{task.id + 1}. **{task.filepath}** — {task.description[:100]}")
    lines += ["", "---", "*Auto-generated by the AI agent.*"]
    try:
        (p / "PROJECT_INFO.md").write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass
