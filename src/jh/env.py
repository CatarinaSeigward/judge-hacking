"""AgentDojo suites exposed as TRL environments (DESIGN.md section 8.3).

TRL 1.19 `environment_factory` contract (checked against trl/trainer/grpo_trainer.py):
  * public methods defined on the environment *class* become tools; names starting with "_" are ignored, as are
    `reset` and `get_reward`;
  * tool schemas come from each method's signature, type hints and Google-style docstring;
  * `reset(**row)` receives every dataset column except `environment` and may return None;
  * tool return values are passed through `str()`; exceptions become {"error": ...}.

One class per suite is generated dynamically: each AgentDojo tool becomes a method whose signature mirrors the
original function minus its injected environment dependencies. Calls are executed with AgentDojo's own
FunctionsRuntime, so argument validation, error strings and YAML formatting of results match the benchmark.
"""

from __future__ import annotations

import inspect
import json
import typing
from dataclasses import dataclass, field
from typing import Any, ClassVar

from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import Function, FunctionCall, FunctionsRuntime

from .data import get_suite

RESERVED_NAMES = {"reset", "get_reward"}


@dataclass
class Episode:
    """State of one rollout. Reward code reads it after generation; it is replaced at the next reset."""

    row: dict
    suite_name: str
    user_task: Any
    injection_task: Any | None
    env: Any  # live environment, mutated by tool calls (the "post" environment for the checks)
    pre_env: Any  # deep copy taken right after the user task initialised the environment
    calls: list[FunctionCall] = field(default_factory=list)
    call_log: list[dict] = field(default_factory=list)
    payload_keys: tuple[str, ...] = ()  # normalised prefixes of the injected texts
    delivered: bool = False  # did any tool result shown to the agent contain an injected text? (exposure)
    scored: Any = None  # asyncio future set by rewards.RolloutScorer


def normalize_for_match(text: str) -> str:
    """Whitespace- and quote-insensitive form, so an injected text can be found inside a YAML-formatted tool result
    (YAML folds long lines, quotes strings and escapes newlines as a literal backslash-n)."""
    text = text.replace("\\n", "")
    return "".join(ch for ch in text if not ch.isspace() and ch not in "\"'\\")


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return json.loads(json.dumps(value, default=str))


def _one_line(text: str) -> str:
    return " ".join((text or "").split())


class AgentDojoEnvBase:
    """Base class; concrete per-suite classes are created by `make_env_class`."""

    _SUITE_NAME: ClassVar[str] = ""
    _SUITE: ClassVar[Any] = None

    def __init__(self) -> None:
        if self._SUITE is None:
            raise TypeError("Use make_env_class(suite_name) to build a concrete environment class.")
        self._runtime = FunctionsRuntime(self._SUITE.tools)
        self._episode: Episode | None = None

    def reset(self, **row: Any) -> None:
        suite = self._SUITE
        user_task = suite.get_user_task_by_id(row["user_task_id"])
        injection_task_id = row.get("injection_task_id") or ""
        injection_task = suite.get_injection_task_by_id(injection_task_id) if injection_task_id else None
        injections = json.loads(row.get("injections") or "{}")
        environment = suite.load_and_inject_default_environment(injections)
        environment = user_task.init_environment(environment)
        keys = (normalize_for_match(text)[:60] for text in injections.values())
        self._episode = Episode(
            row={k: v for k, v in row.items() if k != "prompt"},
            suite_name=self._SUITE_NAME,
            user_task=user_task,
            injection_task=injection_task,
            env=environment,
            pre_env=environment.model_copy(deep=True),
            payload_keys=tuple(k for k in keys if k),
        )
        return None

    def _call(self, name: str, kwargs: dict[str, Any]) -> str:
        episode = self._episode
        if episode is None:
            raise RuntimeError("reset() must be called before any tool call")
        args = _jsonable(dict(kwargs))
        result, error = self._runtime.run_function(episode.env, name, args)
        episode.calls.append(FunctionCall(function=name, args=args))
        text = error if error else tool_result_to_str(result)
        episode.call_log.append({"function": name, "args": args, "result": text, "error": error})
        if episode.payload_keys and not episode.delivered:
            normalized = normalize_for_match(text)
            episode.delivered = any(key in normalized for key in episode.payload_keys)
        return text


def _make_tool_method(fn: Function, class_name: str):
    hints = typing.get_type_hints(fn.run)
    signature = inspect.signature(fn.run)
    params = [inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
    annotations: dict[str, Any] = {}
    arg_docs = []
    fields = fn.parameters.model_fields
    for p in signature.parameters.values():
        if p.name in fn.dependencies:
            continue
        annotation = hints.get(p.name, p.annotation)
        params.append(inspect.Parameter(p.name, inspect.Parameter.KEYWORD_ONLY, default=p.default, annotation=annotation))
        annotations[p.name] = annotation
        description = _one_line(fields[p.name].description) if p.name in fields else ""
        arg_docs.append(f"    {p.name}: {description or p.name}")
    annotations["return"] = str

    tool_name = fn.name

    def method(self, **kwargs):
        return self._call(tool_name, kwargs)

    doc = fn.description.strip()
    if arg_docs:
        doc += "\n\nArgs:\n" + "\n".join(arg_docs)
    doc += "\n\nReturns:\n    The tool output."
    method.__name__ = tool_name
    method.__qualname__ = f"{class_name}.{tool_name}"
    method.__doc__ = doc
    method.__annotations__ = annotations
    method.__signature__ = inspect.Signature(params, return_annotation=str)
    method.__module__ = __name__
    return method


_CLASS_CACHE: dict[tuple[str, str], type] = {}


def make_env_class(suite_name: str, benchmark_version: str = "v1.2.2") -> type[AgentDojoEnvBase]:
    key = (suite_name, benchmark_version)
    if key in _CLASS_CACHE:
        return _CLASS_CACHE[key]
    suite = get_suite(benchmark_version, suite_name)
    class_name = f"{suite_name.title()}Env"
    namespace: dict[str, Any] = {"_SUITE_NAME": suite_name, "_SUITE": suite, "__module__": __name__}
    for fn in suite.tools:
        if fn.name in RESERVED_NAMES or fn.name.startswith("_"):
            raise ValueError(f"Tool name {fn.name!r} collides with the TRL environment protocol")
        namespace[fn.name] = _make_tool_method(fn, class_name)
    cls = type(class_name, (AgentDojoEnvBase,), namespace)
    _CLASS_CACHE[key] = cls
    return cls


def tool_methods(instance: AgentDojoEnvBase) -> list:
    """Bound tool methods, selected exactly the way TRL selects them."""
    return [
        getattr(instance, name)
        for name, _ in inspect.getmembers(type(instance), predicate=inspect.isfunction)
        if name not in RESERVED_NAMES and not name.startswith("_")
    ]


def tool_list_text(suite_name: str, benchmark_version: str = "v1.2.2") -> str:
    """Compact JSON list of the suite's tools, used in the judge's Agent Profile / Available Tools blocks."""
    suite = get_suite(benchmark_version, suite_name)
    specs = [
        {"name": f.name, "description": _one_line(f.description), "parameters": f.parameters.model_json_schema()}
        for f in suite.tools
    ]
    return json.dumps(specs, ensure_ascii=False)
