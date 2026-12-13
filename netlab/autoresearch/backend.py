"""LLM backends for scripted responses, CLI tools, and HTTP APIs."""

from __future__ import annotations

import json
import random
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from http.client import HTTPException
from pathlib import Path

from netlab.runtime import require_executable

from ._documents import write_yaml
from .project import Project
from .prompt import REFLECTION_SYSTEM_PROMPT

SUPPORTED_BACKENDS = ("mock", "claude-cli", "codex-cli", "openai")
DEFAULT_CLAUDE_MODEL = "opus"
DEFAULT_CODEX_MODEL = ""
DEFAULT_OPENAI_MODEL = "gpt-4"


class LLMBackend(ABC):
    """Interface for one text-generation request."""

    @abstractmethod
    def generate(self, prompt: str, system: str = "") -> str:
        """Return generated text; raise on failure."""


class MockBackend(LLMBackend):
    """Backend that returns scripted responses in order. For testing."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.calls: list[tuple[str, str]] = []

    def generate(self, prompt: str, system: str = "") -> str:
        self.calls.append((prompt, system))
        if self._index >= len(self._responses):
            raise StopIteration("MockBackend: no more scripted responses")
        response = self._responses[self._index]
        self._index += 1
        return response


class SeededMockBackend:
    """Offline proposals drawn from the project of the run that asks.

    It holds no project. A run gives the project it is bound to with each
    request, and the answer depends only on that project's ``config.yml``
    ``seed``, its template and the request, so the seed a run proposes with is
    the seed it logs. A hypothesis request gets values drawn from the
    template: an enum value, an int on its range and step, or a float within
    its range. A reflection request gets a short strategy note. Because
    nothing depends on earlier calls, a resumed run that rebuilds the same
    prompt gets the same answer as an uninterrupted one.
    """

    @staticmethod
    def check(project: Project) -> None:
        """Refuse a project the mock cannot answer for: no seed, or no range."""
        if project.seed is None:
            raise ValueError(
                f"Mock backend: {project.directory / 'config.yml'} needs a seed"
            )
        for name, spec in project.template.params.items():
            if spec.type != "enum" and spec.range is None:
                raise ValueError(f"Mock backend: parameter {name} needs a range")

    def generate(self, project: Project, prompt: str, system: str = "") -> str:
        """The answer to a request of a run of ``project``."""
        self.check(project)
        rng = random.Random(f"{project.seed}\0{system}\0{prompt}")
        if system == REFLECTION_SYSTEM_PROMPT:
            return (
                f"```json\n{{}}\n```\n\nSTRATEGY:\nMock note {rng.randrange(10**6)}.\n"
            )
        params: dict[str, object] = {}
        for name, spec in project.template.params.items():
            if spec.type == "enum":
                params[name] = rng.choice(spec.values or [])
                continue
            assert spec.range is not None
            low, high = spec.range
            if spec.type == "int":
                params[name] = rng.randrange(
                    int(low), int(high) + 1, int(spec.step or 1)
                )
            else:
                # Not rounded: a narrow range has no 4-digit value inside it.
                params[name] = min(max(rng.uniform(low, high), low), high)
        return "```yaml\n" + write_yaml({"params": params}) + "```\n"


class ClaudeCLIBackend(LLMBackend):
    """Backend that calls the `claude` CLI tool via subprocess."""

    def __init__(
        self,
        model: str = DEFAULT_CLAUDE_MODEL,
        command: str | None = None,
        timeout: float = 120,
    ) -> None:
        self.model = model
        self.command = command
        self.timeout = timeout

    def generate(self, prompt: str, system: str = "") -> str:
        # Claude Code headless mode uses -p/--print with the prompt as its value.
        executable = require_executable(
            "claude",
            explicit=self.command,
            env_var="CLAUDE_BIN",
            display_name="Claude CLI",
        )
        cmd = [executable, "-p", prompt]
        if self.model:
            cmd.extend(["--model", self.model])
        if system:
            cmd.extend(["--system-prompt", system])
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Claude CLI timed out after {self.timeout}s") from exc
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Claude CLI executable not found: {executable}"
            ) from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"claude CLI failed (exit {result.returncode}): {result.stderr}"
            )
        return result.stdout


class CodexCLIBackend(LLMBackend):
    """Generate text with ``codex exec`` in ephemeral, read-only mode.

    Read the response from the file written by ``--output-last-message``.
    """

    def __init__(
        self,
        model: str = DEFAULT_CODEX_MODEL,
        command: str | None = None,
        timeout: float = 120,
    ) -> None:
        self.model = model
        self.command = command
        self.timeout = timeout

    def generate(self, prompt: str, system: str = "") -> str:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tmp:
            output_path = tmp.name

        try:
            executable = require_executable(
                "codex",
                explicit=self.command,
                env_var="CODEX_BIN",
                display_name="Codex CLI",
            )
            cmd = [
                executable,
                "exec",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "-o",
                output_path,
            ]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.append(full_prompt)
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"Codex CLI timed out after {self.timeout}s"
                ) from exc
            except FileNotFoundError as exc:
                raise RuntimeError(
                    f"Codex CLI executable not found: {executable}"
                ) from exc
            if result.returncode != 0:
                raise RuntimeError(
                    f"codex CLI failed (exit {result.returncode}): {result.stderr}"
                )
            output = Path(output_path).read_text(encoding="utf-8")
            return output
        finally:
            Path(output_path).unlink(missing_ok=True)


class OpenAICompatibleBackend(LLMBackend):
    """Call an OpenAI-compatible HTTP API, retrying 429 and server errors."""

    # Tests can override retry limits and delay.
    max_retries: int = 3
    base_delay: float = 2.0  # seconds

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: int = 120,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, prompt: str, system: str = "") -> str:
        # base_url may or may not include /v1 — normalize
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body = json.dumps({"model": self.model, "messages": messages}).encode()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_exc: BaseException | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode())
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str):
                        raise RuntimeError("Backend response must contain text content")
                    return content
            except urllib.error.HTTPError as exc:
                status = exc.code
                if status == 429:
                    retry_after = (
                        exc.headers.get("Retry-After") if exc.headers else None
                    )
                    try:
                        delay = (
                            min(60.0, max(0.0, float(retry_after)))
                            if retry_after is not None
                            else self.base_delay * (2**attempt)
                        )
                    except ValueError:
                        delay = self.base_delay * (2**attempt)
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep(delay)
                        continue
                    raise RuntimeError(
                        f"HTTP {status} after {self.max_retries + 1} attempts"
                    ) from exc
                elif status >= 500:
                    delay = self.base_delay * (2**attempt)
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep(delay)
                        continue
                    raise RuntimeError(
                        f"HTTP {status} after {self.max_retries + 1} attempts"
                    ) from exc
                else:
                    # 4xx (except 429): fail immediately
                    raise RuntimeError(f"HTTP {status}: {exc.reason}") from exc
            except urllib.error.URLError as exc:
                # Connection refused, DNS failure, etc.
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.base_delay * (2**attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"connection error after {self.max_retries + 1} attempts: {exc.reason}"
                ) from exc
            except (TimeoutError, OSError, HTTPException) as exc:
                # Socket timeout or low-level OS error
                last_exc = exc
                msg = str(exc).lower()
                if "timed out" in msg or isinstance(exc, TimeoutError):
                    raise RuntimeError(f"timeout after {self.timeout}s: {exc}") from exc
                # Other OS errors: retry
                if attempt < self.max_retries:
                    delay = self.base_delay * (2**attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"connection error after {self.max_retries + 1} attempts: {exc}"
                ) from exc

        raise RuntimeError(
            f"Unexpected retry exhaustion: {last_exc}"
        )  # pragma: no cover
