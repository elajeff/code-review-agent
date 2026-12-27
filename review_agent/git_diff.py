"""Read bounded Python diffs and track the new line numbers in changed lines."""

from __future__ import annotations

import ast
import codecs
import os
import re
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .source import read_reviewed_source, split_lines

HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
DIFF_TIMEOUT_SECONDS = 30
READ_CHUNK_BYTES = 4096


@dataclass
class ChangedFile:
    path: str
    diff: str
    changed_lines: set[int] = field(default_factory=set)


def _run_bounded_diff(repo: Path, command: list[str], max_chars: int) -> str:
    """Read Git output in small chunks and stop if the character limit is exceeded."""
    output: list[str] = []
    too_large = threading.Event()
    read_errors: list[OSError] = []

    try:
        with tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command,
                cwd=repo,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
            )
            if process.stdout is None:  # Defensive: stdout is configured as a pipe above.
                process.kill()
                process.wait()
                raise ValueError("Could not read Git diff output.")

            # Drain stdout on a reader thread so the main thread can enforce a timeout.
            def collect_output() -> None:
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                char_count = 0
                try:
                    while True:
                        chunk = process.stdout.read(READ_CHUNK_BYTES)
                        if not chunk:
                            break
                        text = decoder.decode(chunk)
                        char_count += len(text)
                        if char_count > max_chars:
                            too_large.set()
                            process.kill()
                            return
                        output.append(text)

                    final_text = decoder.decode(b"", final=True)
                    char_count += len(final_text)
                    if char_count > max_chars:
                        too_large.set()
                        process.kill()
                        return
                    if final_text:
                        output.append(final_text)
                except OSError as exc:
                    read_errors.append(exc)
                    process.kill()
                finally:
                    process.stdout.close()

            reader = threading.Thread(target=collect_output, daemon=True)
            reader.start()
            try:
                return_code = process.wait(timeout=DIFF_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as exc:
                process.kill()
                process.wait()
                reader.join()
                raise ValueError("Git diff timed out after 30 seconds.") from exc
            reader.join()

            if too_large.is_set():
                raise ValueError(
                    f"Python diff exceeds the {max_chars:,}-character limit. "
                    "Review a smaller set of commits or raise REVIEW_MAX_DIFF_CHARS cautiously."
                )
            if read_errors:
                raise ValueError("Could not read Git diff output.") from read_errors[0]
            if return_code != 0:
                stderr_file.seek(0, os.SEEK_END)
                size = stderr_file.tell()
                stderr_file.seek(max(0, size - 1000))
                reason = stderr_file.read().decode("utf-8", errors="replace").strip()
                reason = reason[-500:] if reason else "git diff failed"
                raise ValueError(f"Could not compare against the requested base ref: {reason}")

            return "".join(output)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Git diff timed out or could not be started.") from exc


def find_repo_root(path: Path) -> Path:
    """Return the top folder of the working tree that contains path."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not inspect the target Git repository.") from exc
    if result.returncode != 0:
        raise ValueError(f"{path} is not a Git working tree.")
    return Path(result.stdout.strip())


def get_python_diff(
    repo: Path,
    base_ref: str,
    max_chars: int,
) -> tuple[str, list[ChangedFile]]:
    if not isinstance(base_ref, str) or not base_ref.strip() or base_ref.startswith("-") or "\x00" in base_ref:
        raise ValueError("Base ref is empty or invalid.")
    if not isinstance(max_chars, int) or max_chars < 1:
        raise ValueError("Diff character limit must be a positive integer.")

    repo = find_repo_root(repo)
    # The parser expects Git's default format, so override settings that change it.
    command = [
        "git", "-c", "diff.suppressBlankEmpty=false", "diff", "--no-color",
        "--src-prefix=a/", "--dst-prefix=b/", "--no-ext-diff", "--no-textconv", "--unified=3",
        f"{base_ref}...HEAD", "--", "*.py",
    ]
    # A file's byte order mark shows up after the +, - or space of its first line.
    diff_text = re.sub(r"(?m)^([ +-])\ufeff", r"\1", _run_bounded_diff(repo, command, max_chars))
    diff_text = diff_text.replace("\r\n", "\n")
    return diff_text, parse_diff(diff_text)


def leave_out_unreadable(
    repo: Path, diff_text: str, changed_files: list[ChangedFile],
) -> tuple[str, list[ChangedFile], list[str]]:
    """Drop files that can't be read back, since every finding in them would be rejected."""
    skipped = [item.path for item in changed_files if read_reviewed_source(repo, item.path) is None]
    if skipped:
        sections = re.split(r"(?m)^(?=diff --git )", diff_text)
        diff_text = "".join(
            section for section in sections if not any(item.path in skipped for item in parse_diff(section))
        )
    return diff_text, [item for item in changed_files if item.path not in skipped], skipped


def with_new_line_numbers(diff_text: str) -> Iterator[tuple[int | None, str]]:
    """Pair each diff line with its line number in the new file, or None if it has none."""
    number: int | None = None
    for line in split_lines(diff_text):
        match = HUNK.match(line)
        if match:
            number = int(match.group(1))
            yield None, line
        elif line.startswith("diff --git "):
            number = None
            yield None, line
        elif number is not None and line.startswith(("+", " ")):
            yield number, line
            number += 1
        else:
            yield None, line


def _new_path(header: str) -> str | None:
    """Read the path from a "+++" header; None means the file was deleted."""
    # Git ends the header with a tab when the name contains a space.
    path = header[4:].removesuffix("\t")
    if path.startswith('"'):
        try:
            # Git quotes special characters and UTF-8 bytes as C escapes.
            path = ast.literal_eval("b" + path).decode("utf-8")
        except (SyntaxError, ValueError, UnicodeError) as error:
            raise ValueError("Could not decode a quoted Git filename.") from error
    if path == "/dev/null":
        return None
    if not path.startswith("b/"):
        raise ValueError("Unsupported Git diff filename.")
    return path[2:]


def number_diff(diff_text: str) -> str:
    """Show new-file line numbers and plain paths, so the model doesn't have to work them out."""
    output: list[str] = []
    for number, line in with_new_line_numbers(diff_text):
        if number is not None:
            line = f"{number:>4}: {line}"
        elif line.startswith("+++ "):
            path = _new_path(line)
            line = f"File: {path}" if path else line
        output.append(line)
    return "\n".join(output)


def parse_diff(diff_text: str) -> list[ChangedFile]:
    files: list[ChangedFile] = []
    current: ChangedFile | None = None
    current_diff: list[str] = []

    def finish() -> None:
        nonlocal current, current_diff
        if current is not None:
            current.diff = "\n".join(current_diff)
            files.append(current)
        current = None
        current_diff = []

    for number, line in with_new_line_numbers(diff_text):
        if line.startswith("diff --git "):
            finish()
            continue
        # An added line starting with "++ " looks the same, but it has a number.
        if number is None and line.startswith("+++ "):
            path = _new_path(line)
            if path is None:
                continue
            current = ChangedFile(path=path, diff="")
            current_diff = [line]
            continue
        if current is None:
            continue
        current_diff.append(line)
        if number is not None and line.startswith("+"):
            current.changed_lines.add(number)
    finish()
    return [item for item in files if item.changed_lines]
