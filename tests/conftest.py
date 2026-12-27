import subprocess

import pytest


@pytest.fixture
def git(tmp_path):
    """Run a Git command in the test's temporary folder."""
    def run(*args):
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=tmp_path, check=True, capture_output=True,
        )

    return run
