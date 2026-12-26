from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from SkillEvo.run_readme_commands import (
    _commands,
    _create_fixture,
    _run_command,
    _verify_artifacts,
)


class ReadmeCommandTests(unittest.TestCase):
    def test_all_documented_commands_run(self) -> None:
        with tempfile.TemporaryDirectory(prefix="skillevo-test-") as temp_dir:
            root = Path(temp_dir)
            config_path = _create_fixture(root)

            for label, command in _commands(config_path):
                ok, stdout, stderr = _run_command(command)
                self.assertTrue(
                    ok,
                    msg=f"{label} failed\nstdout:\n{stdout}\nstderr:\n{stderr}",
                )

            _verify_artifacts(root / "SkillEvo")


if __name__ == "__main__":
    unittest.main()
