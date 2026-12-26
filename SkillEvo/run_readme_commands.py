from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from autoskill import AutoSkill, AutoSkillConfig
from autoskill.skill_provenance import record_online_skill_updates


TEST_USER_ID = "u1"
TEST_SKILL_ID = "11111111-1111-4111-8111-111111111111"
MOCK_ANSWER = json.dumps({"answer": True, "source": "https://example.com"})
MOCK_JUDGE = json.dumps({"pass": True, "reason": "Requirement satisfied."})
MOCK_MUTATION = json.dumps(
    {
        "name": "readme-demo-skill",
        "description": "Answer concisely with sources.",
        "instructions": "Answer first. Cite sources. Output JSON.",
        "tags": ["demo"],
        "triggers": ["demo"],
    }
)
CUSTOM_INPUT = (
    "input_template\uff1a\u8bf7\u770b\u8fd9\u4e2a\u53e5\u5b50\uff1a"
    "{{sentence}}\uff0c\u8fd9\u53e5\u8bdd\u91cc\u6709\u6ca1\u6709\u4eba\u540d\uff1f"
)


def _create_fixture(root: Path) -> Path:
    store_path = root / "SkillBank"
    evo_root = root / "SkillEvo"
    sdk = AutoSkill(
        AutoSkillConfig(
            llm={"provider": "mock", "response": '{"skills": []}'},
            embeddings={"provider": "hashing", "dims": 64},
            store={"provider": "local", "path": str(store_path)},
            maintenance_strategy="heuristic",
            bm25_weight=0.0,
        )
    )
    skill = sdk.upsert(
        user_id=TEST_USER_ID,
        skill_id=TEST_SKILL_ID,
        name="readme-demo-skill",
        description="Answer clearly, cite sources, and avoid unsupported claims.",
        instructions=(
            "Answer first. Keep the answer within 2 paragraphs. "
            "Cite sources with links. Do not make unfounded claims. Output valid JSON."
        ),
        triggers=["demo"],
        tags=["demo"],
    )
    for index in range(1, 7):
        record_online_skill_updates(
            sdk=sdk,
            user_id=TEST_USER_ID,
            updated=[skill],
            messages=[
                {"role": "user", "content": f"Demo question {index}: answer and cite a source."},
                {"role": "assistant", "content": f"Demo answer {index}."},
            ],
            metadata={"channel": "readme-test", "source_label": f"demo-{index}"},
        )

    config_path = root / "skillevo.toml"
    lines = [
        f"evo_root = {json.dumps(str(evo_root))}",
        f"store_path = {json.dumps(str(store_path))}",
        'mutation_mode = "hybrid"',
        "mutation_budget = 6",
        "replay_limit = 6",
        "min_replay_samples = 2",
        "dev_split_ratio = 0.7",
        "max_eval_rules = 4",
        f"llm = {{ provider = \"mock\", model = \"mock\", response = {json.dumps(MOCK_ANSWER)} }}",
        f"judge_llm = {{ provider = \"mock\", model = \"mock\", response = {json.dumps(MOCK_JUDGE)} }}",
        f"mutator_llm = {{ provider = \"mock\", model = \"mock\", response = {json.dumps(MOCK_MUTATION)} }}",
    ]
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path


def _commands(config_path: Path) -> List[Tuple[str, List[str]]]:
    python = sys.executable
    config = str(config_path)
    common_one_skill = [
        python,
        "-m",
        "SkillEvo.run_one_skill_with_llm",
        "--config",
        config,
        "--user-id",
        TEST_USER_ID,
        "--skill-id",
        TEST_SKILL_ID,
        "--llm-provider",
        "mock",
        "--llm-model",
        "mock",
        "--llm-response",
        MOCK_ANSWER,
    ]
    return [
        (
            "build replay",
            [
                python,
                "-m",
                "SkillEvo.cli",
                "--config",
                config,
                "build-replay",
                "--user-id",
                TEST_USER_ID,
                "--skill-id",
                TEST_SKILL_ID,
            ],
        ),
        (
            "compile evals",
            [
                python,
                "-m",
                "SkillEvo.cli",
                "--config",
                config,
                "compile-evals",
                "--user-id",
                TEST_USER_ID,
                "--skill-id",
                TEST_SKILL_ID,
            ],
        ),
        (
            "run full loop",
            [
                python,
                "-m",
                "SkillEvo.cli",
                "--config",
                config,
                "run",
                "--user-id",
                TEST_USER_ID,
                "--skill-id",
                TEST_SKILL_ID,
            ],
        ),
        (
            "run one replay sample",
            common_one_skill
            + [
                "--sample-split",
                "mutate_dev",
                "--sample-index",
                "0",
            ],
        ),
        (
            "run custom input",
            common_one_skill + ["--custom-input", CUSTOM_INPUT],
        ),
        (
            "run autoresearch loop",
            [
                python,
                "-m",
                "SkillEvo.run_autoresearch_skill",
                "--config",
                config,
                "--user-id",
                TEST_USER_ID,
                "--skill-id",
                TEST_SKILL_ID,
                "--llm-provider",
                "mock",
                "--llm-model",
                "mock",
                "--llm-response",
                MOCK_ANSWER,
                "--judge-provider",
                "mock",
                "--judge-model",
                "mock",
                "--judge-response",
                MOCK_JUDGE,
                "--mutator-provider",
                "mock",
                "--mutator-model",
                "mock",
                "--mutator-response",
                MOCK_MUTATION,
                "--mutation-mode",
                "hybrid",
                "--mutation-budget",
                "6",
                "--replay-limit",
                "6",
                "--min-replay-samples",
                "2",
                "--json-only",
            ],
        ),
    ]


def _verify_artifacts(evo_root: Path) -> None:
    replay_files = list((evo_root / "datasets").glob("*/replay_pool.jsonl"))
    if not replay_files or not replay_files[0].read_text(encoding="utf-8").strip():
        raise RuntimeError("build-replay did not create a non-empty replay pool")
    eval_files = list((evo_root / "evals").glob("*/eval_spec.json"))
    if not eval_files:
        raise RuntimeError("compile-evals did not create eval_spec.json")
    run_reports = list((evo_root / "runs").glob("*/*/summary.json"))
    if len(run_reports) < 2:
        raise RuntimeError(f"expected at least 2 run summaries, found {len(run_reports)}")


def _run_command(command: List[str]) -> Tuple[bool, str, str]:
    env = os.environ.copy()
    current_pythonpath = str(env.get("PYTHONPATH") or "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not current_pythonpath
        else os.pathsep.join([str(REPO_ROOT), current_pythonpath])
    )
    result = subprocess.run(
        command,
        cwd=str(REPO_ROOT),
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.returncode == 0, result.stdout, result.stderr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all commands documented in SkillEvo/README.md in an isolated test fixture."
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the isolated SkillBank and SkillEvo artifacts after the run.",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(
        prefix="skillevo-readme-",
        delete=not args.keep_temp,
    ) as temp_dir:
        root = Path(temp_dir)
        config_path = _create_fixture(root)
        commands = _commands(config_path)
        total = len(commands)

        for index, (label, command) in enumerate(commands, start=1):
            print(f"[{index}/{total}] {label}")
            print(f"  {shlex.join(command)}")
            ok, stdout, stderr = _run_command(command)
            if not ok:
                print(stdout, file=sys.stderr)
                print(stderr, file=sys.stderr)
                raise SystemExit(f"README command failed: {label}")
            print("  OK")

        _verify_artifacts(root / "SkillEvo")
        print(f"All {total} README commands passed.")
        if args.keep_temp:
            print(f"Artifacts kept at: {root}")


if __name__ == "__main__":
    main()
