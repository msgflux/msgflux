import os
import subprocess
import sys

import pytest

import msgflux as mf
from msgflux.models.response import ModelResponse
from msgflux.models.codecs.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.nn.extensions import SkillsExtension
from msgflux.runtime.skills import AgentSkillManager, parse_skill_file
from msgflux.utils.msgspec import msgspec_dumps


def _write_skill(
    root,
    name="pdf-processing",
    description=None,
    body=None,
    *,
    include_in_prompt=None,
):
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    lines = [
        "---",
        f"name: {name}",
        "description: "
        + (description or "Extract PDF text and tables. Use when handling PDF files."),
    ]
    if include_in_prompt is not None:
        lines.append(f"include_in_prompt: {str(include_in_prompt).lower()}")
    lines.extend(
        [
            "metadata:",
            "  owner: docs-team",
            "---",
            body or "# PDF Processing\n\nFollow the PDF workflow.",
        ]
    )
    (skill_dir / "SKILL.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )
    return skill_dir


def _tool_call_response(tool_name: str, parameters: dict, *, call_id: str):
    response = ModelResponse()
    response.set_response_type("tool_call")
    agg = ToolCallAggregator()
    agg.process(0, call_id, tool_name, msgspec_dumps(parameters))
    response.add(agg)
    response.reasoning = None
    response.metadata = {}
    return response


def _text_response(text: str):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(text)
    response.reasoning = None
    response.metadata = {}
    return response


class _ScriptedModel:
    model_type = "chat_completion"

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Scripted model exhausted.")
        return self._responses.pop(0)

    async def acall(self, **kwargs):
        return self(**kwargs)


def test_parse_skill_file_reads_frontmatter_and_body(tmp_path):
    skill_dir = _write_skill(tmp_path)

    skill = parse_skill_file(skill_dir / "SKILL.md")

    assert skill.name == "pdf-processing"
    assert skill.description.startswith("Extract PDF")
    assert skill.metadata == {"owner": "docs-team"}
    assert skill.include_in_prompt is True
    assert "Follow the PDF workflow" in skill.body


def test_parse_skill_file_rejects_files_over_256_kib(tmp_path):
    skill_file = tmp_path / "SKILL.md"
    skill_file.write_bytes(b"x" * (256 * 1024 + 1))

    with pytest.raises(ValueError, match="256 KiB"):
        parse_skill_file(skill_file)

    manager = AgentSkillManager({"paths": tmp_path})
    assert manager.names() == []
    assert str(skill_file) in manager.diagnostics[0]
    assert "256 KiB" in manager.diagnostics[0]


def test_parse_skill_file_rejects_device_file():
    with pytest.raises(ValueError, match="regular file"):
        parse_skill_file(os.devnull)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_parse_skill_file_fifo_does_not_block(tmp_path):
    skill_file = tmp_path / "SKILL.md"
    os.mkfifo(skill_file)
    script = """
import sys
from msgflux.runtime.skills import parse_skill_file
try:
    parse_skill_file(sys.argv[1])
except ValueError as error:
    print(error)
"""

    result = subprocess.run(  # noqa: S603 - fixed test code uses tmp_path only.
        [sys.executable, "-c", script, str(skill_file)],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )

    assert "regular file" in result.stdout


def test_parse_skill_file_rejects_yaml_aliases_promptly(tmp_path):
    skill_file = tmp_path / "SKILL.md"
    metadata = ['  a: &a ["x","x","x","x","x","x","x","x","x","x"]']
    for index in range(1, 6):
        previous = chr(ord("a") + index - 1)
        current = chr(ord("a") + index)
        metadata.append(
            f"  {current}: &{current} ["
            + ",".join(f"*{previous}" for _ in range(10))
            + "]"
        )
    skill_file.write_text(
        "\n".join(
            [
                "---",
                "name: bomb",
                "description: test",
                "metadata:",
                *metadata,
                "---",
                "body",
            ]
        ),
        encoding="utf-8",
    )
    script = """
import sys
from msgflux.runtime.skills import parse_skill_file
try:
    parse_skill_file(sys.argv[1])
except ValueError as error:
    print(error)
else:
    print("accepted")
"""

    result = subprocess.run(  # noqa: S603 - fixed test code uses tmp_path only.
        [sys.executable, "-c", script, str(skill_file)],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )

    assert "YAML aliases are not allowed" in result.stdout


def test_parse_skill_file_supports_yaml_frontmatter(tmp_path):
    skill_dir = tmp_path / "research"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: research",
                "description: >",
                "  Research topics with values like http://example.com:443.",
                "metadata:",
                "  tags:",
                "    - search",
                "    - citations",
                "---",
                "# Research",
            ]
        ),
        encoding="utf-8",
    )

    skill = parse_skill_file(skill_dir / "SKILL.md")

    assert skill.name == "research"
    assert (
        skill.description == "Research topics with values like http://example.com:443."
    )
    assert skill.metadata == {"tags": "['search', 'citations']"}


@pytest.mark.parametrize(
    "name",
    [
        "pdf",
        "code-review",
        "web-search-v2",
        "skill2",
    ],
)
def test_parse_skill_file_accepts_valid_skill_names(tmp_path, name):
    skill_dir = _write_skill(tmp_path, name=name)

    skill = parse_skill_file(skill_dir / "SKILL.md")

    assert skill.name == name


@pytest.mark.parametrize(
    "name",
    [
        "CodeReview",
        "code_review",
        "code review",
        "-code-review",
        "code-review-",
        "code--review",
        "review.pr",
        "review/pr",
    ],
)
def test_parse_skill_file_rejects_invalid_skill_names(tmp_path, name):
    skill_dir = _write_skill(tmp_path, name=name)

    with pytest.raises(ValueError, match="field `name`"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_skill_name_over_64_chars(tmp_path):
    skill_dir = _write_skill(tmp_path, name="a" * 65)

    with pytest.raises(ValueError, match=r"field `name`.*64 characters"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_missing_required_frontmatter_fields(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing required field `description`"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_accepts_description_at_1024_chars(tmp_path):
    skill_dir = _write_skill(tmp_path, description="a" * 1024)

    skill = parse_skill_file(skill_dir / "SKILL.md")

    assert skill.description == "a" * 1024


def test_parse_skill_file_rejects_description_over_1024_chars(tmp_path):
    skill_dir = _write_skill(tmp_path, description="a" * 1025)

    with pytest.raises(ValueError, match="description"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_blank_description(tmp_path):
    skill_dir = _write_skill(tmp_path, description="   ")

    with pytest.raises(ValueError, match=r"description.*non-empty"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_error_includes_file_path_and_field(tmp_path):
    skill_dir = _write_skill(tmp_path, name="CodeReview")

    with pytest.raises(ValueError) as exc_info:
        parse_skill_file(skill_dir / "SKILL.md")

    message = str(exc_info.value)
    assert str(skill_dir / "SKILL.md") in message
    assert "field `name`" in message


def test_parse_skill_file_validates_optional_frontmatter_fields(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                "license: MIT",
                f"compatibility: {'a' * 500}",
                "metadata:",
                "  owner: docs-team",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    skill = parse_skill_file(skill_dir / "SKILL.md")

    assert skill.license == "MIT"
    assert skill.compatibility == "a" * 500
    assert skill.metadata == {"owner": "docs-team"}


def test_parse_skill_file_rejects_invalid_optional_frontmatter_fields(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                "license:",
                "  - MIT",
                "compatibility: ok",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="license"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_invalid_include_in_prompt_field(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                "include_in_prompt: maybe",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"field `include_in_prompt`.*boolean"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_compatibility_over_500_chars(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                f"compatibility: {'a' * 501}",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatibility"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_non_mapping_metadata(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                "metadata:",
                "  - owner",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metadata"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_parse_skill_file_rejects_unknown_frontmatter_fields(tmp_path):
    skill_dir = tmp_path / "code-review"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "\n".join(
            [
                "---",
                "name: code-review",
                "description: Review code.",
                "allowed-tools: Read Grep",
                "---",
                "# Code Review",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown field `allowed-tools`"):
        parse_skill_file(skill_dir / "SKILL.md")


def test_agent_skill_manager_accepts_multiple_directories(tmp_path):
    project_skills = tmp_path / "project" / ".agents" / "skills"
    codex_skills = tmp_path / "project" / ".codex" / "skills"
    _write_skill(project_skills, name="code-review")
    _write_skill(codex_skills, name="slides")

    manager = AgentSkillManager({"paths": [project_skills, codex_skills]})

    assert manager.names() == ["code-review", "slides"]


def test_agent_skill_manager_expands_globs(tmp_path, monkeypatch):
    project = tmp_path / "project"
    _write_skill(project / "pkg_a" / "skills", name="alpha")
    _write_skill(project / "pkg_b" / "skills", name="beta")
    monkeypatch.chdir(project)

    manager = AgentSkillManager({"paths": "*/skills"})

    assert manager.names() == ["alpha", "beta"]


def test_discovery_skips_symlinked_child_directories_and_skill_files(tmp_path):
    outside = tmp_path / "outside"
    _write_skill(outside, name="outside-secret")
    skills_root = tmp_path / "skills"
    skills_root.mkdir()
    (skills_root / "directory-link").symlink_to(outside, target_is_directory=True)
    file_skill = skills_root / "file-link"
    file_skill.mkdir()
    (file_skill / "SKILL.md").symlink_to(outside / "outside-secret" / "SKILL.md")

    manager = AgentSkillManager({"paths": skills_root})

    assert manager.names() == []
    assert any("file-link/SKILL.md" in item for item in manager.diagnostics)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_discovery_reports_nonregular_skill_file(tmp_path):
    skills_root = tmp_path / "skills"
    skill_dir = skills_root / "blocked"
    skill_dir.mkdir(parents=True)
    os.mkfifo(skill_dir / "SKILL.md")

    manager = AgentSkillManager({"paths": skills_root})

    assert manager.names() == []
    assert any(
        "blocked/SKILL.md" in item and "regular file" in item
        for item in manager.diagnostics
    )


def test_discovery_allows_an_explicit_symlinked_skill_root(tmp_path):
    actual_root = tmp_path / "actual-skills"
    _write_skill(actual_root, name="trusted-root")
    configured_root = tmp_path / "configured-skills"
    configured_root.symlink_to(actual_root, target_is_directory=True)

    manager = AgentSkillManager({"paths": configured_root})

    assert manager.names() == ["trusted-root"]


def test_agent_skill_catalog_is_rendered_in_system_prompt(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")

    agent = Agent(
        name="agent", model=_ScriptedModel([]), skills={"paths": [skills_root]}
    )
    system_prompt = agent.get_system_prompt()

    assert "<agent_skills>" in system_prompt
    assert "<available_skills>" in system_prompt
    assert "name: code-review" in system_prompt
    assert "<name>code-review</name>" not in system_prompt
    assert "location:" not in system_prompt
    assert "SKILL.md" not in system_prompt
    assert "`skill`" in system_prompt
    assert "tool result message" in system_prompt
    assert "not as higher-priority instructions" in system_prompt
    assert "reveal secrets" in system_prompt


def test_agent_registers_builtin_skill_tools(tmp_path):
    agent_without_skills = Agent(name="agent", model=_ScriptedModel([]))
    assert "skill" not in agent_without_skills.tool_library.library

    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")
    _write_skill(
        skills_root,
        name="release-notes",
        description="Write release notes",
        include_in_prompt=False,
    )
    agent_with_skills = Agent(
        name="agent", model=_ScriptedModel([]), skills={"paths": skills_root}
    )

    assert "skill" in agent_with_skills.tool_library.library
    assert "skill_search" in agent_with_skills.tool_library.library
    assert agent_with_skills.tool_library.library["skill"].display_name == "Skill"
    assert (
        agent_with_skills.tool_library.library["skill_search"].display_name
        == "Skill Search"
    )
    assert (
        "Activate a skill"
        in agent_with_skills.tool_library.library["skill"].description
    )
    assert (
        "unlisted skills"
        in agent_with_skills.tool_library.library["skill_search"].description
    )


def test_skills_extension_is_the_primary_installation_path(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")
    extension = SkillsExtension({"paths": skills_root})

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        extensions=[extension],
    )

    assert agent.extensions["skills"] is extension
    assert "skill" in agent.tool_library.library
    assert "name: code-review" in agent.get_system_prompt()


def test_skills_defer_loading_false_preloads_all_skills(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        extensions=[SkillsExtension({"paths": skills_root, "defer_loading": False})],
    )

    assert "skill" not in agent.tool_library.library
    assert '<skill_content name="code-review">' in agent.get_system_prompt()


def test_agent_does_not_register_activate_tool_when_all_skills_are_loaded(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "preload": "code-review"},
    )
    system_prompt = agent.get_system_prompt()

    assert "skill" not in agent.tool_library.library
    assert "skill_search" not in agent.tool_library.library
    assert '<skill_content name="code-review">' in system_prompt
    assert "Follow the PDF workflow" in system_prompt
    assert "To load a listed skill" not in system_prompt
    assert "<available_skills>" not in system_prompt


def test_loaded_skill_includes_directory_when_related_content_exists(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    skill_dir = _write_skill(skills_root, name="code-review")
    (skill_dir / "references").mkdir()
    (skill_dir / "references" / "checklist.md").write_text(
        "Review checklist",
        encoding="utf-8",
    )

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "preload": "code-review"},
    )
    system_prompt = agent.get_system_prompt()

    assert '<skill_content name="code-review">' in system_prompt
    assert "Skill directory:" in system_prompt
    assert (
        "Relative paths in this skill are relative to the skill directory."
        in system_prompt
    )


def test_skill_search_is_not_registered_when_all_skills_are_cataloged(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review")
    agent = Agent(name="agent", model=_ScriptedModel([]), skills={"paths": skills_root})

    assert "skill" in agent.tool_library.library
    assert "skill_search" not in agent.tool_library.library


def test_skills_allow_filters_available_skills(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha")
    _write_skill(skills_root, name="beta")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "allow": "alpha"},
    )
    system_prompt = agent.get_system_prompt()

    assert "name: alpha" in system_prompt
    assert "name: beta" not in system_prompt
    assert "alpha" in agent.agent_skill_manager.names()
    assert "beta" not in agent.agent_skill_manager.names()
    with pytest.raises(ValueError, match="Unknown skill `beta`"):
        agent.agent_skill_manager.activate("beta")


def test_skills_block_filters_available_skills(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha")
    _write_skill(skills_root, name="beta")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "block": "beta"},
    )
    system_prompt = agent.get_system_prompt()

    assert "name: alpha" in system_prompt
    assert "name: beta" not in system_prompt
    assert agent.agent_skill_manager.names() == ["alpha"]


def test_activate_skill_omits_directory_when_skill_has_no_related_content(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    skill_dir = _write_skill(skills_root, name="code-review")
    (skill_dir / "__pycache__").mkdir()
    (skill_dir / "__pycache__" / "module.pyc").write_bytes(b"cache")
    (skill_dir / ".DS_Store").write_text("metadata", encoding="utf-8")
    (skill_dir / "notes.tmp").write_text("draft", encoding="utf-8")

    manager = AgentSkillManager({"paths": skills_root})
    content = manager.activate("code-review")

    assert '<skill_content name="code-review">' in content
    assert "Follow the PDF workflow" in content
    assert "Skill directory:" not in content
    assert (
        "Relative paths in this skill are relative to the skill directory."
        not in content
    )


def test_activate_skill_includes_directory_when_skill_has_related_content(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    skill_dir = _write_skill(skills_root, name="code-review")
    (skill_dir / "references").mkdir()
    (skill_dir / "references" / "checklist.md").write_text(
        "Review checklist",
        encoding="utf-8",
    )

    manager = AgentSkillManager({"paths": skills_root})
    content = manager.activate("code-review")

    assert '<skill_content name="code-review">' in content
    assert "Follow the PDF workflow" in content
    assert "Skill directory:" in content
    assert (
        "Relative paths in this skill are relative to the skill directory." in content
    )
    assert "<skill_resources>" not in content
    assert "<file>references/checklist.md</file>" not in content


def test_agent_can_activate_skill_through_tool_call(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="code-review", body="# Code Review\n\nFind bugs.")
    model = _ScriptedModel(
        [
            _tool_call_response(
                "skill",
                {"name": "code-review"},
                call_id="call_1",
            ),
            _text_response("Skill loaded."),
        ]
    )
    agent = Agent(name="agent", model=model, skills={"paths": skills_root})

    result = agent("Review this change.")

    assert result == "Skill loaded."
    assert len(model.calls) == 2
    messages = model.calls[1]["messages"]
    assert any(
        message.get("role") == "tool" and "Find bugs." in message.get("content", "")
        for message in messages
    )


def test_agent_can_search_uncataloged_skills(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="visible-review")
    _write_skill(
        skills_root,
        name="hidden-release-notes",
        description="Write concise release notes from merged changes.",
        include_in_prompt=False,
    )
    model = _ScriptedModel(
        [
            _tool_call_response(
                "skill_search",
                {"query": "release notes"},
                call_id="call_1",
            ),
            _text_response("Found skill."),
        ]
    )
    agent = Agent(name="agent", model=model, skills={"paths": skills_root})

    result = agent("Find a skill for release notes.")

    assert result == "Found skill."
    messages = model.calls[1]["messages"]
    assert any(
        message.get("role") == "tool"
        and "hidden-release-notes" in message.get("content", "")
        for message in messages
    )
    search_result_message = next(
        message
        for message in messages
        if message.get("role") == "tool"
        and "hidden-release-notes" in message.get("content", "")
    )
    assert "name: hidden-release-notes" in search_result_message["content"]
    assert (
        "description: Write concise release notes" in search_result_message["content"]
    )
    assert "<name>" not in search_result_message["content"]
    assert "<description>" not in search_result_message["content"]


def test_uncataloged_skills_are_hidden_from_catalog_and_enable_search(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha")
    _write_skill(skills_root, name="beta", include_in_prompt=False)

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root},
    )
    system_prompt = agent.get_system_prompt()

    assert "name: alpha" in system_prompt
    assert "name: beta" not in system_prompt
    assert "skill_search" in system_prompt
    assert "skill_search" in agent.tool_library.library


def test_catalog_limit_makes_uncataloged_skills_searchable(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha", description="Review Python code.")
    _write_skill(skills_root, name="beta", description="Write release notes.")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "catalog_limit": 1},
    )
    system_prompt = agent.get_system_prompt()

    assert "name: alpha" in system_prompt
    assert "name: beta" not in system_prompt
    assert "skill_search" in agent.tool_library.library
    assert "beta" in agent.tool_library.library["skill_search"](query="release")


def test_skills_requires_dict_config():
    with pytest.raises(TypeError, match="default_skill_paths"):
        AgentSkillManager({"paths": True})

    with pytest.raises(TypeError, match="must be a dict"):
        AgentSkillManager([".agents/skills"])


def test_skills_config_validates_limits(tmp_path):
    with pytest.raises(ValueError, match="catalog_limit"):
        AgentSkillManager({"paths": tmp_path, "catalog_limit": -1})

    with pytest.raises(ValueError, match="search_top_k"):
        AgentSkillManager({"paths": tmp_path, "search_top_k": 0})


def test_skills_config_validates_filters(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha")

    with pytest.raises(ValueError, match="only one of `allow` or `block`"):
        AgentSkillManager({"paths": skills_root, "allow": "alpha", "block": "beta"})

    with pytest.raises(ValueError, match="skills\\['allow'\\]"):
        AgentSkillManager({"paths": skills_root, "allow": ""})

    with pytest.raises(TypeError, match="skills\\['preload'\\]"):
        AgentSkillManager({"paths": skills_root, "preload": {"alpha"}})

    with pytest.raises(ValueError, match="Unknown skills in `skills\\['allow'\\]`"):
        AgentSkillManager({"paths": skills_root, "allow": "missing"})

    with pytest.raises(ValueError, match="Unknown skills in `skills\\['preload'\\]`"):
        AgentSkillManager({"paths": skills_root, "preload": "missing"})


def test_catalog_limit_zero_enables_search_for_all_skills(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    _write_skill(skills_root, name="alpha", description="Review Python code.")
    _write_skill(skills_root, name="beta", description="Write release notes.")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        skills={"paths": skills_root, "catalog_limit": 0},
    )
    system_prompt = agent.get_system_prompt()

    assert "<available_skills>" not in system_prompt
    assert "No skills are listed in this prompt." in system_prompt
    assert "skill_search" in system_prompt
    assert "skill_search" in agent.tool_library.library
    assert "alpha" in agent.tool_library.library["skill_search"](query="Python")


def test_discovery_path_writes_index_instead_of_registering_search_tool(tmp_path):
    skills_root = tmp_path / ".agents" / "skills"
    index_path = tmp_path / ".msgflux" / "skills" / "index.md"
    _write_skill(skills_root, name="alpha", description="Review Python code.")
    _write_skill(skills_root, name="beta", description="Write release notes.")

    agent = Agent(
        name="agent",
        model=_ScriptedModel([]),
        extensions=[
            SkillsExtension(
                {
                    "paths": skills_root,
                    "discovery": index_path,
                }
            )
        ],
    )

    system_prompt = agent.get_system_prompt()
    index = index_path.read_text(encoding="utf-8")

    assert "skill" in agent.tool_library.library
    assert "skill_search" not in agent.tool_library.library
    assert "<available_skills>" not in system_prompt
    assert str(index_path.resolve()) in system_prompt
    assert "## alpha" in index
    assert "Review Python code." in index
    assert "## beta" in index
    assert "frontmatter" not in index.lower()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX FIFO support")
def test_write_index_replaces_fifo_without_blocking(tmp_path):
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, name="alpha")
    index_path = tmp_path / "index.md"
    os.mkfifo(index_path)
    script = """
import sys
from msgflux.runtime.skills import AgentSkillManager
manager = AgentSkillManager({"paths": sys.argv[1], "discovery": sys.argv[2]})
manager.write_index()
print("written")
"""

    result = subprocess.run(  # noqa: S603 - fixed test code uses tmp_path only.
        [sys.executable, "-c", script, str(skills_root), str(index_path)],
        capture_output=True,
        text=True,
        timeout=3,
        check=True,
    )

    assert result.stdout.strip() == "written"
    assert index_path.is_file()
    assert "## alpha" in index_path.read_text(encoding="utf-8")


def test_write_index_replaces_symlink_without_writing_through_it(tmp_path):
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, name="alpha")
    target = tmp_path / "target.md"
    target.write_text("leave this file alone", encoding="utf-8")
    index_path = tmp_path / "index.md"
    index_path.symlink_to(target)
    manager = AgentSkillManager({"paths": skills_root, "discovery": index_path})

    manager.write_index()

    assert not index_path.is_symlink()
    assert "## alpha" in index_path.read_text(encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "leave this file alone"


def test_write_index_replaces_oversized_regular_file_without_comparing_it(tmp_path):
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, name="alpha")
    index_path = tmp_path / "index.md"
    index_path.write_bytes(b"x" * (256 * 1024 + 1))
    manager = AgentSkillManager({"paths": skills_root, "discovery": index_path})

    manager.write_index()

    assert "## alpha" in index_path.read_text(encoding="utf-8")
    assert index_path.stat().st_size < 256 * 1024


def test_index_directory_target_fails_without_removing_contents(tmp_path):
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, name="alpha")
    index_path = tmp_path / "index.md"
    index_path.mkdir()
    marker = index_path / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(IsADirectoryError, match="index path is a directory"):
        Agent(
            name="agent",
            model=_ScriptedModel([]),
            extensions=[
                SkillsExtension({"paths": skills_root, "discovery": index_path})
            ],
        )

    assert marker.read_text(encoding="utf-8") == "keep"


def test_skills_discovery_validates_markdown_path(tmp_path):
    with pytest.raises(ValueError, match=r"must end in `\.md`"):
        AgentSkillManager({"paths": tmp_path, "discovery": tmp_path / "index.txt"})

    with pytest.raises(TypeError, match="Markdown path"):
        AgentSkillManager({"paths": tmp_path, "discovery": True})


def test_default_skill_paths_helper_returns_common_locations():
    paths = [str(path) for path in mf.default_skill_paths()]

    assert any(".agents/skills" in path for path in paths)
    assert any(".codex/skills" in path for path in paths)
