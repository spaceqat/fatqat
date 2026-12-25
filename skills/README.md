# Agent skills for FatQat users

This folder holds [Agent Skills](https://agentskills.io) for people who write
FatQat code with a coding agent such as Claude Code or Codex. A skill gives the
agent a short orientation: the calling pattern, which backend answers which
question, how to read results, how to keep a simulation fast, and which
documentation page to read for a task.

These skills are for code that uses FatQat. To contribute to FatQat itself,
follow [AGENTS.md](../AGENTS.md) and [CONTRIBUTING.md](../CONTRIBUTING.md).

| Skill | Use it when |
| --- | --- |
| [`fatqat`](fatqat/SKILL.md) | Writing, running, or speeding up programs that `import fatqat` |

## Install

Copy the skill folder into the directory your agent reads skills from.

For Claude Code, use your own skills directory for every project:

```sh
cp -r skills/fatqat ~/.claude/skills/
```

Or put it in a single project:

```sh
mkdir -p .claude/skills && cp -r skills/fatqat .claude/skills/
```

Codex, GitHub Copilot, Cursor, and Gemini CLI read `.agents/skills/`, in a
project or in your home directory:

```sh
mkdir -p .agents/skills && cp -r skills/fatqat .agents/skills/
```

The skill describes the FatQat API on `main`. Copy it again after you upgrade
FatQat.

## Keeping the skills correct

`tests/docs/test_markdown_examples.py` runs the `python` and `pycon` blocks in
these files in the same way it runs the user guide. Update a skill in the same
change that alters the behavior it describes.
