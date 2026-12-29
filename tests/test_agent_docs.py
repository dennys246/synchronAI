"""AGENTS.md is the only agent instruction file, and it fits every tool's size limit."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "AGENTS.md"

# Antigravity cuts a file off at 24,000 bytes; Codex stops at 32 KiB.
MAX_BYTES = 24_000

COMPETING = [
    "AGENTS.override.md", "AGENT.md", "CLAUDE.local.md", ".claude/CLAUDE.md", "GEMINI.md",
    ".cursorrules", ".windsurfrules", ".clinerules", ".rules", ".github/copilot-instructions.md",
]


def test_claude_md_only_imports_agents_md():
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"


def test_agents_md_fits_and_is_complete():
    data = AGENTS.read_bytes()
    assert len(data) < MAX_BYTES
    assert data.decode("utf-8").rstrip().endswith("End of AGENTS.md")


def test_no_competing_instruction_files():
    assert [name for name in COMPETING if (ROOT / name).exists()] == []


def test_agents_md_links_resolve():
    links = re.findall(r"\]\(([^)#:]+)\)", AGENTS.read_text(encoding="utf-8"))
    assert [link for link in links if not (ROOT / link).exists()] == []
