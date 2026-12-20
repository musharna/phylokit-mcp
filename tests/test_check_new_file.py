"""`check_new_file` refuses, before MAFFT runs, what `write_new_file` refuses.

`align_sequences` calls `check_new_file` on `out_path` so that a path known to
be unusable is refused before the alignment, not after it. #214 made the
write judge the directory a new file is created in (`creating=True`), so an
`out_path` naming a root itself is refused by name; the pre-check kept the
old judgement. For a root not yet on disk the pre-check then passed it, MAFFT
ran, and only the write refused. For a root that exists, the pre-check refused
it for another reason ("already exists") than the write does.

MAFFT is not run here: `msa._run`, the one place it is started, is replaced by
a recorder that echoes the input back as its own alignment, so the test can
count the runs and needs no MAFFT installed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from phylokit_mcp import msa, roots, server
from phylokit_mcp.inputs import InputFileError, check_new_file, write_new_file

UNALIGNED = ">a\nACGTACGTTTGA\n>b\nACGTACGTTTGC\n>c\nACGAACGTTTGA\n>d\nACGAACGTTTGC\n"


@pytest.fixture
def mafft_runs(monkeypatch) -> list[list[str]]:
    """Every command MAFFT is started with, from a stand-in that answers
    `--version` and returns its input file unchanged as the alignment."""
    runs: list[list[str]] = []

    def fake_run(cmd, timeout, cwd=None, env=None):
        runs.append(cmd)
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, "", "v7.999 (fake)\n")
        return subprocess.CompletedProcess(cmd, 0, Path(cmd[-1]).read_text(), "")

    monkeypatch.setattr(msa, "find_mafft", lambda: "/fake/bin/mafft")
    monkeypatch.setattr(msa, "_run", fake_run)
    return runs


@pytest.fixture
def root(tmp_path, monkeypatch) -> Path:
    """An existing directory as one root, and a missing one as another."""
    monkeypatch.delenv(roots.ENV, raising=False)
    monkeypatch.setattr(roots, "_roots", None)
    real = Path(tmp_path).resolve() / "root"
    real.mkdir()
    roots.set_roots([str(real), str(real.parent / "not-yet")])
    return real


def _refusal(call, *args, **kwargs) -> str:
    with pytest.raises(InputFileError) as exc:
        call(*args, **kwargs)
    return str(exc.value)


def test_an_out_path_naming_a_root_is_refused_before_mafft_as_the_write_refuses_it(
    root, mafft_runs
):
    missing = root.parent / "not-yet"
    for path in (str(missing), str(root), f"{root}/."):
        by_write = _refusal(write_new_file, path, ">a\nAC\n", "out_path")
        assert "names a file in a directory, which is outside" in by_write, by_write
        assert _refusal(check_new_file, path, "out_path") == by_write
        assert _refusal(server.align_sequences, UNALIGNED, out_path=path) == by_write
        assert mafft_runs == [], (path, mafft_runs)
    assert not missing.exists()
    assert sorted(p.name for p in root.parent.iterdir()) == ["root"]
    assert list(root.iterdir()) == []

    # Positive control: a new file inside the root passes the pre-check, and
    # the same call aligns (MAFFT runs) and writes it.
    new = root / "aligned.fasta"
    check_new_file(str(new), "out_path")
    result = server.align_sequences(UNALIGNED, out_path=str(new))
    assert result["written_to"] == str(new)
    assert result["fasta"] is None
    assert new.read_text() == UNALIGNED
    assert len(mafft_runs) == 2
    assert mafft_runs[0][-1].endswith("input.fasta")
    assert mafft_runs[1][1:] == ["--version"]
