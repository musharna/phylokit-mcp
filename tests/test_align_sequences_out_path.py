"""`align_sequences(out_path=...)` creates the file last.

It used to write the file and then ask MAFFT for its version, a second
subprocess that can fail (`MafftFailedError`: no answer within its timeout, or
nothing printed). The call then failed with the file already on disk, and
because `out_path` is never overwritten, the same call retried was refused as
"already exists" by the file its own failed attempt had left.
"""

from __future__ import annotations

import pytest

from phylokit_mcp import msa, server

UNALIGNED = ">a\nACGTACGTTTGA\n>b\nACGTACGTTGA\n>c\nACGAACGTTTGAC\n>d\nACGAACGTTGAC\n"


def test_a_failure_after_aligning_leaves_no_file_and_a_retry_succeeds(
    tmp_path, monkeypatch
):
    out = tmp_path / "aligned.fasta"
    real_version = msa.mafft_version

    def version_fails():
        raise msa.MafftFailedError("`mafft --version` printed nothing (exit 1).")

    monkeypatch.setattr(msa, "mafft_version", version_fails)
    with pytest.raises(msa.MafftFailedError):
        server.align_sequences(UNALIGNED, out_path=str(out))
    assert not out.exists()

    # Positive control: the same call, once MAFFT answers, writes the file.
    monkeypatch.setattr(msa, "mafft_version", real_version)
    result = server.align_sequences(UNALIGNED, out_path=str(out))
    assert result["fasta"] is None
    assert result["written_to"] == str(out.resolve())
    assert result["engine"]["version"] == real_version()
    inline = server.align_sequences(UNALIGNED)
    assert out.read_text() == inline["fasta"]
    assert {k: v for k, v in result.items() if k not in ("fasta", "written_to")} == {
        k: v for k, v in inline.items() if k not in ("fasta", "written_to")
    }
