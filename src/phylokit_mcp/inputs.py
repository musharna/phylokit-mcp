"""Tool inputs given as a file path instead of inline text.

An alignment passed inline is paid for twice: the client reads the file into
its context, then writes every residue back out as the tool call's argument.
Measured on this repo's agent benchmark (10-16 transcripts, `diagnose.py`), the
server arm wrote a median of 16,000 characters into tool calls per question,
and output tokens were 55% of its cost. A path is a few dozen characters.

The path is opened by THIS process, so it is resolved against the server's own
working directory when relative, and every refusal names that directory: a
client whose working directory differs from the server's can see why a
relative path missed and send an absolute one.

Each check below is a refusal (a ValueError, which the server surfaces with its
message), never a silent fallback:

- exactly one of the inline text and the path is given;
- the path has no NUL byte and no character the host cannot put in a file
  name, a leading `~name` names a home directory the host can find, and a
  relative path has a working directory to resolve against;
- the path names a regular file (a FIFO or device would block or never end),
  judged again on the descriptor that was opened, so a FIFO put at the name
  after the check is refused, not read;
- it is at most MAX_INPUT_BYTES, read with a bound so a file that grows after
  the size check cannot slip past it;
- it decodes as UTF-8, a leading byte order mark being the encoding's
  signature, not text;
- when roots are configured (`roots.py`), it lies inside one of them: judged
  on the name before anything is opened or stat'ed, and again on the
  descriptor that was opened.
"""

from __future__ import annotations

import codecs
import errno
import os
import stat
from collections.abc import Callable
from pathlib import Path

from .roots import ENV as ROOTS_ENV
from .roots import CannotLocateDescriptorError, configured_roots, fd_path, inside

# The largest alignment the tools accept is MAX_TAXA x MAX_SITES = 20 million
# residues (alignment.py). With headers and line breaks that fits in 32 MiB;
# anything bigger would be refused downstream anyway, after being read.
MAX_INPUT_BYTES = 32 * 1024 * 1024


# POSIX-only open flags, 0 where the platform has none: there the open either
# fails or the descriptor cannot be located, and both are refusals.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


class InputFileError(ValueError):
    """A file-path argument that cannot be used, with the reason named."""


class PathOutsideRootsError(InputFileError):
    """A path argument that leads outside every configured root."""


def _require_name_inside(
    p: Path, shown: str, param: str, roots: list[str], *, creating: bool = False
) -> None:
    """Refuse `p` unless it resolves inside the roots. Opens and stats nothing,
    so the refusal is the same whether or not the file outside exists.

    `creating`: `p` names a file to create, so the directory it is created in
    must resolve inside the roots too. That directory is what gets opened, and
    the descriptor check binds on it (`_write_new_file_inside`); judging only
    `p` let a path naming a root itself through (the root is inside, its
    directory is not), to be refused at the descriptor as if it had changed.

    The refusal names the path as given, never where it resolves: that is
    where its symlinks lead, so printing it showed a confined caller the
    target of any symlink on the host, and made the refusal for an outside
    symlink differ from the one for a name that does not exist.
    """
    if not inside(os.path.realpath(p), roots):
        names = "a file"
    elif creating and not inside(os.path.realpath(p.parent), roots):
        names = "a file in a directory"
    else:
        return
    raise PathOutsideRootsError(
        f"{param}: {shown} names {names}, which is outside the configured "
        f"roots {roots}. This server only opens files under those directories "
        f"({ROOTS_ENV} / --root)."
    )


def _require_fd_inside(
    fd: int, shown: str, param: str, roots: list[str], nothing: str
) -> str:
    """Refuse unless the file or directory BEHIND `fd` is inside the roots;
    return where it is. This is the check that binds: see roots.py."""
    try:
        real = fd_path(fd)
    except CannotLocateDescriptorError as exc:
        raise InputFileError(f"{param}: {exc}") from None
    if not inside(real, roots):
        raise PathOutsideRootsError(
            f"{param}: {shown} was opened as {real}, which is outside the "
            f"configured roots {roots}: the path changed between the check "
            f"and the open. {nothing}"
        )
    return real


def _working_directory() -> str | None:
    """This process's working directory, or None when it cannot be named
    (deleted, or a directory above it no longer searchable)."""
    try:
        return os.getcwd()
    except OSError:
        return None


def _as_path(path: str, param: str, what: str) -> tuple[Path, str]:
    """`path` as a Path with `~` expanded, and how to name it in a refusal.

    Three inputs fail inside the standard library before any errno exists, so
    the OSError clauses below never see them (fuzz issue 55): a NUL byte makes
    CPython raise its own ValueError at the system-call boundary, a lone
    surrogate that `surrogateescape` did not make has no bytes to pass there
    (UnicodeEncodeError), and `~name` for a user the host does not have makes
    `expanduser` raise RuntimeError. All are the caller's argument at fault,
    so all are refused here by name.

    The working directory is asked for only to resolve a relative path: asked
    for every path, a deleted one made every call fail, absolute paths too.
    """
    if not isinstance(path, str) or not path.strip():
        raise InputFileError(f"{param} is empty; give the path of {what}.")
    if "\x00" in path:
        raise InputFileError(
            f"{param} contains a NUL byte, which no file name can; give the path of {what}."
        )
    try:
        os.fsencode(path)
    except UnicodeEncodeError as exc:
        raise InputFileError(
            f"{param} contains {path[exc.start]!r} at character {exc.start}, which "
            f"cannot be a file name on the server's host; give the path of {what}."
        ) from None
    try:
        p = Path(path).expanduser()
    except RuntimeError:
        head = path.split("/", 1)[0]
        cwd = _working_directory()
        also = (
            ""
            if cwd is None
            else f", or one relative to the server's working directory, {cwd}"
        )
        raise InputFileError(
            f"{param}: cannot expand {head!r} in {path!r}: that home directory "
            f"cannot be determined on the server's host. Give an absolute path{also}."
        ) from None
    if p.is_absolute():
        return p, str(p)
    try:
        cwd = os.getcwd()
    except OSError as exc:  # deleted, or above it no longer searchable
        raise InputFileError(
            f"{param}: {p} is relative, but the server's working directory "
            f"cannot be determined ({exc}), so there is nothing to resolve it "
            "against; give an absolute path."
        ) from None
    return (
        p,
        f"{p} (relative paths resolve against the server's working directory, {cwd})",
    )


def _require_regular(st: os.stat_result, shown: str, param: str) -> None:
    if not stat.S_ISREG(st.st_mode):
        kind = "a directory" if stat.S_ISDIR(st.st_mode) else "not a regular file"
        raise InputFileError(f"{param}: {shown} is {kind}; give the path of a file.")


def _require_regular_and_small(st: os.stat_result, shown: str, param: str) -> None:
    _require_regular(st, shown, param)
    if st.st_size > MAX_INPUT_BYTES:
        raise InputFileError(
            f"{param}: {shown} is {st.st_size:,} bytes; the cap is "
            f"{MAX_INPUT_BYTES:,} (the largest alignment the tools accept)."
        )


def _read_inside(p: Path, shown: str, param: str, roots: list[str]) -> bytes:
    """The bytes of `p` under configured roots, at most one past the cap.

    Open first, then judge the descriptor, then look at what it is: nothing
    about the file (its kind, its size, a byte of it) is examined until the
    thing that was opened is known to be inside the roots. O_NONBLOCK so that
    opening a FIFO returns at once and is refused as not a regular file; it
    changes nothing for a regular file.
    """
    _require_name_inside(p, shown, param, roots)
    try:
        fd = os.open(p, os.O_RDONLY | _O_NONBLOCK)
    except FileNotFoundError:
        raise InputFileError(f"{param}: no such file: {shown}.") from None
    except PermissionError:
        raise InputFileError(f"{param}: permission denied: {shown}.") from None
    except OSError as exc:
        raise InputFileError(f"{param}: cannot read {shown}: {exc}.") from None
    try:
        _require_fd_inside(fd, shown, param, roots, "Nothing was read.")
        _require_regular_and_small(os.fstat(fd), shown, param)
        chunks, left = [], MAX_INPUT_BYTES + 1
        while left > 0 and (chunk := os.read(fd, min(left, 1 << 20))):
            chunks.append(chunk)
            left -= len(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise InputFileError(f"{param}: cannot read {shown}: {exc}.") from None
    finally:
        os.close(fd)


def _opener_of_regular(shown: str, param: str) -> Callable[[str, int], int]:
    """An `open` opener that refuses anything but a regular file, judged on the
    descriptor before a byte is read.

    Unrestricted reads `stat` the name before opening it, so as never to open
    a device. A FIFO renamed over the name after that look would be opened
    blocking and read as the input; O_NONBLOCK makes that open return at once,
    and the descriptor's own `fstat` refuses it.
    """

    def opener(name: str, flags: int) -> int:
        fd = os.open(name, flags | _O_NONBLOCK)
        try:
            _require_regular(os.fstat(fd), shown, param)
        except BaseException:
            os.close(fd)
            raise
        return fd

    return opener


def read_path(path: str, param: str) -> str:
    """The text of the file at `path`, or a refusal naming what is wrong."""
    p, shown = _as_path(path, param, "a file")
    roots = configured_roots()
    if roots is not None:
        data = _read_inside(p, shown, param, roots)
    else:
        try:
            st = os.stat(p)
        except FileNotFoundError:
            raise InputFileError(f"{param}: no such file: {shown}.") from None
        except PermissionError:
            raise InputFileError(f"{param}: permission denied: {shown}.") from None
        except OSError as exc:
            raise InputFileError(f"{param}: cannot stat {shown}: {exc}.") from None
        _require_regular_and_small(st, shown, param)
        try:
            with open(p, "rb", opener=_opener_of_regular(shown, param)) as fh:
                data = fh.read(MAX_INPUT_BYTES + 1)
        except OSError as exc:
            raise InputFileError(f"{param}: cannot read {shown}: {exc}.") from None
    if len(data) > MAX_INPUT_BYTES:
        raise InputFileError(
            f"{param}: {shown} grew past {MAX_INPUT_BYTES:,} bytes while being read."
        )
    # A leading byte order mark is UTF-8's signature, not text: passed on, it
    # was the first character, and a FASTA file starting with one was refused
    # as not starting with `>`. Only a leading one: inside, it is a character.
    skip = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    try:
        return data[skip:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InputFileError(
            f"{param}: {shown} is not UTF-8 text ({exc.reason} at byte {skip + exc.start})."
        ) from None


def text_or_path(
    text: str | None, path: str | None, text_name: str, path_name: str
) -> str:
    """Exactly one of an inline argument and its path form, as text."""
    if text is not None and path is not None:
        raise InputFileError(
            f"Give {text_name} or {path_name}, not both: with both there is no "
            "way to know which one you meant."
        )
    if path is not None:
        return read_path(path, path_name)
    if text is None:
        raise InputFileError(
            f"Give {text_name} (the text inline) or {path_name} (the path of a file)."
        )
    return text


def _encoded(text: str, param: str) -> bytes:
    """`text` as the UTF-8 bytes to write, refused before any file is made."""
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InputFileError(
            f"{param}: the text to write has no UTF-8 form ({exc.reason} at "
            f"character {exc.start}); nothing was written."
        ) from None


# The errnos of a `stat` that mean the directory is not there. Any other (a
# name too long, permission denied) is refused with its own reason.
_NOT_THERE = (errno.ENOENT, errno.ENOTDIR, errno.ELOOP)


def _require_parent_dir(p: Path, shown: str, param: str) -> None:
    """Refuse unless `p`'s directory exists, judged by `os.stat` and its errno.

    Not `Path.is_dir`: what it swallows depends on the Python version. 3.12
    and 3.13 answer False for the errnos above and raise the rest, which
    escaped bare; 3.14 answers False for every OSError, so a name too long
    was refused as "no such directory".
    """
    try:
        st = os.stat(p.parent)
    except OSError as exc:
        if exc.errno in _NOT_THERE:
            raise InputFileError(
                f"{param}: no such directory: {p.parent} for {shown}."
            ) from None
        raise InputFileError(f"{param}: cannot write {shown}: {exc}.") from None
    if not stat.S_ISDIR(st.st_mode):
        raise InputFileError(f"{param}: no such directory: {p.parent} for {shown}.")


def _discard(name: str | Path, made: os.stat_result | None, dir_fd: int | None) -> str:
    """Remove the file a failed write created, and say what became of it.

    By identity, not by name alone: the name may have been taken over since
    the create, and whatever holds it then is not this call's to delete.
    """
    try:
        now = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        if made is None or not os.path.samestat(now, made):
            return "The partly written file was not removed: that name may now hold another file."
        os.unlink(name, dir_fd=dir_fd)
    except OSError as exc:
        return f"Removing the partly written file failed ({exc})."
    return "Nothing was left at that path."


def _already_exists(shown: str, param: str) -> InputFileError:
    return InputFileError(
        f"{param}: {shown} already exists; give a new path (it is never overwritten)."
    )


def _create_and_write(
    name: str | Path, data: bytes, shown: str, param: str, dir_fd: int | None = None
) -> None:
    """Create `name` (relative to `dir_fd` when given), which must not exist,
    and write `data` to it whole, or refuse and leave nothing there.

    O_EXCL refuses atomically, so a path that appears between a check and the
    create is not clobbered, and it does not follow a symlink at the name. A
    write that fails part way (a full disk, a size limit) used to leave the
    partial file, and the retry was then refused as "already exists".
    """
    try:
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=dir_fd)
    except FileExistsError:
        raise _already_exists(shown, param) from None
    except OSError as exc:
        raise InputFileError(f"{param}: cannot write {shown}: {exc}.") from None
    made = None
    try:
        try:
            made = os.fstat(fd)
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
        finally:
            os.close(fd)
    except OSError as exc:
        left = _discard(name, made, dir_fd)
        raise InputFileError(f"{param}: cannot write {shown}: {exc}. {left}") from None


def check_new_file(path: str, param: str) -> None:
    """Refuse now what `write_new_file` would refuse for `path` alone.

    For a tool that does expensive work before it writes: a path outside the
    roots, in a directory that does not exist, or already taken is known from
    the path, so it is refused before that work rather than after it (MAFFT
    used to align the whole input first). This reserves nothing:
    `write_new_file` checks again and creates with O_EXCL, so a path taken
    in between is still refused, not overwritten.
    """
    p, shown = _as_path(path, param, "a new file")
    _require_creatable(p, shown, param, configured_roots())
    if os.path.lexists(p):
        raise _already_exists(shown, param)


def _require_creatable(
    p: Path, shown: str, param: str, roots: list[str] | None
) -> None:
    """The checks on a new file's path that come before anything is opened.

    One function for `check_new_file` and the write it predicts, so the two
    cannot drift: they did, when the write began judging the directory the
    file is created in (`creating=True`) and the pre-check did not, so an
    `out_path` naming a root not yet on disk passed the pre-check, MAFFT ran,
    and the write then refused it.
    """
    if roots is not None:
        _require_name_inside(p, shown, param, roots, creating=True)
    _require_parent_dir(p, shown, param)


def write_new_file(path: str, text: str, param: str) -> str:
    """Write `text` to a file that must not exist yet; return its absolute path.

    The output side of the path inputs above, for a client that cannot write a
    file itself (the field benchmark's server arm had only Read, so it retyped
    the alignment `align_sequences` returned and mis-copied a row each time).

    Never over an existing file: O_EXCL refuses atomically, so a path that
    appears between a check and the write is still not clobbered. A refusal
    leaves nothing behind: text with no UTF-8 form is refused before the file
    is made, and a write that fails part way removes it (`_create_and_write`).
    The parent directory must exist; nothing is created on the caller's behalf.
    Relative paths resolve against this process's working directory, as above.
    """
    p, shown = _as_path(path, param, "a new file")
    data = _encoded(text, param)
    roots = configured_roots()
    if roots is not None:
        return _write_new_file_inside(p, shown, data, param, roots)
    _require_creatable(p, shown, param, None)
    _create_and_write(p, data, shown, param)
    return str(p.resolve())


def _write_new_file_inside(
    p: Path, shown: str, data: bytes, param: str, roots: list[str]
) -> str:
    """`write_new_file` under configured roots.

    The file is created relative to a descriptor of its directory, and that
    descriptor is what gets checked: a directory re-pointed to somewhere
    outside the roots after the name check is the directory that was opened,
    and is refused before anything is created. O_EXCL does not follow a
    symlink at the file's own name, so the new file cannot land elsewhere.
    """
    _require_creatable(p, shown, param, roots)
    try:
        dir_fd = os.open(p.parent, os.O_RDONLY | _O_DIRECTORY)
    except OSError as exc:
        raise InputFileError(f"{param}: cannot write {shown}: {exc}.") from None
    try:
        where = _require_fd_inside(dir_fd, shown, param, roots, "Nothing was written.")
        _create_and_write(p.name, data, shown, param, dir_fd=dir_fd)
        return os.path.join(where, p.name)
    finally:
        os.close(dir_fd)
