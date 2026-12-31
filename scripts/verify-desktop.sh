#!/usr/bin/env bash
# Maintainer/CI check only. Never launches the input binaries.
set -euo pipefail
case "${OSTYPE-}" in
  msys*|cygwin*) python_cmd=python ;;
  *) python_cmd=python3 ;;
esac
exec "$python_cmd" - "$@" <<'PYTHON'
import hashlib
import struct
import sys
from pathlib import Path

WINDOWS = "BopNotSlop.exe"
LINUX = "BopNotSlop-Linux-x64"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_windows(data):
    require(data[:2] == b"MZ", "expected a PE file")
    offset, = struct.unpack_from("<I", data, 60)
    legacy = data[offset:offset + 4]
    machine, count, _, _, _, size, flags = struct.unpack_from("<HHIIIHH", data, offset + 4)
    require(legacy == b"PE\0\0" and machine == 0x8664 and flags & 2 and not flags & 0x2000,
            "expected an x64 PE executable")
    optional = offset + 24
    magic, subsystem = struct.unpack_from("<H66xH", data, optional)
    require(size >= 70 and magic == 0x20B and subsystem == 2,
            "expected a PE32+ Windows GUI application")
    resources = False
    for i in range(count):
        entry = optional + size + 40 * i
        name, length, start = struct.unpack_from("<8s8xII16x", data, entry)
        require(start + length <= len(data), "truncated PE section")
        if name.rstrip(b"\0") == b".rsrc" and length:
            resources = True
    require(resources, "missing .rsrc section for the Windows icon")


def check_linux(data):
    kind, machine = struct.unpack_from("<HH", data, 16)
    require(data[:7] == b"\x7fELF\x02\x01\x01" and data[7] in (0, 3)
            and machine == 62 and kind in (2, 3), "expected an x64 Linux ELF")
    address, offset = struct.unpack_from("<QQ", data, 24)
    size, count = struct.unpack_from("<HH", data, 54)
    require(size == 56 and address, "missing ELF executable entry")
    executable = False
    for i in range(count):
        typ, flags, start, base, _, length = struct.unpack_from("<IIQQQQ16x", data, offset + i * size)
        require(start + length <= len(data), "truncated ELF segment")
        if typ == 1 and flags & 1 and base <= address < base + length:
            executable = True
    require(executable, "ELF entry is outside executable segments")


def checksum(path):
    require(path.name in (WINDOWS, LINUX), "unexpected application filename")
    require(path.is_file() and not path.is_symlink(), f"expected a regular file at {path}")
    data = path.read_bytes()
    (check_windows if path.name == WINDOWS else check_linux)(data)
    return f"{hashlib.sha256(data).hexdigest()}  {path.name}"


def main(args):
    if len(args) == 1 and args[0] != "--manifest":
        line = checksum(Path(args[0]))
        sys.stdout.buffer.write((line + "\n").encode("ascii"))
    elif len(args) == 2 and args[0] == "--manifest":
        root = Path(args[1])
        lines = (root / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
        expected = [checksum(root / name) for name in (WINDOWS, LINUX)]
        require(sorted(lines) == sorted(expected), "desktop SHA256SUMS.txt mismatch")
    else:
        raise ValueError("usage: verify-desktop.sh FILE | --manifest FOLDER")


try:
    main(sys.argv[1:])
except (OSError, ValueError, struct.error) as error:
    sys.exit(f"Desktop verification failed: {error}")
PYTHON
