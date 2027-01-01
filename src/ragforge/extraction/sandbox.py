"""Takes away from the parser process what parsing a file does not need (Linux).

The process has the user id of the service. Without this, code that a crafted file manages to
run could read the secret files and the memory of the service and send them away. Afterwards it
can read the interpreter, its packages and the system libraries, and nothing else:

* Landlock: no other file, no writing, no signals to and no look into other processes.
* seccomp: no sockets of any kind, no other program, no new process (threads are possible), no
  change of limits, priorities or scheduling, neither its own nor those of the service.

Both hold for the rest of the life of the process and cannot be undone. The constants are the
kernel's (linux/landlock.h, linux/seccomp.h, linux/bpf_common.h).
"""

import ctypes
import errno
import os
import platform
import struct
import sys
from collections.abc import Iterable
from typing import NamedTuple

_LANDLOCK_CREATE, _LANDLOCK_ADD_RULE, _LANDLOCK_RESTRICT = 444, 445, 446
_EXECUTE, _READ_FILE, _READ_DIR = 1 << 0, 1 << 2, 1 << 3
# Rights by the first version that knows them: files, then truncate and device commands.
_FILE_RIGHTS = ((1, (1 << 13) - 1), (2, 1 << 13), (3, 1 << 14), (5, 1 << 15))
_TCP_RIGHTS, _SCOPES = 0b11, 0b11  # bind and connect; abstract sockets and signals
_PR_SET_NO_NEW_PRIVS, _PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 38, 22, 2
_O_PATH = 0o10000000

_CLONE_THREAD = 0x10000


class _Calls(NamedTuple):
    """Numbers of system calls on one architecture."""

    architecture: int
    denied: tuple[int, ...]
    # Allowed with certain arguments only, see _filter.
    tgkill: int
    clone: int
    clone3: int
    prlimit: int


# Denied, one line each:
# - socket, socketpair, io_uring_setup (it could open sockets without the calls above)
# - execve, execveat, ptrace, process_vm_readv, process_vm_writev
# - kill, tkill, rt_sigqueueinfo, rt_tgsigqueueinfo, pidfd_send_signal: Landlock knows signals
#   only since version 6
# - fork, vfork (not on aarch64), setpgid, setsid: the service ends the process group
# - setrlimit, setpriority, sched_setparam, sched_setscheduler, sched_setaffinity, sched_setattr,
#   ioprio_set: most of them work on every process of the same user, so on the service as well
# - migrate_pages, move_pages, pidfd_open, pidfd_getfd, process_madvise, process_mrelease
_CALLS = {
    "x86_64": _Calls(
        0xC000003E,
        (
            *(41, 53, 425),
            *(59, 322, 101, 310, 311),
            *(62, 200, 129, 297, 424),
            *(57, 58, 109, 112),
            *(160, 141, 142, 144, 203, 314, 251),
            *(256, 279, 434, 438, 440, 448),
        ),
        tgkill=234,
        clone=56,
        clone3=435,
        prlimit=302,
    ),
    "aarch64": _Calls(
        0xC00000B7,
        (
            *(198, 199, 425),
            *(221, 281, 117, 270, 271),
            *(129, 130, 138, 240, 424),
            *(154, 157),
            *(164, 140, 118, 119, 122, 274, 30),
            *(238, 239, 434, 438, 440, 448),
        ),
        tgkill=131,
        clone=220,
        clone3=435,
        prlimit=261,
    ),
}
_READABLE = (
    "/usr",
    "/lib",
    "/lib64",
    "/etc/ld.so.cache",
    "/etc/localtime",
    "/dev/null",
    "/dev/urandom",
    "/proc/self",
    "/proc/cpuinfo",
    "/proc/meminfo",
    "/sys/devices/system/cpu",
)


class SandboxUnavailableError(RuntimeError):
    """This system cannot restrict the process as described above."""


def _call(name: str, *arguments: object) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    result = int(getattr(libc, name)(*arguments))
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), name)
    return result


def _syscall(number: int, *arguments: object) -> int:
    return _call("syscall", ctypes.c_long(number), *arguments)


def landlock_version() -> int:
    """Version of Landlock in this kernel; 0 where it does not exist or is switched off."""
    if sys.platform != "linux":
        return 0
    try:
        return _syscall(_LANDLOCK_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    except OSError:
        return 0


def available() -> bool:
    return landlock_version() > 0 and platform.machine() in _CALLS


def _restrict_files(version: int, readable: Iterable[str]) -> None:
    handled = 0
    for since, rights in _FILE_RIGHTS:
        handled |= rights if version >= since else 0
    attributes = struct.pack("=Q", handled)
    if version >= 4:
        attributes += struct.pack("=Q", _TCP_RIGHTS)
    if version >= 6:
        attributes += struct.pack("=Q", _SCOPES)
    ruleset = _syscall(
        _LANDLOCK_CREATE, attributes, ctypes.c_size_t(len(attributes)), ctypes.c_uint32(0)
    )
    try:
        for path in readable:
            try:
                descriptor = os.open(path, _O_PATH)
            except OSError:
                continue  # does not exist here
            try:
                allowed = _READ_FILE | _EXECUTE
                if os.path.isdir(path):
                    allowed |= _READ_DIR
                rule = struct.pack("=Qi", allowed, descriptor)
                _syscall(
                    _LANDLOCK_ADD_RULE,
                    ctypes.c_int(ruleset),
                    ctypes.c_int(1),  # a rule for a path
                    rule,
                    ctypes.c_uint32(0),
                )
            finally:
                os.close(descriptor)
        _syscall(_LANDLOCK_RESTRICT, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    finally:
        os.close(ruleset)


def _filter(calls: _Calls, pid: int) -> bytes:
    """BPF program: end the process in a foreign ABI, refuse the denied calls, allow the rest."""

    def statement(code: int, value: int, if_true: int = 0, if_false: int = 0) -> bytes:
        return struct.pack("=HBBI", code, if_true, if_false, value)

    load, equal, at_least, any_bit, give = 0x20, 0x15, 0x35, 0x45, 0x06
    allow, kill, error = 0x7FFF0000, 0x80000000, 0x00050000
    refuse = error | errno.EPERM
    first, third, third_high = 16, 32, 36  # where the arguments of the call are
    program = [
        statement(load, 4),  # architecture
        statement(equal, calls.architecture, 1, 0),
        statement(give, kill),
        statement(load, 0),  # number of the call
        statement(at_least, 0x40000000, 0, 1),  # x32: the same calls under other numbers
        statement(give, kill),
    ]
    for number in calls.denied:
        program += [statement(equal, number, 0, 1), statement(give, refuse)]
    program += [
        # Its flags are in memory, where a filter cannot look. "Unknown" makes libc use clone.
        statement(equal, calls.clone3, 0, 1),
        statement(give, error | 38),  # ENOSYS, whose number differs on other systems
        # A thread, but no process: it would outlive this one and share no limit with it.
        statement(equal, calls.clone, 0, 4),
        statement(load, first),
        statement(any_bit, _CLONE_THREAD, 0, 1),
        statement(give, allow),
        statement(give, refuse),
        # The process may end itself, which abort() does.
        statement(equal, calls.tgkill, 0, 4),
        statement(load, first),
        statement(equal, pid, 0, 1),
        statement(give, allow),
        statement(give, refuse),
        # It may read its own limits (libc does for a new thread), but set none, nor see others'.
        statement(equal, calls.prlimit, 0, 9),
        statement(load, first),
        statement(equal, 0, 1, 0),
        statement(equal, pid, 0, 5),
        statement(load, third),
        statement(equal, 0, 0, 3),
        statement(load, third_high),
        statement(equal, 0, 0, 1),
        statement(give, allow),
        statement(give, refuse),
        statement(give, allow),
    ]
    return b"".join(program)


def _restrict_calls(machine: str) -> None:
    program = ctypes.create_string_buffer(_filter(_CALLS[machine], os.getpid()))
    # struct sock_fprog: number of instructions, padding, address
    header = struct.pack("@HP", (len(program) - 1) // 8, ctypes.addressof(program))
    _call(
        "prctl",
        ctypes.c_int(_PR_SET_SECCOMP),
        ctypes.c_ulong(_SECCOMP_MODE_FILTER),
        header,
        ctypes.c_ulong(0),
        ctypes.c_ulong(0),
    )


def restrict(import_paths: Iterable[str]) -> None:
    """Restrict this process for good. Call it while it has a single thread.

    Raises:
        SandboxUnavailableError: the system does not support it. Nothing is guaranteed then.
    """
    version = landlock_version()
    if version == 0 or platform.machine() not in _CALLS:
        raise SandboxUnavailableError("needs Linux with Landlock on x86_64 or aarch64")
    zero = ctypes.c_ulong(0)
    try:
        _call("prctl", ctypes.c_int(_PR_SET_NO_NEW_PRIVS), ctypes.c_ulong(1), zero, zero, zero)
        _restrict_files(version, (*_READABLE, sys.prefix, sys.base_prefix, *import_paths))
        _restrict_calls(platform.machine())
    except OSError as exc:
        raise SandboxUnavailableError(f"{exc.filename}: {exc.strerror}") from exc


__all__ = ["SandboxUnavailableError", "available", "landlock_version", "restrict"]
