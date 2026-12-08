"""Import the signed H04 live runtime, using a real exclusive journal lock on Windows."""
import builtins
import json
from pathlib import Path
import os
import sys
from tempfile import mkstemp
from types import SimpleNamespace
from unittest.mock import patch

STRATEGIES = Path(__file__).resolve().parents[3]/'user_data/strategies'
if str(STRATEGIES) not in sys.path:
    sys.path.insert(0,str(STRATEGIES))


def windows_flock(fd, mode):
    import msvcrt
    if mode != 6:
        raise ValueError('The H04 paper adapter expects a nonblocking exclusive lock')
    position = os.lseek(fd,0,os.SEEK_CUR)
    try:
        os.lseek(fd,0,os.SEEK_SET)
        msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
    finally:
        os.lseek(fd,position,os.SEEK_SET)


def windows_journal(path, values):
    import ctypes
    from ctypes import wintypes
    move=ctypes.WinDLL('kernel32',use_last_error=True).MoveFileExW
    move.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.DWORD]
    move.restype=wintypes.BOOL
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=mkstemp(dir=path.parent)
    temp=Path(name)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            json.dump(values,stream,allow_nan=False,ensure_ascii=False,default=str)
            stream.flush()
            os.fsync(stream.fileno())
        replace_existing, write_through = 0x1, 0x8
        if not move(str(temp),str(path),replace_existing | write_through):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        temp.unlink(missing_ok=True)


def live_adapter():
    if os.name != 'nt':
        from h04_priority_four.adapter import H04LiveAdapter
        return H04LiveAdapter
    # The frozen module uses exactly one POSIX API. Scope its equivalent to that
    # module alone, so all other packages see their normal platform imports.
    native_import = builtins.__import__
    journal_lock = SimpleNamespace(LOCK_EX=2, LOCK_NB=4, flock=windows_flock)
    def resolve(name, globals=None, locals=None, fromlist=(), level=0):
        if name == 'fcntl' and (globals or {}).get('__name__') == 'h04_priority_four.continuation.runtime':
            return journal_lock
        return native_import(name,globals,locals,fromlist,level)
    with patch.object(builtins,'__import__',resolve):
        from h04_priority_four.adapter import H04LiveAdapter
    return H04LiveAdapter
