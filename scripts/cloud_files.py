"""Windows 클라우드 파일(Synology Drive 'On-demand' 동기화 폴더) 도우미.

동기화 폴더에 넣은 파일은 NAS로 올라간 뒤에도 PC에 사본이 남는다. Synology Drive는 탐색기의
'공간 확보' 표시(attrib +U)만으로는 사본을 비우지 않아(2026-11-19 확인) dehydrate()로 직접 비운다.
비운 파일은 탐색기에 그대로 보이고, 열면 NAS에서 다시 받는다.

안전장치 두 겹:
  1) OS: 동기화가 끝나지 않은 파일은 CfDehydratePlaceholder가 거부한다.
  2) uploaded_size(): Synology Drive 기록(event-db)에 서버 쪽 크기가 남아 있는지 따로 확인한다.
"""
import ctypes
import os
import sqlite3
from ctypes import wintypes
from pathlib import Path

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_cld = ctypes.WinDLL("cldapi")
_k32.CreateFileW.restype = wintypes.HANDLE
_k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                             wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
_k32.GetCompressedFileSizeW.restype = wintypes.DWORD
_k32.GetCompressedFileSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
_cld.CfDehydratePlaceholder.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_longlong,
                                        ctypes.c_int, wintypes.LPVOID]
_INVALID = wintypes.HANDLE(-1).value
_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
_FLAGS = 0x02000000 | 0x00200000      # BACKUP_SEMANTICS | OPEN_REPARSE_POINT(열 때 내려받기 유발 안 함)
_READ_ATTR = 0x80
_GENERIC_WRITE = 0x40000000

SYNO_DATA = Path.home() / "AppData" / "Local" / "SynologyDrive" / "data"


class _BasicInfo(ctypes.Structure):
    # FileIdentity는 동기화 엔진이 정하는 가변 길이(최대 4KB, CF_PLACEHOLDER_MAX_FILE_IDENTITY_LENGTH).
    # 256바이트로 잡았다가 큰 파일에서 ERROR_MORE_DATA(0x800700EA)로 상태를 못 읽은 적이 있다(2026-11-19).
    _fields_ = [("PinState", ctypes.c_int), ("InSyncState", ctypes.c_int),
                ("FileId", ctypes.c_longlong), ("SyncRootFileId", ctypes.c_longlong),
                ("FileIdentityLength", wintypes.ULONG), ("FileIdentity", ctypes.c_byte * 4096)]


def _open(path, access):
    h = _k32.CreateFileW(str(path), access, _SHARE_ALL, None, _OPEN_EXISTING, _FLAGS, None)
    if h == _INVALID:
        raise OSError(ctypes.get_last_error(), f"파일을 열 수 없음: {path}")
    return wintypes.HANDLE(h)


def on_disk_bytes(path):
    """PC 디스크에 실제로 차지하는 크기(비운 파일은 0)."""
    hi = wintypes.DWORD()
    lo = _k32.GetCompressedFileSizeW(str(path), ctypes.byref(hi))
    return (hi.value << 32) + lo


def in_sync(path):
    """동기화 엔진이 '동기화 완료'로 표시했는지. 아직 일반 파일(플레이스홀더 전환 전)이면 False."""
    h = _open(path, _READ_ATTR)
    try:
        info, ret = _BasicInfo(), wintypes.ULONG()
        hr = _cld.CfGetPlaceholderInfo(h, 0, ctypes.byref(info), ctypes.sizeof(info), ctypes.byref(ret))
    finally:
        _k32.CloseHandle(h)
    return hr == 0 and info.InSyncState == 1


def dehydrate(path):
    """동기화 완료된 파일의 PC 사본을 비운다. 성공하면 True."""
    h = _open(path, _GENERIC_WRITE | _READ_ATTR)
    try:
        hr = _cld.CfDehydratePlaceholder(h, 0, -1, 0, None) & 0xFFFFFFFF
    finally:
        _k32.CloseHandle(h)
    return hr == 0 and on_disk_bytes(path) == 0


def _session_for(path):
    """path가 속한 Synology Drive 동기화 세션의 (event-db 경로, 동기화 루트)."""
    con = sqlite3.connect(f"file:{SYNO_DATA / 'db' / 'sys.sqlite'}?mode=ro", uri=True)
    try:
        rows = con.execute("select id, sync_folder from session_table").fetchall()
    finally:
        con.close()
    # resolve()는 쓰지 않는다: 동기화 루트가 클라우드 재분석 지점이라 경로 해석이 달라질 수 있다.
    p = os.path.abspath(path).lower()
    for sid, folder in rows:
        root = os.path.abspath(folder).rstrip("\\").lower()
        if p.startswith(root + "\\"):
            return SYNO_DATA / "session" / str(sid) / "db" / "event-db.sqlite", os.path.abspath(folder)
    return None, None


def uploaded_size(path):
    """Synology Drive 기록에 남은 서버 쪽 파일 크기. 기록이 없으면 None."""
    db, root = _session_for(path)
    if db is None or not db.exists():
        return None
    rel = "/" + os.path.relpath(os.path.abspath(path), root).replace("\\", "/")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    try:
        row = con.execute("select fileSize from event_table where path = ? and isExist = 1 "
                          "order by syncID desc limit 1", (rel,)).fetchone()
    finally:
        con.close()
    return row[0] if row else None
