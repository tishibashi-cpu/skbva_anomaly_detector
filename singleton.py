#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
singleton.py — 二重起動を防ぐ PID ロック（標準ライブラリのみ）

OS の flock をプロセスの生存中保持する。PID は監視画面の参照用。
ロックファイルは終了後も空のまま残す。運用中に削除しないこと。

使い方:
    import singleton
    try:
        singleton.acquire(lockpath, tag="dashboard.py")
    except singleton.AlreadyRunning as e:
        print("既に PID %d で起動中です。" % e.pid)
        sys.exit(1)
"""

import os
import atexit


class AlreadyRunning(Exception):
    def __init__(self, pid):
        super().__init__("already running (pid=%s)" % pid)
        self.pid = pid


def _alive(pid):
    """pid のプロセスが存在するか（シグナル0を送るだけ）。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True   # 存在するが権限が無い＝生きている
    except OSError:
        return False
    return True


def _cmdline(pid):
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            return f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def _holds_lock(pid, tag):
    """pid が生きていて、かつ我々のプログラム（tag）であるか。
    /proc が無い環境では cmdline 照合をスキップし、生存だけで判定する。"""
    if not _alive(pid):
        return False
    if tag and os.path.isdir("/proc"):
        cl = _cmdline(pid)
        if cl and tag not in cl:
            return False   # PID は生きているが別プログラム＝古いロックの残骸
    return True


def read_alive_pid(lockpath, tag=""):
    """ロックファイルから PID を読み、生きていて（tag指定時はcmdlineに含まれることも確認して）
    いれば pid を返す。ファイルが無い/読めない/プロセスが死んでいる/別プログラムの残骸ロックなら
    None。

    自分自身の多重起動防止（acquire/guard）とは別の用途：**他プロセスの生死とPIDを外から
    問い合わせる**ためのもの。dashboard.py が別プロセスの detector_headless.py のCPU/メモリ
    使用量を表示する際に使う（両者は親子関係の無い独立プロセスなので、psの子プロセス探索では
    見つからず、ロックファイル越しにPIDを教えてもらう必要がある）。"""
    if not os.path.isfile(lockpath):
        return None
    try:
        with open(lockpath, encoding="ascii") as f:
            pid = int(f.read().strip().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return pid if _holds_lock(pid, tag) else None


_held = {}


def acquire(lockpath, tag=""):
    import fcntl
    f = open(lockpath, "a+", encoding="ascii")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.seek(0)
        old = f.read().split()
        f.close()
        raise AlreadyRunning(int(old[0]) if old and old[0].isdigit() else -1)
    f.truncate(0)
    f.write("%d %s\n" % (os.getpid(), tag))
    f.flush()
    _held[lockpath] = f
    atexit.register(release, lockpath)
    return True


def release(lockpath):
    f = _held.pop(lockpath, None)
    if f:
        f.truncate(0)
        f.close()


def guard(lockpath, tag, label):
    """acquire のラッパー。二重起動なら親切なメッセージを出して False を返す。"""
    try:
        acquire(lockpath, tag)
        return True
    except AlreadyRunning as e:
        print("%s は既に起動中です（PID %d）。二重起動はできません。" % (label, e.pid))
        print("  本当に起動したい場合は、先に動いている方を止めるか、")
        print("  実行中は %s を削除しないでください。" % lockpath)
        return False
