"""Filesystem leases, private SQLite snapshots, backups and atomic publication."""

import asyncio
import hashlib
import importlib
import os
import sqlite3
import stat
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Event
from typing import TypeVar

from myagentrun.ports.memory import MemoryStoreError

_T = TypeVar("_T")
_DATABASE_LIMIT = 8 * 1024 * 1024


def _signature(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class MemoryDatabase:
    """Serialize private database access under the same lease, including cancellation."""

    def __init__(
        self,
        database: Path,
        *,
        allowed_root: Path,
        workspace: Path,
        transaction_observer: Callable[[str], None] | None = None,
    ) -> None:
        try:
            if (
                os.name != "posix"
                or not {os.open, os.stat, os.unlink, os.link, os.rename} <= os.supports_dir_fd
                or not hasattr(os, "O_NOFOLLOW")
                or not hasattr(os, "O_DIRECTORY")
                or not hasattr(sqlite3.Connection, "serialize")
                or not hasattr(sqlite3.Connection, "deserialize")
            ):
                raise ValueError
            self._root = allowed_root.resolve(strict=True)
            self._workspace = workspace.resolve(strict=True)
            if not self._root.is_dir() or database.parent.resolve(strict=True) != self._root:
                raise ValueError
            self._database = self._root / database.name
            root_info = self._root.stat()
            self._root_identity = (root_info.st_dev, root_info.st_ino)
            self._closed = False
            self._lock = asyncio.Lock()
            self._transaction_observer = transaction_observer
            self._directory: int | None = None
            self._file_identity: tuple[int, int, int, int, int] | None = None
            self.checked_path()
        except (OSError, ValueError, RuntimeError):
            raise MemoryStoreError("memory_storage_denied") from None

    def checked_path(self) -> None:
        root_info = self._root.stat()
        if (root_info.st_dev, root_info.st_ino) != self._root_identity:
            raise MemoryStoreError("memory_storage_denied")
        if self._database.is_symlink() or self._database.resolve().is_relative_to(self._workspace):
            raise MemoryStoreError("memory_storage_denied")
        if any(parent.samefile(self._workspace) for parent in self._database.parents):
            raise MemoryStoreError("memory_storage_denied")
        if self._database.parent.resolve(strict=True) != self._root:
            raise MemoryStoreError("memory_storage_denied")
        if self._database.exists() and (
            not self._database.is_file() or self._database.stat().st_nlink != 1
        ):
            raise MemoryStoreError("memory_storage_denied")

    def _check_open(self) -> None:
        if self._closed:
            raise MemoryStoreError("memory_storage_closed")
        try:
            self.checked_path()
        except MemoryStoreError:
            raise
        except (OSError, ValueError, RuntimeError):
            raise MemoryStoreError("memory_storage_denied") from None

    def _observe(self, stage: str) -> None:
        if self._transaction_observer is not None:
            try:
                self._transaction_observer(stage)
            except Exception:
                raise MemoryStoreError("memory_transaction_failed") from None

    @contextmanager
    def _directory_lease(self, cancelled: Event) -> Iterator[None]:
        descriptor = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            info = os.fstat(descriptor)
            if (info.st_dev, info.st_ino) != self._root_identity:
                raise MemoryStoreError("memory_storage_denied")
            locking = importlib.import_module("fcntl")
            deadline = time.monotonic() + 0.1
            while True:
                try:
                    locking.flock(descriptor, locking.LOCK_EX | locking.LOCK_NB)
                    break
                except BlockingIOError:
                    if cancelled.is_set():
                        raise MemoryStoreError("memory_write_cancelled") from None
                    if time.monotonic() >= deadline:
                        raise MemoryStoreError("memory_storage_busy") from None
                    time.sleep(0.002)
            self._directory = descriptor
            self._file_identity = None
            self.checked_path()
            yield
        finally:
            self._directory = None
            self._file_identity = None
            os.close(descriptor)

    def read_database(self) -> bytes | None:
        directory = self._directory
        if directory is None:
            raise MemoryStoreError("memory_storage_denied")
        for suffix in ("-journal", "-wal", "-shm"):
            try:
                os.stat(self._database.name + suffix, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise MemoryStoreError("memory_storage_busy")
        # This fault boundary immediately precedes the anchored O_NOFOLLOW open;
        # no second pathname lookup is handed to SQLite after it.
        self._observe("before_storage_read")
        try:
            descriptor = os.open(
                self._database.name,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
        except FileNotFoundError:
            self._file_identity = None
            self.checked_path()
            return None
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
                raise MemoryStoreError("memory_storage_denied")
            if before.st_size > _DATABASE_LIMIT:
                raise MemoryStoreError("memory_storage_limit")
            data = stream.read(_DATABASE_LIMIT + 1)
            after = os.fstat(stream.fileno())
            if len(data) > _DATABASE_LIMIT:
                raise MemoryStoreError("memory_storage_limit")
            current = os.stat(self._database.name, dir_fd=directory, follow_symlinks=False)
            if _signature(before) != _signature(after) or _signature(after) != _signature(current):
                raise MemoryStoreError("memory_storage_denied")
        self._file_identity = _signature(after)
        self.checked_path()
        return data

    def connection(self) -> sqlite3.Connection:
        data = self.read_database()
        if data is None:
            raise MemoryStoreError("memory_storage_denied")
        connection = sqlite3.connect(":memory:")
        try:
            connection.execute("PRAGMA temp_store = MEMORY")
            if data:
                connection.deserialize(data)
            return connection
        except BaseException:
            connection.close()
            raise

    def _publish(self, data: bytes, *, cancelled: Event, exclusive: bool = False) -> None:
        directory = self._directory
        if directory is None:
            raise MemoryStoreError("memory_storage_denied")
        if len(data) > _DATABASE_LIMIT:
            raise MemoryStoreError("memory_storage_limit")
        self.checked_path()
        try:
            current = os.stat(self._database.name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            identity = None
        else:
            identity = _signature(current)
        if identity != self._file_identity:
            raise MemoryStoreError("memory_storage_denied")
        name = ".memory-write-" + uuid.uuid4().hex
        descriptor = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory,
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            self.checked_path()
            self._observe("before_storage_publish")
            if cancelled.is_set():
                raise MemoryStoreError("memory_write_cancelled")
            if exclusive:
                os.link(
                    name,
                    self._database.name,
                    src_dir_fd=directory,
                    dst_dir_fd=directory,
                    follow_symlinks=False,
                )
            else:
                os.replace(name, self._database.name, src_dir_fd=directory, dst_dir_fd=directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=directory)
        try:
            self.checked_path()
        except (MemoryStoreError, OSError, ValueError, RuntimeError):
            # Publication already targeted the granted physical directory. A
            # lost path binding cannot be reported as a transaction rollback.
            raise MemoryStoreError("memory_committed_notification_failed") from None

    def _guarded(self, operation: Callable[[Event], _T], cancelled: Event) -> _T:
        with self._directory_lease(cancelled):
            return operation(cancelled)

    async def run(self, operation: Callable[[Event], _T]) -> _T:
        async with self._lock:
            self._check_open()
            cancelled = Event()
            worker = asyncio.create_task(asyncio.to_thread(self._guarded, operation, cancelled))
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                cancelled.set()
                # A thread cannot be cancelled. Settle it before releasing the lock,
                # including when the caller receives repeated cancellation requests.
                while True:
                    try:
                        await asyncio.shield(worker)
                        break
                    except asyncio.CancelledError:
                        if worker.cancelled():
                            break
                        continue
                    except Exception:
                        break
                raise
            except OSError:
                raise MemoryStoreError("memory_storage_denied") from None

    def exists(self) -> bool:
        return self._database.exists()

    def commit(
        self,
        connection: sqlite3.Connection,
        cancelled: Event,
        *,
        stage: str = "before_commit",
        exclusive: bool = False,
    ) -> None:
        """Check cancellation before committing and again before atomic publication."""
        self._before_commit(cancelled, stage=stage)
        connection.commit()
        self._publish(connection.serialize(), cancelled=cancelled, exclusive=exclusive)

    def _before_commit(self, cancelled: Event, *, stage: str = "before_commit") -> None:
        self._observe(stage)
        self.checked_path()
        if cancelled.is_set():
            raise MemoryStoreError("memory_write_cancelled")

    def after_commit(self) -> None:
        if self._transaction_observer is not None:
            try:
                self._transaction_observer("after_commit")
            except Exception:
                # The transaction is already durable. The caller must reconcile
                # by scoped ID; this error must not imply that it was rolled back.
                raise MemoryStoreError("memory_committed_notification_failed") from None

    def backup(self, data: bytes) -> tuple[str, str]:
        directory = self._directory
        if directory is None:
            raise MemoryStoreError("memory_storage_denied")
        digest = hashlib.sha256(data).hexdigest()
        target = self._database.name + ".pre-history-" + digest + ".sqlite3"
        name = ".memory-write-" + uuid.uuid4().hex
        descriptor = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory
        )
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            self.checked_path()
            try:
                os.link(
                    name, target, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False
                )
            except FileExistsError:
                self._verify_backup(target, data)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(name, dir_fd=directory)
        return target, digest

    def _verify_backup(self, name: str, data: bytes) -> None:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=self._directory
        )
        with os.fdopen(descriptor, "rb") as stream:
            before = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(before.st_mode)
                or before.st_nlink != 1
                or before.st_size != len(data)
            ):
                raise MemoryStoreError("memory_backup_conflict")
            found = stream.read(_DATABASE_LIMIT + 1)
            after = os.fstat(stream.fileno())
            current = os.stat(name, dir_fd=self._directory, follow_symlinks=False)
            if (
                found != data
                or _signature(before) != _signature(after)
                or _signature(after) != _signature(current)
            ):
                raise MemoryStoreError("memory_backup_conflict")

    async def close(self) -> None:
        self._closed = True
        async with self._lock:
            pass
