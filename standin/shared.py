"""Things several servers must agree on. Each has a one-computer version and a cluster version with the same methods.

Leases : which call is live, so the same meeting is never answered by two servers
Cache  : short-lived results worth reusing
Limits : how many costly requests are allowed per minute
Files  : original uploads and approved minutes, encrypted before they are stored
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

log = logging.getLogger("standin.shared")
LEASE_S = 30


class LocalShared:
    def __init__(self):
        self.leases: dict[str, tuple[str, float]] = {}
        self.kv: dict[str, tuple[bytes, float]] = {}
        self.hits: dict[str, int] = {}

    async def lease(self, meeting: str, call: str) -> bool:
        """Take or renew. The same call may take it back from a server that died."""
        holder, until = self.leases.get(meeting, ("", 0))
        if holder not in ("", call) and until > time.time():
            return False
        self.leases[meeting] = (call, time.time() + LEASE_S)
        return True

    async def release(self, meeting: str, call: str) -> None:
        if self.leases.get(meeting, ("", 0))[0] == call:
            del self.leases[meeting]

    async def is_live(self, meeting: str) -> bool:
        return self.leases.get(meeting, ("", 0))[1] > time.time()

    async def live(self) -> set[str]:
        return {m for m, (_, until) in self.leases.items() if until > time.time()}

    async def get(self, key: str) -> bytes | None:
        v, until = self.kv.get(key, (None, 0))
        return v if until > time.time() else None

    async def put(self, key: str, value: bytes, ttl: int) -> None:
        if len(self.kv) > 500:
            self.kv.clear()
        self.kv[key] = (value, time.time() + ttl)

    async def allow(self, what: str, per_minute: int) -> bool:
        k = f"{what}:{int(time.time() // 60)}"
        self.hits = {a: b for a, b in self.hits.items() if a.endswith(k.rsplit(":", 1)[1])}
        self.hits[k] = self.hits.get(k, 0) + 1
        return self.hits[k] <= per_minute

    async def ok(self) -> bool:
        return True


class RedisShared:
    """If Redis is down, calls carry on: a live conversation matters more than a perfect lock or cache."""

    _TAKE = """local h = redis.call('GET', KEYS[1])
if h and h ~= ARGV[1] then return 0 end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2]) return 1"""
    _DROP = "if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end return 0"

    def __init__(self, url: str):
        import redis.asyncio as redis

        self.r = redis.from_url(url, socket_timeout=1, socket_connect_timeout=1)
        self.local = LocalShared()

    async def _try(self, name: str, op, fallback):
        try:
            return await op()
        except Exception as e:
            log.warning("redis unavailable for %s (%s), using this server's memory", name, type(e).__name__)
            return await fallback()

    async def lease(self, meeting: str, call: str) -> bool:
        async def op():
            return bool(await self.r.eval(self._TAKE, 1, f"live:{meeting}", call, LEASE_S))
        return await self._try("lease", op, lambda: self.local.lease(meeting, call))

    async def release(self, meeting: str, call: str) -> None:
        async def op():
            await self.r.eval(self._DROP, 1, f"live:{meeting}", call)
        await self._try("release", op, lambda: self.local.release(meeting, call))

    async def is_live(self, meeting: str) -> bool:
        async def op():
            return bool(await self.r.exists(f"live:{meeting}"))
        return await self._try("is_live", op, lambda: self.local.is_live(meeting))

    async def live(self) -> set[str]:
        async def op():
            return {k.decode().split(":", 1)[1] async for k in self.r.scan_iter("live:*", count=500)}
        return await self._try("live", op, self.local.live)

    async def get(self, key: str) -> bytes | None:
        return await self._try("get", lambda: self.r.get(key), lambda: self.local.get(key))

    async def put(self, key: str, value: bytes, ttl: int) -> None:
        await self._try("put", lambda: self.r.set(key, value, ex=ttl), lambda: self.local.put(key, value, ttl))

    async def allow(self, what: str, per_minute: int) -> bool:
        async def op():
            k = f"rate:{what}:{int(time.time() // 60)}"
            n = await self.r.incr(k)
            if n == 1:
                await self.r.expire(k, 90)
            return n <= per_minute
        return await self._try("allow", op, lambda: self.local.allow(what, per_minute))

    async def ok(self) -> bool:
        try:
            return bool(await self.r.ping())
        except Exception:
            return False


class Files:
    """Encrypts here, so neither the disk nor the storage service ever holds readable documents."""

    def __init__(self, key: bytes):
        self.box = Fernet(key)

    async def save(self, name: str, data: bytes) -> None:
        await asyncio.to_thread(self._put, name, self.box.encrypt(data))

    async def read(self, name: str) -> bytes:
        blob = await asyncio.to_thread(self._get, name)
        try:
            return self.box.decrypt(blob)
        except InvalidToken:
            raise ValueError("This file was stored with a different key") from None

    async def remove(self, prefix: str) -> None:
        await asyncio.to_thread(self._del, prefix)


class DiskFiles(Files):
    def __init__(self, key: bytes, root: Path):
        super().__init__(key)
        self.root = root

    def _put(self, name: str, blob: bytes) -> None:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blob)

    def _get(self, name: str) -> bytes:
        return (self.root / name).read_bytes()

    def _del(self, prefix: str) -> None:
        for p in (self.root / prefix).glob("*"):
            p.unlink()

    def check(self) -> bool:
        return True


class S3Files(Files):
    """Any S3-compatible service. Floci on this computer; a real bucket later needs only new settings."""

    BUCKET = "standin-files"

    def __init__(self, key: bytes, endpoint: str):
        super().__init__(key)
        import boto3
        from botocore.config import Config

        self.s3 = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1", config=Config(
            connect_timeout=2, read_timeout=10, retries={"max_attempts": 2}, s3={"addressing_style": "path"}))

    def _bucket(self) -> None:
        try:
            self.s3.head_bucket(Bucket=self.BUCKET)
        except self.s3.exceptions.ClientError:
            try:
                self.s3.create_bucket(Bucket=self.BUCKET)
            except (self.s3.exceptions.BucketAlreadyOwnedByYou, self.s3.exceptions.BucketAlreadyExists):
                pass  # the other server got there first

    def _put(self, name: str, blob: bytes) -> None:
        self._bucket()
        self.s3.put_object(Bucket=self.BUCKET, Key=name, Body=blob)

    def _get(self, name: str) -> bytes:
        return self.s3.get_object(Bucket=self.BUCKET, Key=name)["Body"].read()

    def _del(self, prefix: str) -> None:
        for o in self.s3.list_objects_v2(Bucket=self.BUCKET, Prefix=prefix).get("Contents", []):
            self.s3.delete_object(Bucket=self.BUCKET, Key=o["Key"])

    def check(self) -> bool:
        try:
            self._bucket()
            return True
        except Exception:
            return False
