"""Producer-scoped raw deltas. No global chunk inventory is exposed."""

import hashlib
import logging
import sqlite3
import os
import shutil
import stat
from pathlib import Path

from session_search.core.records import digest
from session_search.storage.catalog import Catalog
from session_search.storage.chunks import CHUNK_SIZE, ChunkStore, validate_digest
from session_search.storage.fencing import writer_lease
from session_search.storage.objects import sync_directory
from session_search.storage.transfer_capacity import staging_admission
from session_search.storage.transfers import transfer_lock


class ChunkTransfer:
    def __init__(self, root: Path, producer: str, limit: int | None, scan_limit: int):
        self.root = root
        self.producer = producer
        self.directory = root / 'chunk-transfers'
        self.store = ChunkStore(root)
        self.limit = limit
        self.scan_limit = scan_limit

    def paths(self, target, key):
        validate_digest(target)
        validate_digest(key)
        if self.directory.is_symlink():
            raise OSError('invalid chunk staging directory')
        stem = digest(self.producer.encode() + target.encode()) + '-' + key
        return self.directory / (stem + '.part'), self.directory / (stem + '.lock')

    def base_chunks(self, base):
        if base is None:
            return set()
        if (not isinstance(base, dict) or set(base) != {'session_id', 'revision', 'digest'}
                or not isinstance(base['session_id'], str) or not 0 < len(base['session_id']) <= 512):
            raise ValueError('invalid raw base')
        validate_digest(base['digest'])
        validate_digest(base['revision'])
        # Require an exact prior receipt on this device. A new or restored
        # primary may lack the base, in which case all chunks are needed.
        if not (self.root / 'catalog.sqlite3').is_file():
            return set()
        try:
            with Catalog(self.root, readonly=True) as catalog:
                found = catalog.db.execute(
                    'SELECT 1 FROM raw_sources s JOIN producers p USING(session_id,revision) '
                    'WHERE s.session_id=? AND s.revision=? AND s.digest=? AND p.producer=? LIMIT 1',
                    (base['session_id'], base['revision'], base['digest'], self.producer)
                ).fetchone()
        except sqlite3.Error:
            raise OSError('base inventory unavailable') from None
        if not found or not self.store.path('recipes', base['digest']).is_file():
            return set()
        return {c['digest'] for c in self.store.recipe(base['digest'])['chunks']}

    def stage(self, target, key, content):
        if not 0 < len(content) <= CHUNK_SIZE or digest(content) != key:
            raise ValueError('invalid raw chunk')
        partial, lock = self.paths(target, key)
        with writer_lease(self.root):
            self.directory.mkdir(mode=0o700, exist_ok=True)
            sync_directory(self.root)
            with transfer_lock(partial, lock):
                if partial.exists() and self._read(partial, len(content), key) == content:
                    with partial.open('rb') as stream:
                        os.fsync(stream.fileno())
                    sync_directory(self.directory)
                    return
                # An interrupted write is only staging. Never truncate an
                # archive member or follow a link while replacing it.
                if partial.exists():
                    partial.unlink()
                with staging_admission(self.root, len(content), self.limit, self.scan_limit):
                    if shutil.disk_usage(self.root).free < len(content) + 64 * 1024 * 1024:
                        raise OSError('insufficient chunk staging capacity')
                    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, 'wb') as output:
                        output.write(content)
                        output.flush()
                        os.fsync(output.fileno())
                    sync_directory(self.directory)

    @staticmethod
    def _read(path, size, key):
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise OSError('invalid chunk staging member')
        if info.st_size != size:
            return None
        with path.open('rb') as stream:
            content = stream.read(size + 1)
        return content if digest(content) == key else None

    def plan(self, key, data):
        recipe = self._request(key, data)
        known = self.base_chunks(data['base'])
        missing = []
        seen = set()
        for index, chunk in enumerate(recipe['chunks']):
            member = chunk['digest']
            if member in seen:
                continue
            seen.add(member)
            if member in known and self.store.path('chunks', member).is_file():
                continue
            partial, _ = self.paths(key, member)
            if self._read(partial, chunk['size'], member) is None:
                missing.append(index)
        return {'version': 1, 'status': 'planned', 'digest': key, 'missing': missing}

    @staticmethod
    def _request(key, data):
        if set(data) != {'recipe', 'base'}:
            raise ValueError('invalid chunk request')
        return ChunkStore.validate_recipe(key, data['recipe'])

    def commit(self, key, data):
        recipe = self._request(key, data)
        with writer_lease(self.root):
            known = self.base_chunks(data['base'])
            staged = {}
            hasher = hashlib.sha256()
            for chunk in recipe['chunks']:
                member, size = chunk['digest'], chunk['size']
                if member in known and self.store.path('chunks', member).is_file():
                    with self.store.path('chunks', member).open('rb') as stream:
                        content = stream.read(size + 1)
                    if len(content) != size or digest(content) != member:
                        raise OSError('invalid archived chunk')
                else:
                    partial, _ = self.paths(key, member)
                    content = self._read(partial, size, member)
                    if content is None:
                        raise OSError('staged chunk unavailable; replan')
                    staged[member] = size
                hasher.update(content)
            if hasher.hexdigest() != key:
                raise ValueError('raw reconstruction mismatch')
            for member, size in staged.items():
                partial, lock = self.paths(key, member)
                with transfer_lock(partial, lock):
                    content = self._read(partial, size, member)
                    if content is None:
                        raise OSError('staged chunk unavailable; replan')
                    self.store._publish(self.store.path('chunks', member), content)
            self.store.publish_recipe(recipe)
            for member in staged:
                partial, lock = self.paths(key, member)
                with transfer_lock(partial, lock):
                    partial.unlink(missing_ok=True)
                    sync_directory(self.directory)
            logging.getLogger('uvicorn.error').info(
                'raw_delta bytes=%d staged_bytes=%d staged_chunks=%d total_chunks=%d',
                recipe['size'], sum(staged.values()), len(staged), len(recipe['chunks']))
            return {'version': 1, 'status': 'complete', 'digest': key, 'offset': recipe['size']}
