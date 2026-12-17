import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from session_search.capture.queue import UploadQueue
from session_search.core.records import Event, SearchQuery, SessionRevision, digest
from session_search.interfaces.client import Client, RemoteError
from session_search.interfaces.server import create_app
from session_search.storage.catalog import Catalog
from session_search.storage.chunks import CHUNK_SIZE, ChunkStore
from session_search.storage.objects import ObjectStore
from session_search.storage.transfer_maintenance import expire_transfers


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / 'primary'
    with Catalog(root):
        pass
    auth = tmp_path / 'credentials'
    auth.write_text(json.dumps({'a': digest(b'one'), 'b': digest(b'two')}))
    return root, auth


def receiver(root, auth, **kwargs):
    return TestClient(create_app(root, auth, chunk_raw=True, **kwargs),
                      headers={'Authorization': 'Bearer one'})


def bridge(http, tmp_path, sent, *, interrupt=None):
    client = Client('http://127.0.0.1:1', tmp_path / 'token', standby='http://127.0.0.1:2')

    def request(endpoint, route, payload, *, method=None):
        assert endpoint == client.primary
        if isinstance(payload, bytes):
            sent.append(len(payload))
            r = http.put(route, content=payload)
        elif payload is None:
            r = http.get(route)
        else:
            r = http.post(route, json=payload)
        if r.status_code != 200:
            raise RemoteError(r.status_code)
        if interrupt and route.endswith(interrupt):
            raise RemoteError(None)
        return r.json()

    client._request = request
    return client


def stage(queue, source, content, text):
    source.write_bytes(content)
    raw = ObjectStore(queue.root).put(source, chunked=True)
    revision = SessionRevision('s', (Event(text, 'user', text),))
    queue.ingest(revision, producer='a', request_id=text,
                 raw={**raw, 'path': str(source), 'fingerprint': text})
    return {'session_id': 's', 'revision': revision.revision, 'digest': raw['digest']}


def test_queue_actual_bytes_reordered_repeated_chunks_and_producer_scope(tmp_path, setup):
    root, auth = setup
    sent = []
    source = tmp_path / 'source'
    a, b = b'a' * CHUNK_SIZE, b'b' * CHUNK_SIZE
    with receiver(root, auth) as http, UploadQueue(tmp_path / 'queue') as queue:
        client = bridge(http, tmp_path, sent)
        base = stage(queue, source, a + b + b'old', 'original')
        assert queue.flush(client)['sent'] == 1
        assert sent == [CHUNK_SIZE, CHUNK_SIZE, 3]
        with Catalog(root, readonly=True) as catalog:
            citation = catalog.search(SearchQuery('original', literal=True))['results'][0]['citation']
        sent.clear()
        key = stage(queue, source, b + a + b + b'updated', 'edited')['digest']
        request = {'base': base, 'recipe': ChunkStore(queue.root).recipe(key)}
        path = '/v1/objects/' + key
        assert http.post(path + '/plan', json=request).json()['missing'] == [3]
        other = {'Authorization': 'Bearer two'}
        assert http.post(path + '/plan', json=request, headers=other).json()['missing'] == [0, 1, 3]
        assert http.post(path + '/commit', json=request, headers=other).status_code == 503
        result = queue.flush(client)
        assert sent == [7]
        assert result['chunk_upload'] == {'raw_bytes': len(source.read_bytes()), 'bytes_sent': 7, 'chunks_sent': 1}
        assert result['queue']['pending'] == 0
        assert not list((root / 'chunk-transfers').iterdir())
        assert b''.join(ObjectStore(root).iter_bytes(key)) == source.read_bytes()
        assert b''.join(ObjectStore(root).iter_bytes(base['digest'])) == a + b + b'old'
        with Catalog(root, readonly=True) as catalog:
            expanded = catalog.context([citation])['results'][0]
            assert expanded['status'] == 'ok' and expanded['citation'] == citation
        sent.clear()
        stage(queue, source, b + a, 'shortened')
        assert queue.flush(client)['sent'] == 1
        assert sent == []


@pytest.mark.parametrize('lost_commit', [True, False])
def test_interrupted_upload_replans_only_missing(tmp_path, setup, lost_commit):
    root, auth = setup
    sent = []
    first = b'a' * CHUNK_SIZE
    with receiver(root, auth) as http, UploadQueue(tmp_path / 'queue') as queue:
        key = stage(queue, tmp_path / 'native', first + b'tail', 'first')['digest']
        failed = bridge(http, tmp_path, sent, interrupt='/commit' if lost_commit else digest(first))
        assert queue.flush(failed, now=0)['failed'] == 1
        assert queue.status()['pending'] == 1
        assert not queue.db.execute('SELECT 1 FROM raw_acknowledgements').fetchone()
        assert ObjectStore(queue.root).verify(key)
        assert ObjectStore(root).verify(key) is lost_commit
        assert queue.flush(bridge(http, tmp_path, sent), now=10)['sent'] == 1
        assert sent == [CHUNK_SIZE, 4]
        assert ObjectStore(root).verify(key)


def test_auth_capacity_expiry_integrity_and_fence(tmp_path, setup):
    root, auth = setup
    store = ChunkStore(tmp_path / 'client')
    source = tmp_path / 'native'
    source.write_bytes(b'body')
    key = store.put(source)['digest']
    payload = {'recipe': store.recipe(key), 'base': None}
    route = '/v1/objects/' + key
    target = route + '/chunks/' + key
    with receiver(root, auth, readonly=True) as replica:
        assert replica.post(route + '/plan', json=payload).status_code == 409
        assert replica.put(target, content=b'body').status_code == 409
        assert replica.post(route + '/commit', json=payload).status_code == 409
    with receiver(root, auth, max_staging_bytes=4) as http:
        assert http.put(target, content=b'body', headers={'Authorization': ''}).status_code == 401
        assert http.put(target, content=b'oops').status_code == 400
        assert http.put(target, content=b'body').status_code == 200
        assert http.put(target, content=b'body').status_code == 200
        assert http.put(route + '/chunks/' + digest(b'b'), content=b'b').status_code == 503
        partial, = (root / 'chunk-transfers').glob('*.part')
        assert http.post(route + '/plan', json=payload).json()['missing'] == []
        partial.write_bytes(b'oops')
        assert http.post(route + '/plan', json=payload).json()['missing'] == [0]
        assert http.post(route + '/commit', json=payload).status_code == 503
        assert http.put(target, content=b'body').status_code == 200
        old = time.time() - 86400 * 8
        os.utime(partial, (old, old))
        assert expire_transfers(root, older_than_days=7, apply=True)['removed_files'] == 1
        assert http.post(route + '/commit', json=payload).status_code == 503
        assert http.put(target, content=b'body').status_code == 200
        (root / 'FENCED.json').write_text('{}')
        assert http.post(route + '/commit', json=payload).status_code == 503
        assert not ObjectStore(root).verify(key)


def test_reject_forged_recipe_before_publication(tmp_path, setup):
    root, auth = setup
    key = digest(b'fake')
    member = digest(b'real')
    recipe = {'digest': key, 'size': 4, 'version': 1, 'chunk_size': CHUNK_SIZE,
              'chunks': [{'digest': member, 'size': 4}]}
    path = '/v1/objects/' + key
    with receiver(root, auth) as http:
        assert http.put(path + '/chunks/' + member, content=b'real').status_code == 200
        assert http.post(path + '/commit', json={'base': None, 'recipe': recipe}).status_code == 400
        assert not ChunkStore(root).path('recipes', key).exists()
        assert not ChunkStore(root).path('chunks', member).exists()
        for change in ({'size': True}, {'version': True}, {'chunk_size': 0},
                       {'chunks': [{'size': 4, 'digest': '../bad'}]}, {'digest': member}):
            assert http.post(path + '/plan', json={'base': None, 'recipe': recipe | change}).status_code == 400


@pytest.mark.parametrize('missing', [[True], [-1], [0, 0], [1], None])
def test_malformed_plan_never_triggers_blind_upload(tmp_path, missing):
    store = ObjectStore(tmp_path / 'queue')
    source = tmp_path / 'source'
    source.write_bytes(b'body')
    key = store.put(source, chunked=True)['digest']
    client = Client('http://127.0.0.1:1', tmp_path / 'unused')

    def request(endpoint, route, payload, *, method=None):
        if payload is None:
            return {'status': 'pending', 'offset': 0, 'chunk_protocol': 'recipe-v1'}
        assert route.endswith('/plan')
        return {'status': 'planned', 'digest': key, 'missing': missing}

    client._request = request
    with pytest.raises(RemoteError):
        client.upload_raw_store(store, key)


def test_reused_corrupt_chunk_cannot_authorize_new_revision(tmp_path, setup):
    root, auth = setup
    sent = []
    source = tmp_path / 'source'
    block = b'a' * CHUNK_SIZE
    with receiver(root, auth) as http, UploadQueue(tmp_path / 'queue') as queue:
        client = bridge(http, tmp_path, sent)
        base = stage(queue, source, block + b'old', 'original')
        assert queue.flush(client)['sent'] == 1
        key = stage(queue, source, block + b'new', 'edited')['digest']
        path = ChunkStore(root).path('chunks', digest(block))
        path.write_bytes(b'damaged')
        assert queue.flush(client, now=0)['failed'] == 1
        assert queue.status()['states'] == {'pending': 1}
        assert not ChunkStore(root).path('recipes', key).exists()
        assert queue.db.execute('SELECT digest FROM raw_acknowledgements').fetchone()[0] == base['digest']
        path.write_bytes(block)
        assert queue.flush(client, now=10)['sent'] == 1
        assert sent == [CHUNK_SIZE, 3, 3]
        assert ObjectStore(root).verify(key)


def test_legacy_primary_and_legacy_partial_remain_resumable(tmp_path, setup):
    root, auth = setup
    store = ObjectStore(tmp_path / 'client')
    source = tmp_path / 'native'
    source.write_bytes(b'example')
    key = store.put(source, chunked=True)['digest']
    sent = []
    with receiver(root, auth) as http:
        route = '/v1/objects/' + key
        assert http.put(route + '?offset=0&total=7', content=b'ex').status_code == 200
        assert 'chunk_protocol' not in http.get(route).json()
        bridge(http, tmp_path, sent).upload_raw_store(store, key)
        assert sent == [5]
        assert ObjectStore(root).verify(key)
    source.write_bytes(b'legacy')
    key = store.put(source, chunked=True)['digest']
    with TestClient(create_app(root, auth), headers={'Authorization': 'Bearer one'}) as http:
        bridge(http, tmp_path, sent).upload_raw_store(store, key)
        assert sent == [5, 6]
        assert ObjectStore(root).path(key).read_bytes() == b'legacy'
