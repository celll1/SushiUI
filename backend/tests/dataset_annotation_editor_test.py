"""Synthetic source editing contracts; dataset media is never decoded."""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.datasets import annotation_editor as editor
from database.models import Dataset, DatasetBase, DatasetCaption, DatasetItem


@pytest.fixture
def env(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'db.sqlite'}")
    DatasetBase.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    db = factory()
    root = tmp_path / 'dataset'; root.mkdir()
    media = root / 'sample.webp'; media.write_bytes(b'synthetic media; never decode')
    dataset = Dataset(name='Synthetic', path=str(root), tag_statistics={'old': {'count': 1, 'category': 'General'}})
    db.add(dataset); db.flush()
    item = DatasetItem(dataset_id=dataset.id, base_name='sample', image_path=str(media))
    db.add(item); db.flush()
    caption = DatasetCaption(item_id=item.id, caption_type='tags', content='old',
        source_field='nested.tags', is_tags_format=True, tag_data='[{"tag":"old","category":"General"}]')
    extra = DatasetCaption(item_id=item.id, caption_type='text', source_field='text', content='Old caption')
    db.add_all([caption, extra]); db.commit()
    media.with_suffix('.json').write_text(json.dumps({'nested': {'tags': 'old'}, 'text': 'Old caption', 'id': 17}), encoding='utf-8')
    media.with_suffix('.txt').write_text('old', encoding='utf-8')
    yield db, dataset, item, caption, media, factory
    db.close(); engine.dispose()


def opened(env):
    db, dataset, item, *_ = env
    return editor.get_annotations(db, dataset.id, item.id)


def save(env, state, content, format='txt'):
    return editor.save_annotations(env[0], env[1].id, env[2].id, revision=state['revision'],
        format=format, content=content, resolve_categories=lambda tags: {t: 'General' for t in tags})


def test_exact_source_identity_resolves_without_guessing(env):
    db, dataset, item, _, media, _ = env
    found = editor.source_item(db, dataset.id, dataset.unique_id, str(media))
    assert found['item_id'] == item.id and found['json_path'] == str(media.with_suffix('.json'))
    with pytest.raises(editor.AnnotationConflict):
        editor.source_item(db, dataset.id, 'replaced-id', str(media))
    with pytest.raises(LookupError):
        editor.source_item(db, dataset.id, dataset.unique_id, str(media.with_name('different.webp')))


def test_txt_save_updates_both_files_db_metadata_statistics_and_revision(env):
    old = opened(env); revision = env[1].revision
    result = save(env, old, 'old, corrected')
    data = json.loads(env[4].with_suffix('.json').read_text(encoding='utf-8'))
    assert data == {'nested': {'tags': 'old, corrected'}, 'text': 'Old caption', 'id': 17}
    assert env[4].with_suffix('.txt').read_text() == env[3].content == result['tags'] == 'old, corrected'
    assert json.loads(env[3].tag_data)[1] == {'tag': 'corrected', 'category': 'General'}
    assert env[1].tag_statistics['corrected']['count'] == 1 and env[1].revision > revision
    assert result['revision'] != old['revision']
    assert result['revision'] == opened(env)['revision']


def test_json_save_preserves_other_metadata_and_updates_indexed_caption(env):
    state = opened(env); data = json.loads(state['json']['content'])
    data['nested']['tags'] = 'new'; data['text'] = 'Corrected caption'; data['unindexed'] = [1, 2]
    result = save(env, state, json.dumps(data), 'json')
    assert result['txt']['content'] == env[3].content == 'new'
    extra = env[0].query(DatasetCaption).filter(DatasetCaption.caption_type == 'text').one()
    assert extra.content == 'Corrected caption'
    assert json.loads(result['json']['content'])['unindexed'] == [1, 2]


def test_tag_edit_does_not_replace_an_unrelated_newer_db_caption(env):
    extra = env[0].query(DatasetCaption).filter(DatasetCaption.caption_type == 'text').one()
    extra.content = 'Newer DB-only caption'; env[0].commit()
    save(env, opened(env), 'new tags')
    assert extra.content == 'Newer DB-only caption'


def test_revision_includes_exact_file_bytes_and_size_limits(env):
    state = opened(env)
    path = env[4].with_suffix('.txt'); path.write_bytes(b'\xef\xbb\xbfold')
    assert opened(env)['txt']['content'] == state['txt']['content']
    with pytest.raises(editor.AnnotationConflict): save(env, state, 'new')
    state = opened(env)
    with pytest.raises(ValueError, match='1 MiB'): save(env, state, 'a' * (editor.MAX_BYTES + 1))
    path.write_bytes(b'a' * (editor.MAX_BYTES + 1))
    with pytest.raises(ValueError, match='1 MiB'): opened(env)


def test_nested_tag_field_cannot_replace_other_metadata(env):
    env[4].with_suffix('.json').write_text('{"nested":17,"text":"Old caption"}', encoding='utf-8')
    state = opened(env)
    with pytest.raises(ValueError, match='metadata'): save(env, state, 'new')
    assert opened(env) == state


@pytest.mark.parametrize('changed', ['txt', 'json', 'db', 'path'])
def test_stale_editor_cannot_overwrite_external_or_index_changes(env, changed):
    state = opened(env)
    if changed in {'txt', 'json'}:
        env[4].with_suffix('.' + changed).write_text('external change', encoding='utf-8')
    elif changed == 'db':
        env[3].content = 'external change'; env[0].commit()
    else:
        moved = env[4].with_name('renamed.webp'); moved.write_bytes(b'synthetic')
        env[2].image_path = str(moved); env[0].commit()
    with pytest.raises(editor.AnnotationConflict, match='changed'):
        save(env, state, 'must not save')
    assert env[3].content != 'must not save'


@pytest.mark.parametrize('payload', ['{', '[]', '{"nested":{"tags":[]}}', '{"nested":{"tags":"a","tags":"b"}}', '{"nested":{"tags":"a"},"bad":NaN}', '{"nested":{"tags":"a"}}'])
def test_invalid_json_and_deleted_indexed_fields_leave_all_stores_unchanged(env, payload):
    state = opened(env)
    with pytest.raises(ValueError):
        save(env, state, payload, 'json')
    assert not env[0].in_transaction()
    assert opened(env) == state


@pytest.mark.parametrize('failure', ['second-file', 'db-commit'])
def test_failure_restores_both_sidecars_and_rolls_back_db(env, monkeypatch, failure):
    state = opened(env)
    if failure == 'second-file':
        write = editor._atomic_write
        def fail_txt(path, payload):
            if path.suffix == '.txt': raise OSError('synthetic disk error')
            return write(path, payload)
        monkeypatch.setattr(editor, '_atomic_write', fail_txt)
    else:
        def failed_commit(): raise OSError('synthetic commit failure')
        monkeypatch.setattr(env[0], 'commit', failed_commit)
    with pytest.raises(OSError): save(env, state, 'must roll back')
    assert opened(env) == state
    assert env[3].content == 'old'


def test_missing_sidecars_are_created_from_index_and_removed_on_failed_save(env, monkeypatch):
    for suffix in ('.json', '.txt'): env[4].with_suffix(suffix).unlink()
    state = opened(env)
    assert not state['json']['exists'] and not state['txt']['exists']
    def failed_commit(): raise OSError('synthetic failure')
    with monkeypatch.context() as patch:
        patch.setattr(env[0], 'commit', failed_commit)
        with pytest.raises(OSError): save(env, state, 'new')
    assert not env[4].with_suffix('.json').exists() and not env[4].with_suffix('.txt').exists()
    result = save(env, opened(env), 'new')
    assert result['json']['exists'] and result['txt']['exists']


def test_broken_json_can_be_repaired_but_txt_cannot_silently_replace_it(env):
    env[4].with_suffix('.json').write_text('{broken', encoding='utf-8')
    state = opened(env)
    assert state['json']['content'] == '{broken'
    with pytest.raises(ValueError, match='Repair'): save(env, state, 'new')
    result = save(env, state, '{"nested":{"tags":"repaired"}}', 'json')
    assert result['tags'] == result['txt']['content'] == 'repaired'


def test_outside_dataset_source_and_ambiguous_tags_are_rejected(env):
    env[2].image_path = str(env[4].parent.parent / 'outside.webp'); env[0].commit()
    with pytest.raises(editor.AnnotationConflict, match='inside'): opened(env)
    env[2].image_path = str(env[4])
    env[0].add(DatasetCaption(item_id=env[2].id, caption_type='tags', content='second'))
    env[0].commit()
    with pytest.raises(editor.AnnotationConflict, match='Multiple'): opened(env)


def test_two_concurrent_saves_accept_exactly_one_revision(env):
    state = opened(env); dataset_id, item_id = env[1].id, env[2].id
    def attempt(text):
        with env[-1]() as db:
            try:
                editor.save_annotations(db, dataset_id, item_id, revision=state['revision'],
                    format='txt', content=text, resolve_categories=lambda _: {})
                return 'saved'
            except editor.AnnotationConflict:
                return 'conflict'
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, ['first', 'second'])) == ['conflict', 'saved']
    env[0].expire_all()
    current = opened(env)
    assert current['tags'] == current['txt']['content'] == json.loads(current['json']['content'])['nested']['tags']


def test_new_tags_caption_is_created_without_reclassifying_other_fields(env):
    env[0].delete(env[3]); env[0].commit()
    result = save(env, opened(env), 'new')
    tags = env[0].query(DatasetCaption).filter(DatasetCaption.item_id == env[2].id, DatasetCaption.caption_type == 'tags').one()
    assert tags.content == result['tags'] == 'new' and tags.source_field == result['tag_field']


def test_real_routes_validate_identity_conflict_and_sync(env):
    import httpx
    from fastapi import FastAPI
    from api import routes
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_datasets_db] = lambda: env[0]
    base = f'/datasets/{env[1].id}'
    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            source = await client.get(base + '/source-item', params={'dataset_unique_id': env[1].unique_id, 'image_path': str(env[4])})
            assert source.status_code == 200 and source.json()['item_id'] == env[2].id
            url = base + f'/items/{env[2].id}/annotations'
            state = (await client.get(url)).json()
            payload = {'revision': state['revision'], 'format': 'txt', 'content': 'corrected'}
            response = await client.put(url, json=payload)
            assert response.status_code == 200 and response.json()['tags'] == 'corrected'
            assert response.headers['cache-control'] == 'no-store'
            assert (await client.put(url, json=payload)).status_code == 409
            assert (await client.put(url, json={**payload, 'format': 'invalid'})).status_code == 422
            assert (await client.get(base + '/items/99999/annotations')).status_code == 404
    asyncio.run(check())
