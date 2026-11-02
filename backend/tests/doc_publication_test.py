"""Publication boundaries apply to payloads and actual index bytes."""
import hashlib
import base64
import importlib.util
import json
from pathlib import Path
import re

spec = importlib.util.spec_from_file_location('doc_publication', Path(__file__).resolve().parents[2] / 'tools/doc_publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)


def test_methods_and_synthetic_schema_defaults_are_public():
    assert publication.scan_file('docs/audits/example.md', b'64 optimizer updates, model SHA256 recorded.') == []
    data = json.dumps({'options': [{'name': 'caption_type', 'default': 'tags'}]}).encode()
    assert publication.scan_file('docs/reference/example.json', data) == []


def test_raw_audit_json_stays_private_even_without_images():
    assert publication.scan_file('docs/audits/data/example.json', b'{"loss": 0.1}')


def test_per_item_records_cannot_be_relabelled_as_reference_data():
    data = json.dumps({'items': [{'image_path': 'case.png', 'positive_tags': ['private_label']}]}).encode()
    assert publication.scan_file('docs/reference/example.json', data)


def test_image_and_tensor_suffixes_need_explicit_review():
    for suffix in ['png', 'webp', 'svg', 'pt', 'npy', 'safetensors']:
        assert publication.scan_file('docs/audits/example.' + suffix, b'fixture')


def test_reviewed_numerical_figure_is_bound_to_exact_bytes(monkeypatch):
    path = 'docs/audits/data/oracle.png'
    data = b'private unit-test fixture'
    monkeypatch.setitem(publication.NUMERICAL_FIGURES, path, hashlib.sha256(data).hexdigest())
    assert publication.scan_file(path, data) == []
    assert publication.scan_file(path, data + b'changed')


def test_inline_remote_or_unreviewed_local_images_are_rejected():
    for target in ['https://example.invalid/sample.png', '../private/sample.png']:
        assert publication.scan_file('docs/audits/example.md', f'![sample]({target})'.encode())
    assert publication.scan_file('docs/audits/example.md', b'![sample][private-ref]')
    assert publication.scan_file('docs/audits/example.md', b'<img src="private.png">')


def test_reviewed_numerical_image_reference_is_allowed(monkeypatch):
    monkeypatch.setitem(publication.NUMERICAL_FIGURES, 'docs/audits/data/oracle.png', 'fixture-hash')
    assert publication.scan_file('docs/audits/example.md', b'![plot](data/oracle.png)') == []


def test_architecture_tokens_are_distinct_from_image_elements():
    assert publication.scan_file('docs/guides/example.md', b'Use the `<image>` or `<img>` model token.') == []
    assert publication.scan_file('docs/audits/example.md', b'<image xlink:href="private.png"/>')


def test_embedded_payloads_do_not_bypass_filename_checks():
    data = b'data:image/png;base64,' + b'A' * 80
    assert publication.scan_file('docs/audits/example.md', data)
    data = b'data:application/octet-stream;base64,' + b'A' * 80
    assert publication.scan_file('docs/audits/example.md', data)
    assert publication.scan_file('docs/audits/example.md', b'\x00binary')


def test_api_fixture_exception_is_bound_to_reviewed_bytes(monkeypatch):
    fixture = b'F' * 77
    monkeypatch.setattr(publication, 'API_FIXTURE_SHA256', hashlib.sha256(fixture).hexdigest())
    data = b'data:image/png;base64,' + base64.b64encode(fixture)
    assert publication.scan_file('openapi.yaml', data) == []
    assert publication.scan_file('docs/audits/example.md', data)
    assert publication.scan_file('openapi.yaml', b'data:image/png;base64,' + base64.b64encode(b'G' * 77))


def test_private_identifiers_and_optional_lexicon_are_rejected():
    assert publication.scan_file('docs/audits/example.md', b'gallery 987654')
    assert publication.scan_file('docs/audits/example.md', b'Z:\\private\\fixture.png')
    terms = (re.compile('private[_ ]label', re.I),)
    assert publication.scan_file('docs/audits/example.md', b'PRIVATE_LABEL', terms)


def test_private_ascii_name_boundaries_allow_adjacent_japanese_particles():
    terms = publication.compile_private_terms([r'\bprivate_label\b'], regex=True)
    text = 'private_labelの検証'.encode()
    assert publication.scan_file('docs/audits/example.md', text, terms)


def test_private_identifiers_are_detected_next_to_japanese_text():
    for text in ['確認したitem 987654のみ', '生成gallery#987654を参照', '参照/datasets/12/items/34を照合']:
        assert publication.scan_file('docs/audits/example.md', text.encode())
    assert publication.scan_file('docs/audits/example.md', b'subitem 123 is a synthetic field') == []


def test_large_numeric_payload_needs_private_evidence_review():
    data = json.dumps({'values': [0.1] * 4097}).encode()
    assert publication.scan_file('docs/reference/example.json', data)

def test_gallery_identifiers_are_private_in_guides_and_reference_documents():
    for path in ['docs/guides/example.md', 'docs/reference/example.md']:
        assert publication.scan_file(path, b'gallery 987654')
        assert publication.scan_file(path, b'/datasets/12/items/34')
        assert publication.scan_file(path, b'Follow item 6 in the numbered procedure.') == []

