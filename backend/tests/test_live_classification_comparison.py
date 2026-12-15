from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.evaluation import experiment_9_2c_live_comparison as runner


def test_alternating_order():
    assert runner.versions(0) == ('v1', 'v2')
    assert runner.versions(1) == ('v2', 'v1')


@pytest.mark.parametrize(('status', 'classification', 'expected'), [
    ('completed', 'likely_scam', 'FLAGGED'),
    ('completed', 'suspicious', 'FLAGGED'),
    ('completed', 'potentially_legitimate', 'NOT_FLAGGED'),
    ('completed', 'uncertain', 'UNCERTAIN'),
    ('invalid_response', 'uncertain', 'FAILED'),
])
def test_outcome(status, classification, expected):
    assert runner.outcome({'status': status, 'classification': classification}) == expected


def test_frozen_hash_rejects_change(tmp_path, monkeypatch):
    path = tmp_path / 'input.csv'
    path.write_text('changed')
    monkeypatch.setattr(runner, 'FROZEN', {path: '0' * 64})
    with pytest.raises(ValueError, match='Frozen file changed'):
        runner.verify_hashes()


def test_prediction_uses_approved_payload_and_no_raw_text():
    result = SimpleNamespace(assessment=SimpleNamespace(classification='likely_scam', risk_level='high', indicators=[]), status='completed', injection_status='SKIPPED', attempts=1, latency_ms=1, provider_latency_ms=1, prompt_tokens=10, completion_tokens=10, failure_reason=None, finish_reason='stop', http_status=200)
    classify = Mock(return_value=result)
    record = ('P01', 'mendeley', 'smishing', 'private original', {'reference_label': 'FLAGGED'}, 'approved-hash', [])
    row = runner.prediction(record, 'v2', classify)
    classify.assert_called_once_with('private original', detector=None, allow_external=True, prompt_version='v2', approved_payload_sha256='approved-hash', enable_prompt_injection_detection=False)
    assert 'private original' not in str(row)
    assert row['expected_flagged'] is True
