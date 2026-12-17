from unittest.mock import Mock

import pytest

from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import financial_classification_service as service
from backend.evaluation import experiment_9_2c_real_world as pilot


def test_selection():
    rows = [{'record_id': f'{label}-{i}', 'publisher_label': label} for label, n in pilot.QUOTAS.items() for i in range(n * 2)]
    selected = pilot.select(rows)
    assert len(selected) == 20
    assert selected == pilot.select(list(reversed(rows)))
    assert len({r['record_id'] for r in selected}) == 20


@pytest.mark.parametrize('approval,expected', [('APPROVED', True), ('DENIED', False), ('PENDING', False)])
def test_approval(monkeypatch, approval, expected):
    monkeypatch.setattr(pilot, 'screen', lambda _: ('screened', 'hash', 'screened'))
    row = {'payload_sha256': 'hash'}
    review = {'payload_sha256': 'hash', 'screened_message': 'screened', 'original_message': 'raw', 'external_approval': approval}
    assert pilot.approved(row, review, 'raw') is expected
    review['screened_message'] = 'changed'
    assert not pilot.approved(row, review, 'raw')


def test_duplicate_ids():
    with pytest.raises(ValueError, match='Duplicate'):
        pilot.index([{'id': 'a'}, {'id': 'a'}], 'id')


def test_payload_mismatch_blocks_provider(monkeypatch):
    detector = Mock()
    detector.detect.return_value = PromptInjectionResult(status='SAFE', injection_score=0.1, threshold=0.5, reason='no_injection_detected', model_version='test', token_count=5, latency_ms=0.0)
    monkeypatch.setattr(service, 'prepare_classification_payload', lambda _: ('Hello', '{"message": "Hello"}'))
    post = Mock()
    monkeypatch.setattr(service.httpx, 'post', post)
    result = service.classify_message('Hello', detector=detector, allow_external=True, approved_payload_sha256='wrong')
    assert result.status == 'approval_mismatch'
    assert result.attempts == 0
    assert result.assessment.risk_level == 'unknown'
    post.assert_not_called()
