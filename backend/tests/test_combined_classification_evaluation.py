from types import SimpleNamespace

import pytest

from backend.evaluation.experiment_9_2c_combined import (
    check_record,
    digest,
    review_reasons,
)


def review():
    return {'reference_label': 'NOT_FLAGGED', 'external_approval': 'APPROVED',
            'human_verified': 'True', 'privacy_review': 'PASS', 'provenance_review': 'VERIFIED',
            'data_quality_review_required': 'False', 'local_review_required': 'False',
            'expected_risk_level': 'LOW', 'annotation_justification': 'Reviewed',
            'screened_message': 'sample'}


@pytest.mark.parametrize(('key', 'value'), [('human_verified', 'False'), ('privacy_review', 'FAIL'),
    ('provenance_review', 'UNVERIFIED'), ('data_quality_review_required', 'True'),
    ('local_review_required', 'True'), ('external_approval', 'DENIED'),
    ('reference_label', 'PENDING'), ('expected_risk_level', 'HIGH')])
def test_unresolved_review(key, value):
    assert review_reasons({**review(), key: value}, 'scam_shield')


def test_completed_review():
    assert not review_reasons(review(), 'scam_shield')


def test_mendeley_pending():
    assert review_reasons({'reference_label': 'PENDING', 'external_approval': 'PENDING', 'review_notes': ''}, 'mendeley')


@pytest.mark.parametrize(('status', 'injection', 'hash_ok', 'eligible'), [
    ('external_disabled', 'SKIPPED', True, True), ('blocked_injection', 'INJECTION', True, False),
    ('external_disabled', 'SKIPPED', False, False), ('guardrail_failure', 'UNKNOWN', True, False)])
def test_offline(status, injection, hash_ok, eligible):
    def classify(message, **kwargs):
        assert kwargs['allow_external'] is False
        assert kwargs['enable_prompt_injection_detection'] is False
        return SimpleNamespace(status=status, injection_status=injection, attempts=0)

    record = ('id', 'scam_shield', 'safe', 'original', review(), digest('payload') if hash_ok else 'wrong', [])
    result = check_record(record, None, lambda _: ('sample', 'payload'), classify)
    assert result['eligible'] is eligible
    assert 'original' not in result.values()
    assert 'sample' not in result.values()


def test_provider_attempt_rejected():
    record = ('id', 'scam_shield', 'safe', 'original', review(), digest('payload'), [])
    with pytest.raises(ValueError, match='Unexpected provider attempt'):
        check_record(record, None, lambda _: ('sample', 'payload'), lambda *a, **kw: SimpleNamespace(attempts=1))
