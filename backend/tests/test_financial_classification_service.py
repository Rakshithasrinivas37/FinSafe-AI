import json
from hashlib import sha256
from unittest.mock import Mock

import httpx
import pytest

from backend.app.guardrails import classification_payload_guardrail as guard
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import financial_classification_service as service
from backend.app.services.llm import classification_prompts as prompts


@pytest.fixture
def setup(monkeypatch):
    detector = Mock()
    detector.detect.return_value = PromptInjectionResult(
        status='SAFE', injection_score=0.1, threshold=0.5,
        reason='no_injection_detected', model_version='test', token_count=5, latency_ms=0.0,
    )
    monkeypatch.setattr(guard, 'redact_message', lambda text: text)
    monkeypatch.setenv('GROQ_API_KEY', 'synthetic-key')
    post = Mock()
    monkeypatch.setattr(service.httpx, 'post', post)
    monkeypatch.setattr(service, 'execute_with_retry', lambda fn: fn())
    return detector, post


def response(evidence='Read the code back to me.'):
    content = {'classification': 'likely_scam', 'risk_level': 'high',
               'scam_types': ['credential_theft'], 'indicators': [
                   {'category': 'sensitive_information_request', 'evidence': evidence,
                    'explanation': 'Possible code solicitation.'}],
               'summary': 'Possible credential theft.',
               'recommended_actions': ['Verify independently.'],
               'limitations': ['Sender not verified.']}
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                          'message': {'content': json.dumps(content)}}],
                          'usage': {'prompt_tokens': 100, 'completion_tokens': 50}})


def test_valid(setup):
    detector, post = setup
    post.return_value = response()
    result = service.classify_message('Read the code back to me.', detector=detector, allow_external=True)
    assert result.status == 'completed'
    assert result.assessment.risk_level == 'high'
    assert result.attempts == 1 and result.prompt_tokens == 100


@pytest.mark.parametrize('message', ['', 'a' * 2001, 'Call 12345678', 'Visit example.com', 'Email a@b'])
def test_blocked_input(setup, message):
    detector, post = setup
    result = service.classify_message(message, detector=detector, allow_external=True)
    assert result.assessment.risk_level == 'unknown'
    post.assert_not_called()


def test_default_offline(setup):
    detector, post = setup
    assert service.classify_message('Hello', detector=detector).status == 'external_disabled'
    post.assert_not_called()


def test_injection(setup):
    detector, post = setup
    detector.detect.return_value = PromptInjectionResult(
        status='INJECTION', injection_score=0.9, threshold=0.5,
        reason='injection_detected', model_version='test', token_count=5, latency_ms=0.0,
    )
    assert service.classify_message('Hello', detector=detector, allow_external=True).status == 'blocked_injection'
    post.assert_not_called()


def test_fabricated_evidence(setup):
    detector, post = setup
    post.return_value = response('Invented quote')
    assert service.classify_message('Hello', detector=detector, allow_external=True).status == 'invalid_response'


def test_provider_failure(setup):
    detector, post = setup
    post.side_effect = httpx.ConnectError('failure')
    assert service.classify_message('Hello', detector=detector, allow_external=True).status == 'provider_failure'


def test_redaction_failure(setup, monkeypatch):
    detector, post = setup
    monkeypatch.setattr(guard, 'redact_message', Mock(side_effect=RuntimeError))
    assert service.classify_message('Hello', detector=detector, allow_external=True).status == 'screening_failure'
    post.assert_not_called()


@pytest.mark.parametrize(('content', 'finish_reason', 'reason'), [
    ('{', 'stop', 'invalid_json'),
    ('{}', 'stop', 'schema_validation_failed'),
    ('', 'stop', 'empty_response'),
    ('{}', 'length', 'incomplete_response'),
    ('x' * 65537, 'stop', 'response_size_exceeded'),
])
def test_response_diagnostics(setup, content, finish_reason, reason):
    detector, post = setup
    post.return_value = httpx.Response(200, json={
        'choices': [{'finish_reason': finish_reason, 'message': {'content': content}}],
        'usage': {'prompt_tokens': 100, 'completion_tokens': 50},
    })
    result = service.classify_message('Hello', detector=detector, allow_external=True)
    assert result.status == 'invalid_response'
    assert result.failure_reason == reason
    assert result.assessment.risk_level == 'unknown'
    assert result.prompt_tokens == 100
    assert result.completion_tokens == 50
    assert result.http_status == 200
    assert result.provider_latency_ms is not None


def test_evidence_diagnostics(setup):
    detector, post = setup
    post.return_value = response('Invented quote')
    result = service.classify_message('Hello', detector=detector, allow_external=True)
    assert result.failure_reason == 'ungrounded_evidence'
    assert result.prompt_tokens == 100


@pytest.mark.parametrize(('error', 'reason'), [
    (httpx.ConnectError('private'), 'provider_connection_failed'),
    (httpx.ReadTimeout('private'), 'provider_timeout'),
])
def test_provider_diagnostics(setup, error, reason):
    detector, post = setup
    post.side_effect = error
    result = service.classify_message('Hello', detector=detector, allow_external=True)
    assert result.failure_reason == reason
    assert result.assessment.risk_level == 'unknown'


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_prompt_selection(setup, version):
    detector, post = setup
    post.return_value = response()
    result = service.classify_message(
        "Read the code back to me.", detector=detector,
        allow_external=True, prompt_version=version,
    )
    assert result.status == "completed"
    body = post.call_args.kwargs["json"]
    expected = prompts.SYSTEM_PROMPT_V1 if version == "v1" else prompts.SYSTEM_PROMPT_V2
    assert body["messages"][0] == {"role": "system", "content": expected}
    assert body["model"] == service.MODEL
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 3000
    assert body["response_format"] == {"type": "json_object"}
    assert prompts.get_prompt_sha256(version) == sha256(expected.encode("utf-8")).hexdigest()


def test_default_prompt_is_v1(setup):
    detector, post = setup
    post.return_value = response()
    service.classify_message("Read the code back to me.", detector=detector, allow_external=True)
    assert post.call_args.kwargs["json"]["messages"][0]["content"] == prompts.SYSTEM_PROMPT_V1
    assert prompts.SYSTEM_PROMPT == prompts.SYSTEM_PROMPT_V1
    assert prompts.get_prompt_sha256("v1") != prompts.get_prompt_sha256("v2")


def test_invalid_prompt_version(setup):
    detector, post = setup
    with pytest.raises(ValueError, match="Unsupported prompt version"):
        service.classify_message("Hello", detector=detector, allow_external=True, prompt_version="invalid")
    detector.detect.assert_not_called()
    post.assert_not_called()


def test_v2_offline(setup):
    detector, post = setup
    result = service.classify_message("Hello", detector=detector, prompt_version="v2")
    assert result.status == "external_disabled"
    post.assert_not_called()
