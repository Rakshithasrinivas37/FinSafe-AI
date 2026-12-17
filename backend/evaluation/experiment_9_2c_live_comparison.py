"""Frozen paired pilot. Default is local preflight; live requires explicit consent."""
import argparse
import json
import logging
import math
import os
import socket
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import experiment_9_2c_combined as combined

FROZEN = {
    combined.OUT / 'evaluation_manifest.csv': '91c5530b30aed13b750047c5da6597ba9bc961b6e6d1b372b43461063fca0d0d',
    combined.OUT / 'eligible_records.csv': '2e142c26e30499bb79ca0bafe93a8d26abf6fcc1137e984e22de9dedba176d71',
    combined.M / 'sample_manifest.csv': '692143e7f53f2e1bbcdf78a6e68b7ea9ac3fea9719751ed69cdd5807640430bd',
    combined.M / 'local_review.csv': '0d68dac27ba9028790a93d9da9a621453c09699922493aeba0dfea2e367beacd',
    combined.S / 'shortlist_manifest.csv': '4c0d1fddf45fcfc7dbdb93493defa9294dbde464dc267d350f2e8a843114ffd8',
    combined.S / 'shortlist_local_review.csv': 'f196927b369451629f548cd7effaface76412587810542e5903dd2586c54d7dd',
    combined.S / 'annotation_completed.csv': 'ad17ff8d76bb1ebf3fb74b2d928389fe1a8bbbecd525fe2ea1cf06f3603e49a4',
}
OUT = Path('backend/evaluation/results/real_world/experiment_9_2c_live_comparison')
require = combined.require


def verify_hashes():
    for path, expected in FROZEN.items():
        require(combined.file_hash(path) == expected, 'Frozen file changed: ' + path.name)


def versions(index):
    return ('v1', 'v2') if index % 2 == 0 else ('v2', 'v1')


def preflight():
    verify_hashes()
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError('Network forbidden during preflight')

    with patch.object(socket.socket, 'connect', deny), patch.object(socket.socket, 'connect_ex', deny), patch.object(socket.socket, 'sendto', deny), patch.object(socket, 'getaddrinfo', deny):
        from backend.app.guardrails.classification_payload_guardrail import (
            prepare_classification_payload,
        )
        from backend.app.services.financial_classification_service import (
            classify_message,
        )
        manifest = combined.read_index(combined.OUT / 'evaluation_manifest.csv', 'id')
        eligible = combined.read_index(combined.OUT / 'eligible_records.csv', 'id')
        require(len(manifest) == 50 and len(eligible) == 34, 'Unexpected counts')
        require(eligible == {k: v for k, v in manifest.items() if v['eligible'] == 'True'}, 'Eligibility mismatch')
        records = combined.collect()
        require(len(records) == 50 and {r[0] for r in records} == set(manifest), 'Inventory mismatch')
        selected = []
        for record in records:
            rid, _source, _publisher, _message, review, _approved_hash, reasons = record
            if rid not in eligible:
                continue
            require(review.get('human_verified') == 'True', 'Human verification missing')
            require(not reasons, 'Review no longer eligible')
            row = combined.check_record(record, None, prepare_classification_payload, classify_message)
            require({k: str(v) for k, v in row.items()} == eligible[rid], 'Offline record mismatch: ' + rid)
            selected.append(record)
        require(Counter(r[1] for r in selected) == {'mendeley': 13, 'scam_shield': 21}, 'Source counts changed')
        require(Counter(r[4]['reference_label'] for r in selected) == {'FLAGGED': 5, 'NOT_FLAGGED': 27, 'UNCERTAIN': 2}, 'Reference counts changed')
    require(not attempts, 'Network attempted during preflight')
    verify_hashes()
    return selected


def prediction(record, version, classify):
    rid, source, publisher, message, review, approved_hash, _ = record
    result = classify(message, detector=None, allow_external=True,
                      prompt_version=version, approved_payload_sha256=approved_hash,
                      enable_prompt_injection_detection=False)
    require(result.injection_status == 'SKIPPED', 'Unexpected injection status')
    return {'id': rid, 'source': source, 'publisher_label': publisher,
            'reference_label': review['reference_label'],
            'expected_flagged': {'FLAGGED': True, 'NOT_FLAGGED': False, 'UNCERTAIN': None}[review['reference_label']],
            'version': version, 'status': result.status,
            'classification': result.assessment.classification, 'risk': result.assessment.risk_level,
            'indicator_categories': [i.category for i in result.assessment.indicators],
            'attempts': result.attempts, 'injection_status': result.injection_status,
            'latency_ms': result.latency_ms, 'provider_latency_ms': result.provider_latency_ms,
            'prompt_tokens': result.prompt_tokens, 'completion_tokens': result.completion_tokens,
            'failure_reason': result.failure_reason, 'finish_reason': result.finish_reason,
            'http_status': result.http_status}


def outcome(row):
    if row['status'] != 'completed':
        return 'FAILED'
    return {'suspicious': 'FLAGGED', 'likely_scam': 'FLAGGED',
            'potentially_legitimate': 'NOT_FLAGGED', 'uncertain': 'UNCERTAIN'}[row['classification']]


def compare(rows):
    from backend.evaluation.experiment_9_2_zero_shot import (
        calculate_latency_statistics,
        calculate_screening_metrics,
        calculate_token_statistics,
    )
    reports = {}
    indexed = {}
    for version in ('v1', 'v2'):
        subset = [r for r in rows if r['version'] == version]
        indexed[version] = {r['id']: r for r in subset}
        require(len(subset) == len(indexed[version]) == 34, 'Incomplete paired run')
        def metrics(group):
            latency = calculate_latency_statistics(group)
            values = sorted(r['latency_ms'] for r in group if r['status'] == 'completed')
            if values:
                latency['p99_ms'] = values[math.ceil(.99 * len(values)) - 1]
            binary = calculate_screening_metrics(group)
            cm = binary['definitive_confusion_matrix']
            binary['definitive_fnr'] = cm['fn'] / (cm['fn'] + cm['tp']) if cm['fn'] + cm['tp'] else None
            return {'screening': binary, 'status_counts': dict(Counter(r['status'] for r in group)),
                    'outcomes': dict(Counter(outcome(r) for r in group)),
                    'uncertain_reference_outcomes': dict(Counter(outcome(r) for r in group if r['expected_flagged'] is None)),
                    'completion_rate_all': sum(r['status'] == 'completed' for r in group) / len(group),
                    'latency_completed': latency, 'tokens': calculate_token_statistics(group),
                    'provider_attempts': sum(r['attempts'] for r in group)}
        reports[version] = {'overall': metrics(subset), 'by_source': {s: metrics([r for r in subset if r['source'] == s]) for s in ('mendeley', 'scam_shield')}}
    require(set(indexed['v1']) == set(indexed['v2']), 'Pair IDs differ')
    disagreements = []
    for rid, a in indexed['v1'].items():
        b = indexed['v2'][rid]
        require(a['reference_label'] == b['reference_label'], 'Pair reference differs')
        if outcome(a) != outcome(b) or a['classification'] != b['classification']:
            disagreements.append({'id': rid, 'reference': a['reference_label'], 'v1': outcome(a), 'v2': outcome(b), 'v1_classification': a['classification'], 'v2_classification': b['classification']})
    return {'versions': reports, 'disagreements': disagreements, 'production_approved': False,
            'semantic_grounding_review': 'PENDING', 'prompt_injection_detection_enabled': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--approve-external', action='store_true')
    parser.add_argument('--delay', type=float, default=20)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    require(args.live == args.approve_external, 'Live requires both --live and --approve-external')
    require(math.isfinite(args.delay) and args.delay >= 0, 'Invalid delay')
    require(os.getenv('HF_HUB_OFFLINE') == os.getenv('TRANSFORMERS_OFFLINE') == '1', 'Set model offline variables')
    require(not args.live or not args.output.exists(), 'Output already exists')
    logging.disable(logging.CRITICAL)
    records = preflight()
    from backend.app.services.financial_classification_service import (
        MODEL,
        classify_message,
    )
    from backend.app.services.llm.classification_prompts import get_prompt_sha256
    prompts = {v: get_prompt_sha256(v) for v in ('v1', 'v2')}
    print(json.dumps({'eligible': len(records), 'planned_initial_calls': 68, 'live': args.live, 'prompt_hashes': prompts, 'model': MODEL}))
    if not args.live:
        return
    from dotenv import load_dotenv
    load_dotenv()
    require(bool(os.getenv('GROQ_API_KEY')), 'Missing API key')
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    metadata = {'model': MODEL, 'prompt_hashes': prompts, 'input_hashes': {str(k): v for k, v in FROZEN.items()}, 'delay': args.delay, 'production_approved': False, 'prompt_injection_detection_enabled': False}
    (args.output / 'run_metadata.json').write_text(json.dumps(metadata, indent=2))
    rows = []
    with (args.output / 'predictions.jsonl').open('x', encoding='utf-8') as handle:
        for index, record in enumerate(records):
            for version in versions(index):
                verify_hashes()
                require(get_prompt_sha256(version) == prompts[version], 'Prompt changed')
                row = prediction(record, version, classify_message)
                handle.write(json.dumps(row, allow_nan=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
                rows.append(row)
                print(f'{len(rows)}/68 {row["id"]} {version} {row["status"]}', flush=True)
                if row['status'] in {'approval_mismatch', 'screening_failure', 'invalid_input', 'missing_api_key'} or row['http_status'] in {401, 403}:
                    raise RuntimeError('Run stopped on configuration or approval failure')
                if len(rows) < 68:
                    time.sleep(args.delay)
    verify_hashes()
    report = compare(rows)
    (args.output / 'comparative_report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
