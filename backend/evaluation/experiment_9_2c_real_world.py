"""Local, paired real-world pilot. Review files contain sensitive text; never commit."""
import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path

from backend.app.guardrails.classification_payload_guardrail import (
    prepare_classification_payload,
)
from backend.app.services.financial_classification_service import (
    MODEL,
    classify_message,
)
from backend.app.services.llm.classification_prompts import get_prompt_sha256
from backend.app.services.prompt_injection_service import PromptInjectionDetector
from backend.evaluation.experiment_9_2_zero_shot import (
    calculate_latency_statistics,
    calculate_screening_metrics,
    calculate_token_statistics,
)

BASE = Path('backend/data/evaluation/real_world/processed')
OUT = BASE / 'experiment_9_2c'
QUOTAS = {'ham': 8, 'smishing': 8, 'spam': 4}


def digest(text):
    return sha256(text.encode('utf-8')).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def index(rows, key):
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), 'Duplicate identifiers')
    return result


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    with path.open('x', encoding='utf-8') as file:
        json.dump(value, file, indent=2, allow_nan=False)


def select(rows):
    rng = random.Random(42)
    selected = []
    for label, count in QUOTAS.items():
        pool = sorted((r for r in rows if r['publisher_label'] == label), key=lambda r: r['record_id'])
        selected.extend(rng.sample(pool, count))
    rng.shuffle(selected)
    return selected


def source_records():
    full = index(read_csv(BASE / 'experiment_8_2/evaluation_manifest.csv'), 'record_id')
    live = read_csv(BASE / 'experiment_8_2/live_sample_manifest.csv')
    key = index(read_csv(BASE / 'experiment_8_3/annotation_answer_key.csv'), 'record_id')
    annotations = index(read_csv(BASE / 'experiment_8_3/validation/consolidated_annotation.csv'), 'annotation_id')
    require(len(full) == 5797 and len(live) == 50 and len(key) == len(annotations) == 300, 'Source counts changed')
    index(live, 'record_id')
    require(Counter(r['publisher_label'] for r in live) == {'ham': 20, 'smishing': 20, 'spam': 10}, 'Live quotas changed')
    records = []
    for row in select(live):
        rid = row['record_id']
        mapping = key[rid]
        require(row == full[rid] and row['live_sample'] == 'True', 'Manifest mismatch')
        for field in ('publisher_label', 'text_sha256', 'normalized_sha256', 'live_sample'):
            require(row[field] == mapping[field], 'Answer key mismatch')
        message = annotations[mapping['annotation_id']]['message']
        require(digest(message) == row['text_sha256'], 'Original message hash mismatch')
        records.append({'record_id': rid, 'publisher_label': row['publisher_label'], 'text_sha256': row['text_sha256'], 'normalized_sha256': row['normalized_sha256'], 'message': message})
    require(len({r['normalized_sha256'] for r in records}) == 20, 'Duplicate messages')
    return records


def screen(message):
    try:
        screened, payload = prepare_classification_payload(message)
    except Exception:  # noqa: BLE001
        return '', '', 'screening_failure'
    return screened, digest(payload), 'screened'


def prepare():
    records = source_records()
    OUT.mkdir(parents=True, exist_ok=False, mode=0o700)
    manifest = []
    review = []
    for i, record in enumerate(records, 1):
        pid = f'P{i:02d}'
        screened, payload_hash, status = screen(record['message'])
        manifest.append({'pilot_id': pid, **{k: v for k, v in record.items() if k != 'message'}, 'payload_sha256': payload_hash, 'screening_status': status})
        review.append({'pilot_id': pid, 'original_message': record['message'], 'screened_message': screened, 'payload_sha256': payload_hash, 'reference_label': 'PENDING', 'reference_indicators': '', 'review_notes': '', 'external_approval': 'PENDING'})
    write_csv(OUT / 'sample_manifest.csv', manifest)
    write_csv(OUT / 'local_review.csv', review)
    write_json(OUT / 'preparation_summary.json', {'records': 20, 'seed': 42, 'quotas': QUOTAS, 'manifest_sha256': sha256((OUT / 'sample_manifest.csv').read_bytes()).hexdigest(), 'external_approved': False})


def approved(row, review, message):
    screened, payload_hash, status = screen(message)
    return (status == 'screened' and bool(payload_hash)
            and payload_hash == row['payload_sha256'] == review['payload_sha256']
            and screened == review['screened_message']
            and message == review['original_message']
            and review['external_approval'] == 'APPROVED')


def load_sample():
    records = source_records()
    manifest = read_csv(OUT / 'sample_manifest.csv')
    summary = json.loads((OUT / 'preparation_summary.json').read_text())
    require(sha256((OUT / 'sample_manifest.csv').read_bytes()).hexdigest() == summary['manifest_sha256'], 'Frozen manifest changed')
    reviews = index(read_csv(OUT / 'local_review.csv'), 'pilot_id')
    require(len(manifest) == len(reviews) == 20, 'Review count mismatch')
    result = []
    for i, (row, record) in enumerate(zip(manifest, records, strict=True), 1):
        require(row['pilot_id'] == f'P{i:02d}', 'Pilot ID mismatch')
        require(all(row[k] == record[k] for k in record if k != 'message'), 'Frozen source mismatch')
        review = reviews[row['pilot_id']]
        require(review['reference_label'] in {'FLAGGED', 'NOT_FLAGGED', 'UNCERTAIN'}, 'Complete reference review first')
        require(bool(review['review_notes'].strip()), 'Review notes required')
        require(review['external_approval'] in {'APPROVED', 'DENIED'}, 'Complete privacy review first')
        result.append((row, review, record['message']))
    return result


def evaluate(mode, delay):
    sample = load_sample()
    live = mode == 'live'
    paths = [OUT / f'{v}_predictions.json' for v in ('v1', 'v2')] if live else [OUT / 'offline_verification.json']
    require(not any(p.exists() for p in paths), 'Output already exists')
    detector = PromptInjectionDetector()
    require(detector.is_ready, 'Detector unavailable')
    results = {'v1': [], 'v2': []}
    for i, (row, review, message) in enumerate(sample):
        eligible = approved(row, review, message)
        versions = ('v1', 'v2') if i % 2 == 0 else ('v2', 'v1')
        for version in versions if live else ('v1',):
            result = classify_message(message, detector=detector, allow_external=live and eligible, prompt_version=version, approved_payload_sha256=row['payload_sha256'])
            require(eligible and live or result.attempts == 0, 'Unexpected external attempt')
            prediction = {'id': row['pilot_id'], 'publisher_label': row['publisher_label'], 'reference_label': review['reference_label'], 'expected_flagged': {'FLAGGED': True, 'NOT_FLAGGED': False, 'UNCERTAIN': None}[review['reference_label']], 'eligible': eligible, 'status': result.status, 'classification': result.assessment.classification, 'risk': result.assessment.risk_level, 'injection_status': result.injection_status, 'attempts': result.attempts, 'failure_reason': result.failure_reason, 'latency_ms': result.latency_ms, 'prompt_tokens': result.prompt_tokens, 'completion_tokens': result.completion_tokens, 'indicator_categories': [x.category for x in result.assessment.indicators]}
            results[version].append(prediction)
            if live and result.attempts:
                time.sleep(delay)
    if not live:
        write_json(paths[0], {'records': results['v1'], 'external_attempts': 0, 'review_sha256': sha256((OUT / 'local_review.csv').read_bytes()).hexdigest()})
        return
    for version, path in zip(('v1', 'v2'), paths, strict=True):
        write_json(path, {'model': MODEL, 'prompt_version': version, 'prompt_sha256': get_prompt_sha256(version), 'records': results[version]})


def compare():
    reports = {}
    for version in ('v1', 'v2'):
        rows = json.loads((OUT / f'{version}_predictions.json').read_text())['records']
        require(len(index(rows, 'id')) == 20, 'Incomplete predictions')
        proxy = [{**r, 'expected_flagged': {'ham': False, 'smishing': True, 'spam': None}[r['publisher_label']]} for r in rows]
        reports[version] = {'status_counts': dict(Counter(r['status'] for r in rows)), 'completion_all': sum(r['status'] == 'completed' for r in rows) / 20, 'publisher_proxy': calculate_screening_metrics(proxy), 'reviewed_reference': calculate_screening_metrics(rows), 'latency': calculate_latency_statistics(rows), 'tokens': calculate_token_statistics(rows), 'semantic_grounding_review': 'PENDING'}
    write_json(OUT / 'comparative_report.json', {'versions': reports, 'production_approved': False})
    print(json.dumps(reports, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('prepare', 'offline', 'live', 'compare'))
    parser.add_argument('--delay', type=float, default=20)
    parser.add_argument('--approve-external', action='store_true')
    args = parser.parse_args()
    require(math.isfinite(args.delay) and args.delay >= 0, 'Invalid delay')
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'compare':
        compare()
    else:
        if args.mode == 'live':
            require(args.approve_external, 'Explicit external approval required')
            offline = json.loads((OUT / 'offline_verification.json').read_text())
            require(offline['review_sha256'] == sha256((OUT / 'local_review.csv').read_bytes()).hexdigest(), 'Review changed since offline verification')
        evaluate(args.mode, args.delay)
    print(f'{args.mode} completed locally; production approval: false')


if __name__ == '__main__':
    main()
