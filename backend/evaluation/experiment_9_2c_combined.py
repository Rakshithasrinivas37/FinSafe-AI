"""Prepare a local-only combined pilot; no provider execution is supported."""
import argparse
import csv
import json
import logging
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

BASE = Path('backend/data/evaluation/real_world/processed')
M = BASE / 'experiment_9_2c'
S = BASE / 'experiment_9_2c_revision/scam_shield/shortlist'
OUT = BASE / 'experiment_9_2c_classification_only'
LABELS = {'FLAGGED', 'NOT_FLAGGED', 'UNCERTAIN'}


def digest(value):
    return sha256(value.encode('utf-8')).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_index(path, key):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    result = {row[key]: row for row in rows}
    require(len(result) == len(rows), 'Duplicate identifiers')
    return result


def review_reasons(review, source):
    reasons = []
    if review['reference_label'] not in LABELS:
        reasons.append('reference_pending_or_invalid')
    if review['external_approval'] != 'APPROVED':
        reasons.append('external_not_approved')
    if source == 'mendeley':
        if not review['review_notes'].strip():
            reasons.append('review_notes_missing')
    else:
        for key, expected in [('human_verified', 'True'), ('privacy_review', 'PASS'),
                              ('provenance_review', 'VERIFIED'),
                              ('data_quality_review_required', 'False'),
                              ('local_review_required', 'False')]:
            if review[key] != expected:
                reasons.append(key + '_unresolved')
        expected_risk = {'NOT_FLAGGED': 'LOW', 'UNCERTAIN': 'UNKNOWN'}.get(review['reference_label'])
        if expected_risk and review['expected_risk_level'] != expected_risk:
            reasons.append('risk_label_mismatch')
        if not review['annotation_justification'].strip():
            reasons.append('justification_missing')
    return reasons


def collect():
    from backend.evaluation.experiment_9_2c_real_world import source_records

    mm = read_index(M / 'sample_manifest.csv', 'pilot_id')
    mr = read_index(M / 'local_review.csv', 'pilot_id')
    sm = read_index(S / 'shortlist_manifest.csv', 'shortlist_id')
    sr = read_index(S / 'shortlist_local_review.csv', 'shortlist_id')
    sa = read_index(S / 'annotation_completed.csv', 'shortlist_id')
    require(file_hash(M / 'sample_manifest.csv') == '692143e7f53f2e1bbcdf78a6e68b7ea9ac3fea9719751ed69cdd5807640430bd', 'Mendeley manifest changed')
    require(file_hash(S / 'shortlist_manifest.csv') == '4c0d1fddf45fcfc7dbdb93493defa9294dbde464dc267d350f2e8a843114ffd8', 'Scam Shield manifest changed')
    require(set(mm) == set(mr) == {f'P{i:02d}' for i in range(1, 21)}, 'Mendeley IDs changed')
    require(set(sm) == set(sr) == set(sa) == {f'SS-REVIEW-{i:03d}' for i in range(1, 31)}, 'Scam Shield IDs changed')
    records = []
    for i, original in enumerate(source_records(), 1):
        rid = f'P{i:02d}'
        row, review = mm[rid], mr[rid]
        require(all(row[k] == original[k] for k in original if k != 'message'), 'Mendeley source mismatch')
        require(review['original_message'] == original['message'], 'Mendeley original changed')
        require(row['payload_sha256'] == review['payload_sha256'], 'Mendeley approval hash changed')
        reasons = review_reasons(review, 'mendeley')
        if rid == 'P15':
            reasons.append('near_duplicate_of_P01')
        records.append((rid, 'mendeley', row['publisher_label'], original['message'], review, row['payload_sha256'], reasons))
    for rid, row in sorted(sm.items()):
        local, review = sr[rid], sa[rid]
        require(local['candidate_id'] == row['candidate_id'], 'Scam Shield candidate mismatch')
        require(digest(local['original_message']) == row['text_sha256'], 'Scam Shield original changed')
        require(local['payload_sha256'] == row['payload_sha256'], 'Scam Shield payload hash changed')
        require(local['screened_message'] == review['screened_message'], 'Scam Shield screened message changed')
        records.append((rid, 'scam_shield', local['publisher_label'], local['original_message'], review, row['payload_sha256'], review_reasons(review, 'scam_shield')))
    return records


def check_record(record, detector, screen, classify):
    rid, source, publisher, message, review, approved_hash, reasons = record
    reasons = list(reasons)
    try:
        screened, payload = screen(message)
        if not approved_hash or digest(payload) != approved_hash or screened != review['screened_message']:
            reasons.append('payload_mismatch')
    except Exception:  # noqa: BLE001
        reasons.append('screening_failure')
    result = classify(message, detector=detector, allow_external=False,
                      prompt_version='v1', approved_payload_sha256=approved_hash,
                      enable_prompt_injection_detection=False)
    require(result.attempts == 0, 'Unexpected provider attempt')
    if result.status != 'external_disabled' or result.injection_status != 'SKIPPED':
        reasons.append('offline_guardrail_not_passed')
    return {'id': rid, 'source': source, 'publisher_label': publisher,
            'reference_label': review['reference_label'], 'text_sha256': digest(message),
            'payload_sha256': approved_hash, 'offline_status': result.status,
            'injection_status': result.injection_status, 'attempts': result.attempts,
            'eligible': not reasons, 'exclusion_reasons': '|'.join(reasons)}


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    import os
    import socket

    require(os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('TRANSFORMERS_OFFLINE') == '1', 'Set offline environment variables')
    require(not out.exists(), 'Output already exists; choose a new directory')
    paths = [M / 'sample_manifest.csv', M / 'local_review.csv', S / 'shortlist_manifest.csv',
             S / 'shortlist_local_review.csv', S / 'annotation_completed.csv']
    hashes = {str(p): file_hash(p) for p in paths}
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError('Network disabled for offline evaluation')

    previous = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with patch.object(socket.socket, 'connect', deny), patch.object(socket.socket, 'connect_ex', deny), patch.object(socket.socket, 'sendto', deny), patch.object(socket, 'getaddrinfo', deny):
            from backend.app.guardrails.classification_payload_guardrail import (
                prepare_classification_payload,
            )
            from backend.app.services.financial_classification_service import (
                classify_message,
            )

            records = collect()
            detector = None
            rows = [check_record(r, detector, prepare_classification_payload, classify_message) for r in records]
    finally:
        logging.disable(previous)
    require(not attempts, 'Network attempt observed')
    require(hashes == {str(p): file_hash(p) for p in paths}, 'Inputs changed during evaluation')
    require(len(rows) == 50, 'Unexpected inventory count')
    eligible = [r for r in rows if r['eligible']]
    excluded = [r for r in rows if not r['eligible']]
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, subset in [('evaluation_manifest', rows), ('eligible_records', eligible), ('excluded_records', excluded)]:
        write_csv(out / (name + '.csv'), subset, list(rows[0]))
    summary = {'records': len(rows), 'eligible': len(eligible), 'excluded': len(excluded),
               'eligible_by_source': dict(Counter(r['source'] for r in eligible)),
               'eligible_by_reference': dict(Counter(r['reference_label'] for r in eligible)),
               'exclusion_counts': dict(Counter(reason for r in excluded for reason in r['exclusion_reasons'].split('|'))),
               'input_sha256': hashes, 'manifest_sha256': file_hash(out / 'evaluation_manifest.csv'),
               'eligible_sha256': file_hash(out / 'eligible_records.csv'),
               'external_attempts': 0, 'network_attempts': 0, 'live_approved': False,
               'production_approved': False, 'prompt_injection_detection_enabled': False}
    for name, data in [('validation_summary', summary), ('offline_verification', {'records': rows, 'external_attempts': 0, 'network_attempts': 0, 'prompt_injection_detection_enabled': False})]:
        with (out / (name + '.json')).open('x', encoding='utf-8') as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    run(parser.parse_args().output)


if __name__ == '__main__':
    main()
