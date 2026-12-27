#!/usr/bin/env python3
"""Freeze approved audit v2, including archived dependencies; never runs models.

Creation checks existing manifests before copying. Verification checks both the
snapshot and protected data/results in the working tree. Source and planning
documents can evolve; their approved contents remain in the snapshot.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'data/factual_recall/frozen/supplement-title-audit-v2'
AUDIT = ROOT / 'data/factual_recall/supplement-title-audit-v2'
RESULT = ROOT / 'results/factual_recall/supplement-title-audit-v2'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def verify():
    release = read(RELEASE / 'release.json')
    manifest_path = RELEASE / 'snapshot-manifest.json'
    assert digest(manifest_path) == release['snapshot_manifest_sha256']
    manifest = read(manifest_path)
    for relative, expected in manifest.items():
        assert digest(RELEASE / 'snapshot' / relative) == expected, f'Snapshot changed: {relative}'
        if relative.startswith(('data/', 'results/')):
            assert digest(ROOT / relative) == expected, f'Protected original changed: {relative}'
    for prefix in release['complete_protected_trees']:
        actual = {str(p.relative_to(ROOT)) for p in (ROOT / prefix).rglob('*') if p.is_file()}
        expected = {p for p in manifest if p.startswith(prefix + '/')}
        assert actual == expected, f'Protected tree membership changed: {prefix}'
    return dict(status='verified', release_id=release['release_id'], snapshot_files=len(manifest),
                protected_workspace_files=sum(p.startswith(('data/', 'results/')) for p in manifest),
                new_model_answers=0, interventions_run=False)


def freeze():
    if (RELEASE / 'release.json').exists():
        return verify()
    paths = read(RESULT / 'artifact-manifest.json')
    # Include the artifact manifest itself and all original data/answer dependencies.
    preserved = read(AUDIT / 'preserved-original.json')
    for relative, expected in preserved.items():
        if relative in paths:
            assert paths[relative] == expected
        paths[relative] = expected
    for p in [RESULT / 'artifact-manifest.json', Path(__file__),
              ROOT / 'neuron_basis/answer_scoring.py', ROOT / 'neuron_basis/__init__.py',
              ROOT / 'pyproject.toml', ROOT / 'uv.lock']:
        paths[str(p.relative_to(ROOT))] = digest(p)
    for relative, expected in paths.items():
        assert digest(ROOT / relative) == expected, f'Cannot freeze modified input: {relative}'
    RELEASE.mkdir(parents=True, exist_ok=True)
    for relative, expected in sorted(paths.items()):
        target = RELEASE / 'snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            assert digest(target) == expected, f'Existing snapshot differs: {relative}'
        else:
            shutil.copyfile(ROOT / relative, target)
        assert digest(target) == expected
    write(RELEASE / 'snapshot-manifest.json', dict(sorted(paths.items())))
    manifest_sha = digest(RELEASE / 'snapshot-manifest.json')
    summary = read(RESULT / 'summary.json')
    write(RELEASE / 'release.json', dict(
        release_id='supplement-title-audit-v2-' + manifest_sha[:12], status='frozen_user_approved',
        frozen_at=datetime.now(timezone.utc).isoformat(), snapshot_manifest_sha256=manifest_sha,
        snapshot_files=len(paths), people=320, resolved=317, unresolved=3,
        reused_answers=640, q1_passed=summary['revised_feasibility']['q1_passed'],
        q4_passed=summary['revised_feasibility']['q4_passed'],
        balanced_per_group=summary['revised_feasibility']['balanced_per_group'],
        complete_protected_trees=[str(AUDIT.relative_to(ROOT)), str(RESULT.relative_to(ROOT))],
        source_policy='Snapshot source/docs are immutable records; live source/docs may evolve',
        future_model_screening_authorized=False, future_interventions_authorized=False))
    (RELEASE / 'README.md').write_text(
        '# 承認済み記事名監査v2の固定版\n\n'
        'ユーザーの指示に基づき、320人の修正版・結果・API応答・実行コード・関連旧データを別コピーで固定した。'
        '原本の監査・結果ファイルは上書きしない。新しい取得や集計は別バージョンで行う。\n\n'
        '`release.json`が固定時点と状態、`snapshot-manifest.json`が各ファイルのSHA256を示す。'
        '`snapshot/`以下は元プロジェクトと同じ相対パス。計画文書とコードは固定時点の内容を保存し、'
        '作業側の文書・コードは後続計画のため更新できる。\n\n'
        '検証：プロジェクト直下で`.venv/bin/python scripts/freeze_supplement_title_audit.py --verify`。'
        '固定コピー全件と、作業側の保護対象データ・結果の同一性を確認する。固定コピー内で再生成コマンドを実行しない。'
        '再現する場合はコピーを別の作業先へ展開し、その作業先で実行する。\n\n'
        '追加モデル実験・評価用書式・ニューロン抽出・介入は未承認。固定操作ではいずれも実行していない。\n')
    return verify()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify else freeze(), ensure_ascii=False, indent=2))
