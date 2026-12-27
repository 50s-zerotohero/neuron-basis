#!/usr/bin/env python3
"""Archive the completed factual-recall study; uses only the standard library.

No model, GPU, network, data collection, scoring or statistical analysis is run.
Existing release contents are never replaced. --verify performs read-only checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT/'data/factual_recall/frozen/factual-recall-research-v1'
REPORT = 'docs/factual-recall-research-report-v1.md'
FINAL = ROOT/'results/factual_recall/exploratory-intervention-v5'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def source_files():
    paths=set()
    for folder in ('data/factual_recall', 'results/factual_recall', 'docs',
                   'experiments', 'scripts', 'neuron_basis', 'tests'):
        for p in (ROOT/folder).rglob('*'):
            if p.is_relative_to(RELEASE) or '__pycache__' in p.parts:
                continue
            if p.is_symlink():
                raise ValueError(f'Symlink requires explicit archival policy: {p}')
            if p.is_file():
                paths.add(p)
    for name in ('README.md','pyproject.toml','uv.lock','data/README.md','data/JLENS.md'):
        paths.add(ROOT/name)
    return sorted(paths)


def protected_trees():
    trees=[]
    for name in ('data/factual_recall','results/factual_recall'):
        for p in (ROOT/name).iterdir():
            if p.is_dir():
                if p.name=='frozen':
                    trees.extend(str(c.relative_to(ROOT)) for c in p.iterdir()
                                 if c.is_dir() and c!=RELEASE)
                else:
                    trees.append(str(p.relative_to(ROOT)))
    return sorted(trees)


def verify():
    release=read(RELEASE/'release.json')
    mp=RELEASE/'snapshot-manifest.json'
    assert digest(mp)==release['snapshot_manifest_sha256'], 'Snapshot manifest changed'
    manifest=read(mp)
    snapshot=RELEASE/'snapshot'
    actual={str(p.relative_to(snapshot)) for p in snapshot.rglob('*') if p.is_file()}
    assert actual==set(manifest), 'Snapshot file membership changed'
    for relative,expected in manifest.items():
        assert digest(snapshot/relative)==expected, f'Snapshot changed: {relative}'
        if relative.startswith(('data/','results/')):
            assert digest(ROOT/relative)==expected, f'Protected source changed: {relative}'
    for relative in release['complete_protected_trees']:
        actual={str(p.relative_to(ROOT)) for p in (ROOT/relative).rglob('*') if p.is_file()}
        expected={p for p in manifest if p.startswith(relative+'/')}
        assert actual==expected, f'Protected source membership changed: {relative}'
    assert digest(snapshot/REPORT)==release['report_sha256']
    return dict(status='verified',release_id=release['release_id'],snapshot_files=len(manifest),
                snapshot_bytes=release['snapshot_bytes'],
                protected_original_files=sum(p.startswith(('data/','results/')) for p in manifest),
                report_sha256=release['report_sha256'],new_model_experiments=0,new_interventions=0)


def freeze():
    if (RELEASE/'release.json').exists():
        return verify()
    # Verify the existing approved audit archive and final run before freezing.
    from freeze_supplement_title_audit import verify as verify_audit
    audit=verify_audit()
    for relative,expected in read(FINAL/'artifact-manifest.json').items():
        assert digest(ROOT/relative)==expected, f'Final artifact changed: {relative}'
    final=read(FINAL/'summary.json')
    assert final['status']=='complete_exploratory_results'
    assert (final['people'],final['pairs'],final['intervention_conditions'])==(16,8,544)
    assert all(read(FINAL/'checks.json').values())
    assert '{{' not in (ROOT/REPORT).read_text(), 'Unfilled report template'
    paths=source_files()
    manifest={str(p.relative_to(ROOT)):digest(p) for p in paths}
    RELEASE.mkdir(parents=True,exist_ok=True)
    size=0
    for relative,expected in manifest.items():
        source=ROOT/relative
        target=RELEASE/'snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            assert digest(target)==expected, f'Existing snapshot differs: {relative}'
        else:
            shutil.copyfile(source,target)
        assert digest(target)==expected, f'Copy failed validation: {relative}'
        size+=target.stat().st_size
    write(RELEASE/'snapshot-manifest.json',manifest)
    sha=digest(RELEASE/'snapshot-manifest.json')
    (RELEASE/'README.md').write_text(
        '# 人物―競技想起研究の固定成果 v1\n\n'
        'ユーザーの明示的な依頼に基づき、ここまでの既存研究を別コピーで固定した。'
        '固定操作ではモデル計測・介入を行っていない。\n\n'
        '[総合報告書](snapshot/docs/factual-recall-research-report-v1.md)・'
        '[固定記録](release.json)・[SHA256一覧](snapshot-manifest.json)。\n\n'
        '`snapshot/`以下は元プロジェクトと同じ構造で、既存のデータ・結果・全層テンソル、'
        '元の監査v2固定版、コード・環境・テスト記録を保存している。'
        '重み・カタログ全表・J-Lens本体・Python環境は外部依存で、コピーしていない。'
        '照合カード・実測の読み出し・出典とハッシュは収録した。\n\n'
        '検証：プロジェクト直下で'
        '`.venv/bin/python scripts/freeze_factual_recall_research.py --verify`。'
        '固定コピー全件と保護した元データ・結果を読み取りで検証する。'
        '将来の実験は別の版で実行し、snapshot内で再生成しない。'
        '作業側の文書・コードは後続研究で更新可能。\n\n'
        'ローカルのチェックサムによる固定であり、外部の時刻証明・改変不能ストレージではない。\n')
    write(RELEASE/'release.json',dict(
        release_id='factual-recall-research-v1-'+sha[:12],status='frozen_user_requested_research_result',
        frozen_at=datetime.now(timezone.utc).isoformat(),snapshot_manifest_sha256=sha,
        snapshot_files=len(manifest),snapshot_bytes=size,report_path=REPORT,
        report_sha256=manifest[REPORT],complete_protected_trees=protected_trees(),
        prior_frozen_audit_release=audit['release_id'],
        final_experiment=dict(people=16,pairs=8,sports=2,evaluation_correct=28,
                              evaluation_inputs=32,completed_intervention_conditions=544),
        original_twenty_pair_target_met=False,observational_fame_conclusion='undetermined',
        new_model_experiments_during_freeze=0,new_interventions_during_freeze=0,
        future_model_experiments_authorized=False,future_interventions_authorized=False,
        external_dependencies_not_bundled=['model weights','complete Neuron Lens catalog',
                                          'J-Lens fit binary','Python environment'],
        source_policy='Archived contents remain fixed. Live docs/code may evolve; existing data/results are protected.'))
    return verify()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    print(json.dumps(verify() if args.verify else freeze(),ensure_ascii=False,indent=2))
