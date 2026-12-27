import io
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from neuron_basis import catalog


def cache_layer(root,revision,layer,kinds=catalog.KINDS):
    for kind in kinds:
        path=root/revision/kind/f'L{layer:02d}.parquet';path.parent.mkdir(parents=True,exist_ok=True)
        rows=[dict(layer=layer,neuron=7,pole=1),dict(layer=layer,neuron=8,pole=-1)]
        if kind=='acts':
            rows[0]['contexts']='first context ‖ second context';rows[1]['contexts']='other'
        pq.write_table(pa.Table.from_pylist(rows),path)


def test_complete_legacy_layer_is_available_offline_with_original_provenance(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog,'CACHE',tmp_path)
    cache_layer(tmp_path,catalog.LEGACY_REVISION,29)
    monkeypatch.setattr(catalog,'HfFileSystem',lambda:pytest.fail('cached layer must not contact the deleted revision'))
    card=catalog.get_neuron(29,7)
    assert card['errors']==[]
    assert all(len(rows)==1 and rows[0]['neuron']==7 for rows in card['evidence'].values())
    assert card['evidence']['acts'][0]['contexts']==['first context','second context']
    assert card['revision']==catalog.LEGACY_REVISION
    assert card['dataset'].endswith('/'+catalog.LEGACY_REVISION)
    assert (tmp_path/catalog.LEGACY_REVISION/'cards/L29-7.json').exists()
    assert not (tmp_path/catalog.REVISION).exists()


def test_incomplete_old_cache_does_not_mix_data_revisions(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog,'CACHE',tmp_path)
    cache_layer(tmp_path,catalog.LEGACY_REVISION,29,kinds=('labels','reads'))
    assert catalog.revision_for_layer(29)==catalog.REVISION
    cache_layer(tmp_path,catalog.LEGACY_REVISION,29,kinds=('acts',))
    assert catalog.revision_for_layer(29)==catalog.LEGACY_REVISION
    cache_layer(tmp_path,catalog.REVISION,29)
    assert catalog.revision_for_layer(29)==catalog.REVISION
    assert catalog.get_neuron(29,7)['revision']==catalog.REVISION


def test_uncached_layer_downloads_pinned_revision_and_reuses_projected_table(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog,'CACHE',tmp_path)
    payload=io.BytesIO()
    pq.write_table(pa.Table.from_pylist([dict(layer=29,neuron=7,pole=1,fires='test description',unused='omit me')]),payload)
    opened=[]
    class Filesystem:
        def open(self,path,*args,**kwargs):
            opened.append(path);return io.BytesIO(payload.getvalue())
    monkeypatch.setattr(catalog,'HfFileSystem',Filesystem)
    table=catalog.table('labels',29)
    assert table['fires'].to_pylist()==['test description']
    assert 'unused' not in table.column_names
    assert opened==[f'datasets/{catalog.REPO}@{catalog.REVISION}/qwen3-4b/mlp_neurons/labels/L29.parquet']
    assert catalog.table('labels',29).equals(table) and len(opened)==1
    provenance=json.loads((tmp_path/catalog.REVISION/'labels/L29.provenance.json').read_text())
    assert provenance['revision']==catalog.REVISION and provenance['columns']==table.column_names


def test_partial_download_failure_keeps_available_evidence_and_reports_errors(tmp_path,monkeypatch):
    monkeypatch.setattr(catalog,'CACHE',tmp_path)
    cache_layer(tmp_path,catalog.REVISION,29,kinds=('labels','reads'))
    class OfflineFilesystem:
        def open(self,*args,**kwargs):raise OSError('network unavailable')
    monkeypatch.setattr(catalog,'HfFileSystem',OfflineFilesystem)
    card=catalog.get_neuron(29,7)
    assert set(card['evidence'])=={'labels','reads'}
    assert len(card['errors'])==1 and 'acts' in card['errors'][0]
    assert 'network unavailable' in card['errors'][0]
