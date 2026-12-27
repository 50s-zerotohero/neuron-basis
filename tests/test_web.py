import re

from fastapi.testclient import TestClient

from neuron_basis import api


def test_page_versions_all_assets_and_disables_html_caching():
    with TestClient(api.app) as client:
        page=client.get('/')
        assert page.status_code==200
        assert page.headers['cache-control']=='no-store'
        revision=page.headers['x-neuron-ui-version']
        assert f'data-ui-version="{revision}"' in page.text
        assets=re.findall(r'(?:src|href)="(/static/[^\"]+)"',page.text)
        assert assets and all(url.endswith('?v='+revision) for url in assets)
        settings=next(url for url in assets if '/compare-settings.js?' in url)
        assert client.get(settings).status_code==200
        compare=next(url for url in assets if '/compare.js?' in url)
        assert 'id="compareGraphSettings"' in client.get(compare).text


def test_editing_an_asset_changes_its_url_even_with_the_same_filename(tmp_path,monkeypatch):
    web=tmp_path/'web';web.mkdir()
    (web/'index.html').write_text('<html lang="ja"><script src="/static/compare.js"></script></html>')
    asset=web/'compare.js';asset.write_text('const currentVersion=1;')
    monkeypatch.setattr(api,'ROOT',tmp_path)
    with TestClient(api.app) as client:
        before=client.get('/')
        asset.write_text('const currentVersion=2;')
        after=client.get('/')
    assert before.headers['x-neuron-ui-version']!=after.headers['x-neuron-ui-version']
    assert before.text!=after.text


def test_static_assets_revalidate_including_not_modified_responses():
    with TestClient(api.app) as client:
        asset=client.get('/static/compare.js')
        cached=client.get('/static/compare.js',headers={'If-None-Match':asset.headers['etag']})
        assert cached.status_code==304
        for response in (asset,cached):
            assert response.headers['cache-control']=='no-cache, max-age=0, must-revalidate'
