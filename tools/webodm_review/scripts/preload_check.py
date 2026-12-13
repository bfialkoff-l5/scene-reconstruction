"""Check reference-only mapping and retained/warmed viewer transitions."""
from pathlib import Path
import json
import time
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=[
        '--no-sandbox', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'])
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    errors, navigations, global_tiles = [], [], []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('request', lambda r: navigations.append(r.url) if r.is_navigation_request() and r.frame != page.main_frame else None)
    page.on('request', lambda r: global_tiles.append(r.url) if any(host in r.url for host in ['google.com/vt', 'googleapis.com/maps', 'tile.openstreetmap.org']) else None)
    page.goto('http://127.0.0.1:8000/static/review/index.html#site=eitan&view=ortho&variant=scan', wait_until='domcontentloaded')
    page.locator('#loading').wait_for(state='hidden', timeout=90000)
    map_frame = page.locator('#viewer').element_handle().content_frame()
    map_frame.evaluate('window.retainedMapMarker = 17')
    none_checked = map_frame.locator('.leaflet-control-layers-base label').filter(has_text='None').locator('input').is_checked()
    assert none_checked and not global_tiles, global_tiles
    page.locator('iframe[data-preload="ready"]').wait_for(state='attached', timeout=180000)
    model_frame = page.locator('#viewer-model').element_handle().content_frame()
    model_frame.evaluate('window.retainedModelMarker=23;viewer.setPointBudget(150000)')
    page.wait_for_timeout(200)
    before = model_frame.evaluate('viewer.renderer.info.render.frame')
    page.wait_for_timeout(350)
    after = model_frame.evaluate('viewer.renderer.info.render.frame')
    assert before == after, (before, after)
    initial_navigations = list(navigations)
    transitions = {}
    for view in ['pointcloud', 'mesh', 'ortho', 'mesh']:
        start = time.monotonic()
        page.locator(f'[data-view={view}]').click()
        page.locator('#loading').wait_for(state='hidden', timeout=90000)
        transitions[view] = round((time.monotonic() - start) * 1000)
    assert map_frame.evaluate('window.retainedMapMarker') == 17
    assert model_frame.evaluate('window.retainedModelMarker') == 23
    assert navigations == initial_navigations, navigations
    assert page.locator('iframe').count() == 2
    page.screenshot(path=str(root/'logs/wrapper-preloaded.png'), timeout=60000)
    page.locator('[data-view=ortho]').click()
    page.locator('#loading').wait_for(state='hidden', timeout=30000)
    page.locator('#site').select_option('bislah')
    page.locator('#loading').wait_for(state='hidden', timeout=90000)
    assert page.locator('iframe').count() <= 2
    assert all('/project/1/' not in src for src in page.locator('iframe').evaluate_all('(els)=>els.map(e=>e.src)'))
    assert not errors and not global_tiles, (errors, global_tiles)
    report = {'global_basemap_disabled':True, 'external_basemap_requests':global_tiles,
              'mesh_preloaded':True, 'hidden_renderer_paused':True,
              'ortho_and_model_documents_retained':True, 'warm_transition_ms':transitions,
              'previous_site_released':True, 'max_cached_frames':2, 'errors':errors}
    (root/'logs/preload-validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    browser.close()
