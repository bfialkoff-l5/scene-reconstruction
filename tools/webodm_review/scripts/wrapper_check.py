"""Exercise the wrapper's navigation against real imported sites in Chromium."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
report = {}
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=[
        '--no-sandbox', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'])
    page = browser.new_page(viewport={'width': 1200, 'height': 800})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto('http://127.0.0.1:8000/static/review/index.html#site=eitan&view=ortho&variant=scan', wait_until='domcontentloaded')

    def ready(timeout=90000):
        page.locator('#loading').wait_for(state='hidden', timeout=timeout)

    ready()
    frame = page.locator('#viewer').element_handle().content_frame()
    assert not frame.locator('.leaflet-sbs-divider').is_visible()
    frame.locator('body').press('ArrowUp')
    page.wait_for_function('location.hash.includes("view=pointcloud")')
    ready()
    frame = page.locator('#viewer').element_handle().content_frame()
    frame.evaluate('viewer.setPointBudget(150000);window.wrapperTestMarker=123;viewer.scene.view.yaw=0.7;viewer.scene.view.pitch=-0.9')
    pose = frame.evaluate('({yaw:viewer.scene.view.yaw,pitch:viewer.scene.view.pitch,position:viewer.scene.view.position.toArray()})')
    frame.locator('body').press('ArrowUp')
    page.wait_for_function('location.hash.includes("view=mesh")')
    ready(150000)
    assert frame.evaluate('window.wrapperTestMarker') == 123
    after = frame.evaluate('({yaw:viewer.scene.view.yaw,pitch:viewer.scene.view.pitch,position:viewer.scene.view.position.toArray()})')
    assert abs(pose['yaw'] - after['yaw']) < 1e-6 and abs(pose['pitch'] - after['pitch']) < 1e-6
    assert max(abs(a-b) for a,b in zip(pose['position'], after['position'])) < 1e-6
    page.screenshot(path=str(root / 'logs/wrapper-mesh.png'), timeout=60000)
    frame.locator('body').press('ArrowDown')
    page.wait_for_function('location.hash.includes("view=pointcloud")')
    ready()
    assert frame.evaluate('window.wrapperTestMarker') == 123
    page.locator('#variant').select_option('baseline')
    ready()
    assert 'f00a4c11' in page.locator('#viewer').get_attribute('src')
    report.update({'iframe_keyboard_navigation':True, 'pointcloud_mesh_without_reload':True,
                   'camera_pose_preserved':True, 'baseline_selection':True})
    page.locator('[data-view=ortho]').click()
    ready()
    sites = page.locator('#site option').evaluate_all('(els)=>els.map(e=>e.value)')
    report['sites'] = sites
    if len(sites) > 1:
        frame = page.locator('#viewer').element_handle().content_frame()
        frame.locator('body').press('ArrowRight')
        page.wait_for_function('location.hash.includes("site=bislah")')
        ready()
        assert page.locator('#site').input_value() == 'bislah'
        assert 'view=ortho' in page.url and 'variant=baseline' in page.url
        page.locator('#viewer').element_handle().content_frame().locator('body').press('ArrowLeft')
        page.wait_for_function('location.hash.includes("site=eitan")')
        ready()
        report['site_arrows_preserve_view_and_variant'] = True
        if 'dvira' in sites:
            page.locator('#viewer').element_handle().content_frame().locator('body').press('ArrowLeft')
            page.wait_for_function('location.hash.includes("site=dvira")')
            ready()
            report['site_wraparound'] = True
    page.screenshot(path=str(root / 'logs/wrapper-final.png'), timeout=60000)
    assert not errors, errors
    report['errors'] = errors
    (root / 'logs/wrapper-validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    browser.close()
