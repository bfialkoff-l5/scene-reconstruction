"""Verify real site navigation plus the added Bislah/Dvira 3D assets."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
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
    page.wait_for_function('document.querySelectorAll("#site option").length === 3', timeout=180000)
    for key, expected in [('ArrowLeft','dvira'),('ArrowRight','eitan'),('ArrowRight','bislah')]:
        page.locator('#viewer').element_handle().content_frame().locator('body').press(key)
        page.wait_for_function('(s)=>new URLSearchParams(location.hash.slice(1)).get("site")===s', arg=expected)
        ready()
        assert page.locator('#site').input_value() == expected
        assert 'view=ortho' in page.url and 'variant=scan' in page.url
    report = {'sites':['eitan','bislah','dvira'], 'left_right_and_wraparound':True,
              'view_and_variant_preserved':True, 'models':{}}
    catalog = json.loads((root / 'data/media/review-sites/sites.json').read_text())['sites']
    for site in ['bislah','dvira']:
        page.locator('#site').select_option(site)
        ready()
        page.locator('[data-view=pointcloud]').click()
        ready()
        frame = page.locator('#viewer').element_handle().content_frame()
        frame.evaluate('viewer.setPointBudget(150000)')
        page.locator('[data-view=mesh]').click()
        ready(150000)
        mesh = frame.evaluate('''(()=>{
            let triangles=0,textures=0;
            viewer.scene.scene.traverse(o=>{
                if(o.isMesh){
                    const g=o.geometry;
                    triangles+=(g.index?g.index.count:g.attributes.position.count)/3;
                    const ms=Array.isArray(o.material)?o.material:[o.material];
                    textures+=ms.filter(m=>m.map?.image?.complete).length;
                }
            });
            return {triangles,textures,clouds:viewer.scene.pointclouds.length};
        })()''')
        entry = next(s for s in catalog if s['site'] == site)
        obj = root / f"data/media/project/{entry['project']}/task/{entry['tasks']['scan']['id']}/assets/odm_texturing/odm_textured_model_geo.obj"
        with obj.open() as f:
            expected_triangles = sum(len(line.split()) - 3 for line in f if line.startswith('f '))
        assert mesh['triangles'] == expected_triangles and mesh['textures'] > 0 and mesh['clouds'] == 1, (mesh, expected_triangles)
        mesh['matches_original_geometry'] = True
        report['models'][site] = mesh
        page.screenshot(path=str(root / f'logs/wrapper-{site}-mesh.png'), timeout=60000)
        page.locator('[data-view=ortho]').click()
        ready()
    page.screenshot(path=str(root / 'logs/wrapper-three-sites.png'), timeout=60000)
    assert not errors, errors
    report['errors'] = errors
    (root / 'logs/sites-validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    browser.close()
