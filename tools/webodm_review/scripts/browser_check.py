"""Browser smoke check; Playwright is a verification dependency, not a service dependency."""
from pathlib import Path
import json
import re
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / 'data/media/review-manifest.json').read_text())
report = {}
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, args=[
        '--no-sandbox', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'])
    for key in ['scan', 'baseline']:
        page = browser.new_page(viewport={'width': 1200, 'height': 800})
        errors, failed = [], []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('response', lambda r: failed.append([r.status, r.url]) if r.status >= 400 and '127.0.0.1' in r.url else None)
        page.goto('http://127.0.0.1:8000/', wait_until='domcontentloaded')
        page.goto('http://127.0.0.1:8000' + manifest['tasks'][key]['model'], wait_until='domcontentloaded')
        page.wait_for_function('window.viewer && viewer.scene.pointclouds.length > 0', timeout=60000)
        page.evaluate('viewer.setPointBudget(200000)')
        page.get_by_role('button', name=re.compile('Textured Model')).click()
        # OBJLoader can create one mesh with hundreds of material groups.
        page.wait_for_function('''(()=>{
            let textured=0;
            viewer.scene.scene.traverse(o=>{
                if(o.isMesh){
                    let ms=Array.isArray(o.material)?o.material:[o.material];
                    textured+=ms.filter(m=>m.map && m.map.image && m.map.image.complete).length;
                }
            });
            return textured>0;
        })()''', timeout=90000)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(root / f'logs/{key}-mesh.png'), timeout=60000)
        scene = page.evaluate('''(()=>{
            let meshes=0,textures=0,triangles=0;
            viewer.scene.scene.traverse(o=>{
                if(o.isMesh){
                    meshes++;
                    let ms=Array.isArray(o.material)?o.material:[o.material];
                    textures+=ms.filter(m=>m.map && m.map.image && m.map.image.complete).length;
                    let g=o.geometry;
                    if(g)triangles+=(g.index?g.index.count:g.attributes.position.count)/3;
                }
            });
            return {meshes,textures,triangles,clouds:viewer.scene.pointclouds.length};
        })()''')
        assert scene['textures'] > 0 and scene['triangles'] > 1000000, scene
        assert not errors and not failed, (errors, failed)
        report[key] = {'scene': scene, 'errors': errors, 'failed': failed}
        print(json.dumps({key: report[key]}), flush=True)
        (root / 'logs/3d-validation.json').write_text(json.dumps(report, indent=2))
        page.close()
    browser.close()
