'use strict';
window.nativeMaterialReview = (() => {
  const control = document.querySelector('#native-material');
  const picker = document.querySelector('#material-picker');
  const status = document.querySelector('#status');
  const materialMaps = new Map();
  let controller, current;

  function releaseTexture() {
    if (!current) return;
    for (const [material, original] of current.materials) {
      material.map = original;
      material.needsUpdate = true;
    }
    current.texture.dispose();
    current.texture.image = null;
    current = null;
  }

  function reset() {
    controller?.abort();
    controller = null;
    releaseTexture();
    materialMaps.clear();
    picker.replaceChildren(new Option('Standard', ''));
    picker.disabled = false;
    control.hidden = true;
  }

  function attach(viewer) {
    reset();
    if (viewer.renderer.capabilities.maxTextureSize < 4096) return;
    viewer.scene.scene.traverse(object => {
      if (!object.isMesh) return;
      for (const material of [].concat(object.material || [])) {
        const image = material.map?.image;
        const name = (image?.currentSrc || image?.src || '').split('/').pop().split('?')[0];
        // Materials 0000 through 0010 are the 4K native atlases in this pinned task.
        const match = /^odm_textured_model_geo_material(\d{4})_map_Kd\.png$/.exec(name);
        if (!match || Number(match[1]) > 10 || image.naturalWidth !== 2048) continue;
        if (!materialMaps.has(name)) materialMaps.set(name, new Map());
        materialMaps.get(name).set(material, material.map);
      }
    });
    for (const name of [...materialMaps.keys()].sort()) {
      const id = name.match(/material(\d+)/)[1];
      picker.add(new Option('4K · Material ' + Number(id), name));
    }
    control.hidden = materialMaps.size === 0;
  }

  picker.addEventListener('change', async () => {
    const name = picker.value;
    controller?.abort();
    releaseTexture();
    if (!name) { status.textContent = 'Standard mesh textures'; return; }
    const pending = new AbortController();
    controller = pending;
    picker.disabled = true;
    status.textContent = 'Loading native texture…';
    let url;
    try {
      const materials = materialMaps.get(name);
      const response = await fetch('experiments/dvira-texture-angle/native-source/odm_texturing/' +
        encodeURIComponent(name), {signal: pending.signal});
      if (!response.ok) throw Error('HTTP ' + response.status);
      url = URL.createObjectURL(await response.blob());
      const image = new Image();
      image.src = url;
      await image.decode();
      if (pending.signal.aborted) return;
      if (image.width !== 4096 || image.height !== 4096) throw Error('Unexpected atlas size');
      const texture = materials.values().next().value.clone();
      // Reuse sampler, UV orientation and color settings of the imported atlas.
      texture.image = image;
      texture.needsUpdate = true;
      current = {texture, materials};
      for (const material of materials.keys()) {
        material.map = texture;
        material.needsUpdate = true;
      }
      status.textContent = 'Selected material at native 4096 × 4096';
    } catch (error) {
      if (pending.signal.aborted) return;
      picker.value = '';
      status.textContent = 'Native texture unavailable: ' + error.message;
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (controller === pending) picker.disabled = false;
    }
  });
  return {reset, attach};
})();
