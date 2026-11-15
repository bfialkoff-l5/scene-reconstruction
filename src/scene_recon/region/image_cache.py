"""Read-only aliases for original absolute image indices in relocated archives."""
from pathlib import Path


def image_cache_aliases(run):
    """Expose relocated archived pixels at their immutable cached index paths."""
    source=run/'sparse/odm_input/images'
    index=run/'sparse/odm_input/opensfm/image_list.txt'
    paths=[Path(line) for line in index.read_text().splitlines() if line]
    expected=(run/'sparse/odm_input/img_list.txt').read_text().splitlines()
    if [p.name for p in paths]!=expected or len(set(expected))!=len(expected):
        raise ValueError('Cached image identities/order do not match the original input list')
    aliases=[]
    for parent in sorted({p.parent for p in paths}):
        if not parent.is_absolute() or parent.parts[-3:]!=('sparse','odm_input','images'):
            raise ValueError('Unexpected absolute cached image directory')
        if parent!=source and not parent.is_relative_to(run):aliases.append((source,parent))
    if aliases and any(not (source/name).is_file() for name in expected):
        raise ValueError('Relocated source images are missing')
    return aliases

