"""Pinned native entrypoint. Only dense mode applies the certified depth cap.

The adapter fails on a different engine source instead of guessing at new code.
It executes the same four flag substitutions as the accepted dense run. It does
not resize textures, rectify again, import geometry, or patch bundle adjustment.
"""
import hashlib
import os
from pathlib import Path
import runpy
import sys

OPENMVS_SHA256 = 'f593b754bd0376d7de9e1e7df92731ffa288a5a9a6c58f779458b0502fa2015a'


def capped_source(source):
    if hashlib.sha256(source.encode()).hexdigest() != OPENMVS_SHA256:
        raise RuntimeError('Pinned OpenMVS stage changed; depth adapter must be revalidated')
    changes = [
        ('"--resolution-level %s" % int(resolution_level)', '"--resolution-level 0"', 1),
        ('"--max-resolution %s" % int(outputs[\'undist_image_max_size\'])', '"--max-resolution 640"', 1),
        ('"--min-resolution %s" % min_resolution', '"--min-resolution 320"', 1),
    ]
    changes.append(("'--max-resolution %s' % int(outputs['undist_image_max_size'])", "'--max-resolution 640'", 1))
    for before, after, count in changes:
        if source.count(before) != count:
            raise RuntimeError('Unexpected OpenMVS flag construction')
        source = source.replace(before, after)
    return source


def main():
    sys.path.insert(0, '/code')
    if os.environ.get('REGION_ODM_DEPTH_CAP') == '640':
        import stages.openmvs as stage
        source = Path(stage.__file__).read_text()
        exec(compile(capped_source(source), stage.__file__, 'exec'), stage.__dict__)
    sys.argv[0] = '/code/run.py'
    runpy.run_path('/code/run.py', run_name='__main__')


if __name__ == '__main__':
    main()
