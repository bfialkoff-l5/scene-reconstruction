"""Stock ODM entrypoint used by the region runner.

Previously this module monkey-patched OpenMVS with a pinned ``OPENMVS_SHA256``
source rewrite and ``REGION_ODM_DEPTH_CAP=640``. Those workarounds are retired:
region-odm-v2 runs densify at the recipe resolution (960 px) inside stock
``opendronemap/odm:3.6.1-gpu`` with no engine source mutation.
"""
import runpy
import sys


def main():
    sys.path.insert(0, '/code')
    sys.argv[0] = '/code/run.py'
    runpy.run_path('/code/run.py', run_name='__main__')


if __name__ == '__main__':
    main()
