#!/usr/bin/env python3
"""Build the isolated native texture-angle image from verified source archives."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from urllib.request import urlopen


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / 'docker/texture-angle'
    manifest = json.loads((source / 'sources.json').read_text())
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    context = args.cache / 'context'
    context.mkdir(exist_ok=True)
    for name in ['Dockerfile', 'sources.json', 'max-view-angle.patch']:
        shutil.copy2(source / name, context / name)
    for row in manifest['archives']:
        target = context / row['file']
        if not target.exists():
            temporary = target.with_suffix('.download')
            with urlopen(row['url'], timeout=120) as response, temporary.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            if sha(temporary) != row['sha256']:
                raise ValueError('Source archive checksum mismatch: ' + row['name'])
            temporary.rename(target)
        if sha(target) != row['sha256']:
            raise ValueError('Cached source archive changed: ' + row['name'])
    command = ['docker', 'build', '--memory', '8g', '--cpu-period', '100000',
               '--cpu-quota', '400000', '--iidfile', str(args.output / 'image-id.txt'),
               '-t', 'scene-recon-texture-angle:experimental', str(context)]
    environment = dict(os.environ, DOCKER_BUILDKIT='0')
    (args.output / 'build-command.json').write_text(json.dumps(command, indent=2))
    with (args.output / 'build.log').open('w') as stream:
        subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, check=True)
    image = (args.output / 'image-id.txt').read_text().strip()
    receipt = dict(image=image, base_image=manifest['base_image'], sources=manifest,
                   build_inputs={p.name: sha(p) for p in source.iterdir() if p.is_file()})
    (args.output / 'build-complete.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(dict(image=image, receipt=str(args.output / 'build-complete.json'))))


if __name__ == '__main__':
    main()
