import errno
from pathlib import Path
import pytest
from scene_recon.region.odm import link_immutable_image


def test_cross_mount_inputs_use_an_absolute_readable_symbolic_link(tmp_path,monkeypatch):
    source=tmp_path/'source.png';source.write_bytes(b'immutable test pixels');target=tmp_path/'target.png'
    def cross_mount(*args):raise OSError(errno.EXDEV,'cross-device link')
    monkeypatch.setattr('scene_recon.region.odm.os.link',cross_mount)
    link_immutable_image(source,target)
    assert target.is_symlink() and target.resolve()==source.resolve()
    assert target.read_bytes()==source.read_bytes()


def test_permission_errors_are_not_silently_reinterpreted_as_cross_mounts(tmp_path,monkeypatch):
    def denied(*args):raise OSError(errno.EACCES,'permission denied')
    monkeypatch.setattr('scene_recon.region.odm.os.link',denied)
    with pytest.raises(OSError) as caught:link_immutable_image(tmp_path/'source',tmp_path/'target')
    assert caught.value.errno==errno.EACCES and not (tmp_path/'target').is_symlink()
