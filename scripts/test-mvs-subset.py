"""Verify ordered native point deletion preserves all retained serialized bytes."""
import json,runpy,struct,subprocess,tempfile
from pathlib import Path


def main():
    import sys
    helper=Path(sys.argv[1]);fixture=runpy.run_path(str(Path(__file__).with_name('test-mvs-view-confidence.py')))['scene']
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory);source=root/'source.mvs';fixture(source);mask=root/'mask';mask.write_bytes(bytes([1,0,1]));output=root/'subset.mvs';original=source.read_bytes()
        result=subprocess.run([str(helper),str(source),str(mask),str(output)],capture_output=True,text=True,check=True);assert json.loads(result.stdout)['removed']==1
        with source.open('rb') as f:
            def n():return struct.unpack('<Q',f.read(8))[0]
            def text():f.read(n())
            f.read(12)
            for _ in range(n()):
                text()
                for _ in range(n()):text();text();f.read(8+72+72+24)
                f.read(n()*(72+24))
            for _ in range(n()):text();text();f.read(16+12);f.read(n()*24)
            prefix=f.tell();count=n();records=[]
            for _ in range(count):
                start=f.tell();f.read(12);f.read(n()*8);end=f.tell();records.append(original[start:end])
            tail=original[f.tell():]
        expected=original[:prefix]+struct.pack('<Q',2)+records[0]+records[2]+tail
        assert output.read_bytes()==expected,'Retained camera/view/point/normal/color/tail bytes changed'
        assert source.read_bytes()==original
        normals=struct.pack('<9f',*range(9));colors=bytes(range(9))
        colored=original[:len(original)-len(tail)]+struct.pack('<Q',3)+normals+struct.pack('<Q',3)+colors+tail[16:]
        source.write_bytes(colored);colorout=root/'colored.mvs'
        subprocess.run([str(helper),str(source),str(mask),str(colorout)],capture_output=True,check=True)
        expected_tail=struct.pack('<Q',2)+normals[:12]+normals[24:]+struct.pack('<Q',2)+colors[:3]+colors[6:]+tail[16:]
        assert colorout.read_bytes()==original[:prefix]+struct.pack('<Q',2)+records[0]+records[2]+expected_tail
        assert source.read_bytes()==colored
        assert subprocess.run([str(helper),str(source),str(mask),str(output)],capture_output=True).returncode!=0
        for payload in [bytes([1,2,1]),bytes([1,0]),bytes([0,0,0])]:
            mask.write_bytes(payload);bad=root/'invalid.mvs';assert subprocess.run([str(helper),str(source),str(mask),str(bad)],capture_output=True).returncode!=0;assert not bad.exists()
    print('Native subset: byte-exact retention, immutable source, invalid masks and overwrite guards passed')
if __name__=='__main__':main()
