"""Native-format geometry-preservation and confidence-policy tests."""
import json,struct,subprocess,tempfile,unittest,os
from pathlib import Path

def u64(n):return struct.pack('<Q',n)
def text(s):b=s.encode();return u64(len(b))+b
I=struct.pack('<9d',1,0,0,0,1,0,0,0,1)
def scene(path,views=None,weights=None):
    centers=[(-30,0,0),(30,0,0),(0,0,0),(.01,0,0),(.02,0,0)]
    b=b'MVSI'+struct.pack('<II',7,0)+u64(1)+text('platform')+u64(1)+text('camera')+text('RGB')+struct.pack('<II',1000,1000)+I+I+struct.pack('<3d',0,0,0)+u64(len(centers))
    for c in centers:b+=I+struct.pack('<3d',*c)
    b+=u64(len(centers))
    for i in range(len(centers)):b+=text('same_flight__'+str(i))+text('')+struct.pack('<4I3fQ',0,0,i,i,1,100,1000,0)
    records=[((0,0,100),[0,1]),((0,0,100),[2,3,4]),((0,0,50),[0,1])]
    if views is not None:records=[((0,0,100),views)]
    b+=u64(len(records))
    for xyz,ids in records:
        b+=struct.pack('<3f',*xyz)+u64(len(ids))
        for j,i in enumerate(ids):b+=struct.pack('<If',i,1. if weights is None else weights[j])
    b+=u64(0)*5+struct.pack('<31d',*([0.]*31))
    path.write_bytes(b)

class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name);cls.helper=cls.root/'adapter'
        source=Path(__file__).with_name('mvs-view-confidence.cpp')
        subprocess.run(['g++','-O2','-std=c++17',str(source),'-lcrypto','-o',str(cls.helper)],check=True)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def call(self,src,dst='-',check=True):
        return subprocess.run([str(self.helper),str(src),str(dst),'1','12','3','.05'],capture_output=True,text=True,check=check)
    def test_soft_weighting_preserves_all_geometry_and_single_flight_structure(self):
        src=self.root/'input.mvs';dst=self.root/'output.mvs';scene(src)
        before=json.loads(self.call(src).stdout);changed=json.loads(self.call(src,dst).stdout);after=json.loads(self.call(dst).stdout)
        self.assertEqual(before['structural_sha256'],after['structural_sha256'])
        self.assertEqual(after['points'],3);self.assertEqual(after['weights'],7)
        self.assertEqual(after['maximum'],1.) # wide-baseline elevated object retained
        self.assertEqual(changed['changed_weights'],3) # only redundant weak group
        self.assertGreater(after['minimum'],0)
        self.assertLess(after['minimum'],.02)
    def test_invalid_confidence_and_view_ids_fail(self):
        src=self.root/'invalid.mvs';scene(src,views=[0,1],weights=[1,float('nan')]);self.assertNotEqual(self.call(src,check=False).returncode,0)
        scene(src,views=[1,0]);self.assertNotEqual(self.call(src,check=False).returncode,0)
    def test_truncated_point_payload_fails(self):
        src=self.root/'truncated.mvs';scene(src);src.write_bytes(src.read_bytes()[:30]);self.assertNotEqual(self.call(src,check=False).returncode,0)
    def test_input_output_collision_fails(self):
        src=self.root/'collision.mvs';scene(src);before=src.read_bytes();self.assertNotEqual(self.call(src,src,check=False).returncode,0);self.assertEqual(before,src.read_bytes())
        link=self.root/'hardlink.mvs';os.link(src,link);self.assertNotEqual(self.call(src,link,check=False).returncode,0);self.assertEqual(before,src.read_bytes())

if __name__=='__main__':unittest.main()
