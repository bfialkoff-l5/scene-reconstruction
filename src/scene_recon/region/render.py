"""Render frozen Eitan mesh at synchronized CSV and solved camera poses."""
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import cv2
import moderngl
import numpy as np
from PIL import Image
from scene_recon.region.selection import camera_rotations


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(out,name,value):
    (out/name).write_text(json.dumps(value,indent=2)+'\n')

class Renderer:
    def __init__(self,obj,cache):
        self.ctx=moderngl.create_standalone_context(backend='egl',require=330)
        self.program=self.ctx.program(vertex_shader='''#version 330
            uniform mat4 view; uniform mat4 projection;
            in vec3 position; in vec2 uv; out vec2 texcoord;
            void main() { gl_Position=projection*view*vec4(position,1.0); texcoord=uv; }
            ''',fragment_shader='''#version 330
            uniform sampler2D image; in vec2 texcoord; out vec4 color;
            void main() {color=vec4(texture(image,texcoord).rgb,1.0);}
            ''')
        self.program['image'].value=0
        cache.mkdir(exist_ok=True)
        signature=sha(obj)
        if not (cache/'manifest.json').exists():
            counts={'v':0,'vt':0,'f':0}
            with obj.open() as f:
                for line in f:
                    key=line.split(' ',1)[0]
                    if key in counts:counts[key]+=1
            arrays={'v':np.empty((counts['v'],3),np.float32),'vt':np.empty((counts['vt'],2),np.float32),
                    'fv':np.empty((counts['f'],3),np.int32),'ft':np.empty((counts['f'],3),np.int32),
                    'material':np.empty(counts['f'],np.int32)}
            vi=ti=fi=0;materials=[];libraries=[];current=None
            with obj.open() as f:
                for line in f:
                    s=line.split()
                    if not s:continue
                    if s[0]=='v':arrays['v'][vi]=list(map(float,s[1:4]));vi+=1
                    elif s[0]=='vt':arrays['vt'][ti]=list(map(float,s[1:3]));ti+=1
                    elif s[0]=='mtllib':libraries+=s[1:]
                    elif s[0]=='usemtl':
                        current=s[1]
                        if current not in materials:materials.append(current)
                    elif s[0]=='f':
                        assert len(s)==4 and current is not None
                        for j,item in enumerate(s[1:]):
                            fields=item.split('/');assert int(fields[0])>0 and int(fields[1])>0
                            arrays['fv'][fi,j]=int(fields[0])-1;arrays['ft'][fi,j]=int(fields[1])-1
                        arrays['material'][fi]=materials.index(current);fi+=1
            assert (vi,ti,fi)==(counts['v'],counts['vt'],counts['f'])
            for key,array in arrays.items():np.save(cache/(key+'.npy'),array)
            (cache/'manifest.json').write_text(json.dumps({'sha256':signature,'materials':materials,'libraries':libraries,'counts':counts}))
        metadata=json.loads((cache/'manifest.json').read_text());assert metadata['sha256']==signature
        arrays={key:np.load(cache/(key+'.npy'),mmap_mode='r') for key in ['v','vt','fv','ft','material']}
        textures={}
        for library in metadata['libraries']:
            for line in (obj.parent/library).read_text().splitlines():
                if line.startswith('newmtl '):current=line.split(maxsplit=1)[1]
                elif line.startswith('map_Kd '):textures[current]=obj.parent/line.split(maxsplit=1)[1]
        self.draws=[]
        for i,material in enumerate(metadata['materials']):
            ids=np.flatnonzero(arrays['material']==i)
            data=np.concatenate([arrays['v'][arrays['fv'][ids]],arrays['vt'][arrays['ft'][ids]]],axis=2).astype('f4')
            vbo=self.ctx.buffer(data.tobytes())
            vao=self.ctx.vertex_array(self.program,[(vbo,'3f 2f','position','uv')])
            with Image.open(textures[material]) as im:
                im=im.convert('RGB').transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                texture=self.ctx.texture(im.size,3,im.tobytes())
            texture.repeat_x=False;texture.repeat_y=False
            texture.build_mipmaps();texture.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR)
            self.draws.append((texture,vao,vbo))
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.fbo=None
        self.info={'renderer':self.ctx.info['GL_RENDERER'],'version':self.ctx.info['GL_VERSION'],
                   'mesh':str(obj),'mesh_sha256':signature,'counts':metadata['counts'],'material_count':len(self.draws),
                   'shading':'Unlit baked texture; depth-tested perspective rasterization; no image-based alignment'}
        print('Renderer ready:',json.dumps(self.info),flush=True)

    def render(self,R,C,K,w,h):
        if self.fbo is None or self.fbo.size!=(w,h):
            if self.fbo:self.fbo.release()
            self.fbo=self.ctx.simple_framebuffer((w,h),components=4)
        self.fbo.use();self.ctx.viewport=(0,0,w,h);self.fbo.clear(.035,.05,.065,0.,depth=1.)
        near,far=1.,1500.
        P=np.array([[2*K[0,0]/w,0,2*K[0,2]/w-1,0],
                    [0,-2*K[1,1]/h,1-2*K[1,2]/h,0],
                    [0,0,(far+near)/(far-near),-2*far*near/(far-near)],
                    [0,0,1,0]],np.float32)
        view=np.eye(4,dtype=np.float32);view[:3,:3]=R;view[:3,3]=-R@C
        # moderngl expects column-major matrices; camera axes are right/down/forward.
        self.program['view'].write(view.T.tobytes());self.program['projection'].write(P.T.tobytes())
        for texture,vao,vbo in self.draws:
            texture.use(0);vao.render(moderngl.TRIANGLES)
        rgba=np.frombuffer(self.fbo.read(components=4),np.uint8).reshape(h,w,4)[::-1].copy()
        return rgba[:,:,:3][:,:,::-1].copy(),rgba[:,:,3]>0

def text(image,label,where,size=.75,color=(235,235,235)):
    cv2.putText(image,label,where,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)

def panel(images,labels,footer,panel_width=960):
    ph=round(panel_width*9/16);out=np.full((ph+90,panel_width*len(images),3),(22,19,16),np.uint8)
    for i,(im,label) in enumerate(zip(images,labels)):
        out[44:44+ph,i*panel_width:(i+1)*panel_width]=cv2.resize(im,(panel_width,ph),interpolation=cv2.INTER_AREA)
        text(out,label,(i*panel_width+16,29),.68)
    text(out,footer,(16,ph+74),.58)
    return out

def render(args):
    SOURCE=args.run/'dense'
    SELECTION=args.run
    OUT=args.output
    FLIGHT=args.flight
    STILL=args.frame
    START=args.start
    DURATION=args.duration
    FPS=args.fps
    ORIGIN=np.array(json.loads((args.run/'deliverables/transform.json').read_text())['mesh_to_global_utm_translation'])
    OUT.mkdir(exist_ok=True);(OUT/'deliverables').mkdir(exist_ok=True)
    dataset=SOURCE/'odm_input/opensfm'
    raw_components=json.loads((dataset/'reconstruction.json').read_text())
    rect_components=json.loads((dataset/'undistorted/reconstruction.json').read_text())
    names=[r['name'] for r in json.loads((SELECTION/'rows.json').read_text()) if r['flight']==FLIGHT and r['frame']==STILL and (args.stream is None or r['stream']==args.stream)]
    if len(names)!=1:raise ValueError('Still must identify exactly one selected frame; specify --stream if ambiguous')
    name=names[0]
    raw=next(c for c in raw_components if name in c['shots'])
    rect=next(c for c in rect_components if name+'.tif' in c['shots'])
    raw_camera=raw['cameras'][raw['shots'][name]['camera']];rect_camera=rect['cameras'][rect['shots'][name+'.tif']['camera']]
    if rect_camera['projection_type']!='perspective':raise ValueError('Renderer requires the native perspective camera')
    w,h=rect_camera['width'],rect_camera['height'];assert w/h==1920/1080
    K=np.array([[rect_camera['focal']*w,0,w/2],[0,rect_camera['focal']*w,h/2],[0,0,1.]])
    native_maps=OUT/'native-rectification-maps.npz'
    grids=np.load(native_maps)
    maps=(grids['x'],grids['y']);assert maps[0].shape==(h,w) and maps[1].shape==(h,w)
    rows=sorted([r for r in json.loads((SELECTION/'rows.json').read_text()) if r['flight']==FLIGHT and r['name'].split('__')[1]==name.split('__')[1] and r['name']+'.tif' in rect['shots']],key=lambda r:r['frame'])
    chosen=next(r for r in rows if r['frame']==STILL)
    times=np.array([r['timestamp'] for r in rows])
    rotations=np.array([cv2.Rodrigues(np.array(rect['shots'][r['name']+'.tif']['rotation']))[0] for r in rows])
    centers=np.array([-R.T@rect['shots'][r['name']+'.tif']['translation'] for R,r in zip(rotations,rows)])
    def pose(t):
        i=int(np.searchsorted(times,t,side='right')-1);assert 0<=i<len(times)-1
        a=float((t-times[i])/(times[i+1]-times[i]));assert 0<=a<=1
        delta=cv2.Rodrigues(rotations[i+1]@rotations[i].T)[0]
        return cv2.Rodrigues(delta*a)[0]@rotations[i],centers[i]*(1-a)+centers[i+1]*a,float(times[i+1]-times[i])
    cap=cv2.VideoCapture(chosen['video_path']);source_fps=cap.get(cv2.CAP_PROP_FPS)
    if source_fps<=0 or abs(source_fps/FPS-round(source_fps/FPS))>1e-6 or FPS>source_fps:raise ValueError('Output fps must divide source fps exactly')
    if abs(START*source_fps-round(START*source_fps))>1e-6:raise ValueError('Start must align to a source video frame')
    if START<times[0] or START+DURATION-1/FPS>=times[-1]:raise ValueError('Clip lies outside the solved camera trajectory')
    cap.set(cv2.CAP_PROP_POS_FRAMES,STILL);ok,original=cap.read();assert ok
    original_rect=cv2.remap(original,*maps,cv2.INTER_LINEAR)
    stored=cv2.imread(str(dataset/'undistorted/images'/(chosen['name']+'.tif')))
    assert stored is not None and stored.shape==original_rect.shape
    reference_difference=np.abs(stored.astype(np.int16)-original_rect.astype(np.int16))
    # Track the difference rather than fitting any transform to make images match.
    rectify_check={'mean_absolute_channel_difference':float(reference_difference.mean()),
                   'median_absolute_channel_difference':float(np.median(reference_difference)),
                   'comparison':'Our video rectification versus original OpenSfM rectified selected frame'}
    renderer=Renderer(SOURCE/'odm_input/odm_texturing/odm_textured_model_geo.obj',OUT/'mesh-cache');index=rows.index(chosen);R,C=rotations[index],centers[index]
    synthetic,mask=renderer.render(R,C,K,w,h)
    csv_path=Path(chosen['video_path']).parent/'_derived_v2'/('gt_'+chosen['stream']+'.csv')
    with csv_path.open() as stream:gt=next(r for r in csv.DictReader(stream) if int(r['FrameNumber'])==STILL)
    gtR=camera_rotations([float(gt['roll_rad'])],[float(gt['pitch_rad'])],[float(gt['yaw_rad'])])[0].T
    gtC=np.array([float(gt[k]) for k in ['easting','northing','altamsl']])-ORIGIN
    gt_synthetic,gtmask=renderer.render(gtR,gtC,K,w,h)
    footer=f'{FLIGHT} | source frame {STILL} | {STILL/source_fps:.3f}s | shared refined calibration | no fitted image alignment'
    for name,im in [('original-raw.png',original),('original-undistorted.png',original_rect),
                    ('render-reconstructed.png',synthetic),('render-gt.png',gt_synthetic),
                    ('still-side-by-side-reconstructed.png',panel([original_rect,synthetic],['Original flight - undistorted','3D reconstruction - solved camera pose'],footer,1280)),
                    ('still-side-by-side-gt.png',panel([original_rect,gt_synthetic],['Original flight - undistorted','3D reconstruction - GT.csv camera prior'],footer,1280)),
                    ('still-three-way.png',panel([original_rect,synthetic,gt_synthetic],['Original flight - undistorted','Render - reconstructed pose','Render - GT.csv pose'],footer,960))]:
        assert cv2.imwrite(str(OUT/'deliverables'/name),im)
    overlay=cv2.addWeighted(original_rect,.5,synthetic,.5,0)
    cv2.imwrite(str(OUT/'deliverables/still-overlay-reconstructed.png'),overlay)
    report={'source':str(SOURCE),'flight':FLIGHT,'video':chosen['video_path'],'gt_csv':str(csv_path),
            'still_frame':STILL,'source_video_fps':source_fps,'still_timestamp_seconds':STILL/source_fps,
            'telemetry_timestamp_seconds':float(gt['TimeUS'])/1e6,
            'rectified_K':K.tolist(),'refined_raw_camera':raw_camera,'renderer':renderer.info,
            'rectification_check':rectify_check,'rectification_maps_sha256':sha(native_maps),
            'native_projection_check':json.loads((OUT/'native-projection-check.json').read_text()),
            'reconstructed_center_local':C.tolist(),'gt_center_local':gtC.tolist(),
            'gt_to_solved_position_difference_m':float(np.linalg.norm(gtC-C)),
            'gt_to_solved_orientation_difference_deg':float(np.degrees(np.linalg.norm(cv2.Rodrigues(gtR@R.T)[0]))),
            'still_rendered_surface_fraction':float(mask.mean()),'gt_rendered_surface_fraction':float(gtmask.mean()),
            'coordinate_convention':dict(mesh_to_global_utm_translation=ORIGIN.tolist(),camera='right/down/forward, world-to-camera R',crs=json.loads((args.run/'deliverables/transform.json').read_text())['crs']),
            'video_pose_policy':'Piecewise linear camera centers, shortest-arc SO(3) interpolation of solved rotations; exact source video frame timestamps; no visual alignment or trajectory smoothing fit',
            'interpretation':'Same-flight reconstructed poses are a renderer/geometry control, not held-out validation. GT.csv is an uncertain camera prior.',
            'new_flight_path_created':False}
    save(OUT,'report.json',report)
    print('Stills ready',json.dumps(report),flush=True)
    # 12 seconds at real time, original 60fps sampled exactly every other source frame.
    first=int(round(START*source_fps));step=int(source_fps/FPS);count=round(DURATION*FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    target=OUT/'deliverables/flight-side-by-side.mp4'
    encoder=['ffmpeg','-y','-hide_banner','-loglevel','error',
             '-f','rawvideo','-pixel_format','bgr24','-video_size','1920x720','-framerate',str(FPS),'-i','pipe:0',
             '-an','-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    log=(OUT/'encode.log').open('w');process=subprocess.Popen(encoder,stdin=subprocess.PIPE,stderr=log)
    # Small plan-view trace drawn from actual solved camera centers; north up.
    lower=centers[:,:2].min(0);upper=centers[:,:2].max(0);scale=min(340/max(upper[0]-lower[0],1),100/max(upper[1]-lower[1],1))
    def xy(c):return (int(32+(c[0]-lower[0])*scale),int(700-(c[1]-lower[1])*scale))
    maxgap=0.;minimum_coverage=1.;began=time.monotonic()
    try:
        for j in range(count):
            frame=first+j*step;timestamp=frame/source_fps
            ok,im=cap.read();assert ok
            if step>1:
                for _ in range(step-1):assert cap.grab()
            assert int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))==frame+step
            im=cv2.remap(im,*maps,cv2.INTER_LINEAR)
            R,C,gap=pose(timestamp);maxgap=max(maxgap,gap)
            render,valid=renderer.render(R,C,np.diag([960/w,540/h,1.])@K,960,540)
            minimum_coverage=min(minimum_coverage,float(valid.mean()))
            canvas=np.full((720,1920,3),(22,19,16),np.uint8)
            canvas[48:588,:960]=cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA)
            canvas[48:588,960:]=render
            text(canvas,'ORIGINAL FLIGHT  /  UNDISTORTED',(20,32),.8)
            text(canvas,'TEXTURED 3D RECONSTRUCTION  /  SOLVED CAMERA PATH',(980,32),.7)
            cv2.polylines(canvas,[np.array([xy(c) for c in centers],np.int32)],False,(93,87,78),1,cv2.LINE_AA)
            clipids=np.flatnonzero((times>=START)&(times<=START+DURATION))
            cv2.polylines(canvas,[np.array([xy(c) for c in centers[clipids]],np.int32)],False,(235,200,60),2,cv2.LINE_AA)
            marker=xy(C);cv2.circle(canvas,marker,5,(100,240,250),-1,cv2.LINE_AA)
            direction=R.T[:,2];norm=np.linalg.norm(direction[:2]);ahead=C.copy();ahead[:2]+=direction[:2]/norm*25
            cv2.arrowedLine(canvas,marker,xy(ahead),(100,240,250),2,cv2.LINE_AA,tipLength=.3)
            text(canvas,'N',(14,613),.45);text(canvas,'Reconstructed trajectory',(28,711),.4)
            text(canvas,f'{FLIGHT}     {timestamp:07.3f}s     SOURCE FRAME {frame:06d}',(430,625),.85)
            text(canvas,'One shared refined camera | Same timestamps | 3D mesh, not an ortho flyover',(430,663),.65)
            text(canvas,'Camera motion interpolated between reconstructed keyframes',(430,694),.55,(170,170,170))
            cv2.rectangle(canvas,(430,707),(1880,711),(65,60,55),-1)
            cv2.rectangle(canvas,(430,707),(430+int(1450*(j+1)/count),711),(235,200,60),-1)
            process.stdin.write(canvas.tobytes())
            if j in [0,count//2,count-1]:cv2.imwrite(str(OUT/f'video-preview-{j:03d}.jpg'),canvas)
            if j%30==0:print(f'Video {j}/{count}, elapsed {time.monotonic()-began:.1f}s, coverage {valid.mean():.3%}',flush=True)
        process.stdin.close();assert process.wait()==0
    finally:
        if process.poll() is None:process.kill();process.wait()
        cap.release();log.close()
    report['video_output']={'path':str(target),'start_source_frame':first,'end_source_frame':first+(count-1)*step,
                            'fps':FPS,'frames':count,'duration_seconds':DURATION,'width':1920,'height':720,
                            'maximum_keyframe_interpolation_gap_seconds':maxgap,
                            'minimum_rendered_surface_fraction':minimum_coverage,'elapsed_seconds':time.monotonic()-began,
                            'encoder_command':encoder}
    save(OUT,'report.json',report)
    (OUT/'deliverables/README.txt').write_text('Original frames are undistorted with the refined shared camera to match the rendered pinhole views. Stills compare both the solved camera pose and unadjusted GT.csv camera prior at the same source frame. Video follows the solved camera trajectory at original source timestamps; see manifest for duration and fps. No fitted image registration or new flight path. Open MP4 directly; PNGs are full still comparisons.\n')
    (OUT/'deliverables/manifest.json').write_text(json.dumps({'report':report,'assets':{p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted((OUT/'deliverables').iterdir()) if p.name!='manifest.json'}},indent=2)+'\n')
    print('All requested stills and synchronized video complete',flush=True)


