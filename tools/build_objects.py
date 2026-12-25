"""Object-first prototypes. Original miniature 3D models with transparent crystal and
front-facing, alpha-tested digits. No external textures or meshes. Run with Python."""
import numpy as np, json, math, struct
from pathlib import Path
from io import BytesIO
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
from scipy.spatial import ConvexHull
from build_universe import ROOT,SHAPES,frame,signed_dist,label_mask,append_array,mesh,embed
PI=np.pi
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def grid_ix(rows,cols):
    i=np.arange(rows*cols).reshape(rows,cols)
    a=i[:-1,:-1].ravel();b=i[1:,:-1].ravel();c=i[1:,1:].ravel();d=i[:-1,1:].ravel()
    return np.stack([a,b,c,a,c,d],axis=-1).reshape(-1)
def rot(ax,ay,az):
    x,y,z=np.radians([ax,ay,az]);c,s=np.cos,np.sin
    return np.array([[c(z),-s(z),0],[s(z),c(z),0],[0,0,1]])@np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])@np.array([[1,0,0],[0,c(x),-s(x)],[0,s(x),c(x)]])
class Model:
    def __init__(self, name):
        self.j={'asset':{'version':'2.0','generator':'Laendra Universe Object Studio'},'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'name':name,'children':[]}],'meshes':[],'materials':[],'buffers':[{'byteLength':0}],'bufferViews':[],'accessors':[],'images':[],'textures':[],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],'extensionsUsed':['KHR_materials_transmission','KHR_materials_ior','KHR_materials_emissive_strength']}
        self.b=bytearray();self.R=rot(38,-19,23);self.S=1.;self.bounds=None
    def mat(self,name,color,metal=0,rough=.4,em=None,strength=1,double=False,**kw):
        m={'name':name,'pbrMetallicRoughness':{'baseColorFactor':list(color)+[1],'metallicFactor':metal,'roughnessFactor':rough},'doubleSided':double}
        if em is not None:
            m['emissiveFactor']=list(em)
            m['extensions']={'KHR_materials_emissive_strength':{'emissiveStrength':strength}}
        m.update(kw);self.j['materials'].append(m);return len(self.j['materials'])-1
    def geo(self,name,p,n,ix,mat,uv=None,colors=None,inside=True):
        p=np.asarray(p).reshape(-1,3);n=np.asarray(n).reshape(-1,3);ix=np.asarray(ix).reshape(-1,3)
        if inside:p=p@self.R.T*self.S;n=n@self.R.T
        # Orient each triangle to its authored normal, including grids with poles.
        cross=np.cross(p[ix[:,1]]-p[ix[:,0]],p[ix[:,2]]-p[ix[:,0]])
        flip=np.sum(cross*n[ix].mean(1),axis=-1)<0
        ix[flip]=ix[flip][:,[0,2,1]]
        mesh(self.j,self.b,name,p,n,ix.reshape(-1),mat,None if uv is None else np.asarray(uv).reshape(-1,2))
        if colors is not None:
            prim=self.j['meshes'][-1]['primitives'][0]
            prim['attributes']['COLOR_0']=append_array(self.j,self.b,np.asarray(colors,dtype='<f4').reshape(-1,3),'VEC3',34962)
    def texture(self,name,im):
        buf=BytesIO();im.save(buf,format='PNG');i=len(self.j['textures']);embed(self.j,self.b,name,buf.getvalue());return i
    def sphere(self,name,r,mat,center=(0,0,0),color=None):
        theta,phi=np.meshgrid(np.linspace(0,PI,49),np.linspace(0,2*PI,97),indexing='ij')
        n=np.stack([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)],-1)
        uv=np.stack([phi/(2*PI),theta/PI],-1)
        self.geo(name,r*n+np.array(center),n,grid_ix(*theta.shape),mat,uv, None if color is None else color(theta,phi))
    def annulus(self,name,r0,r1,z,mat,color=None,warp=0):
        r,a=np.meshgrid(np.linspace(r0,r1,50),np.linspace(0,2*PI,145),indexing='ij')
        h=z+warp*np.sin(a*2+4*r/r1)
        p=np.stack([r*np.cos(a),r*np.sin(a),h],-1);n=np.zeros_like(p);n[...,2]=1
        self.geo(name,p,n,grid_ix(*r.shape),mat,uv=np.stack([a/(2*PI),(r-r0)/(r1-r0)],-1),colors=None if color is None else color(r,a))
    def tube(self,name,points,r,mat,segments=10):
        points=np.array(points,float);t=unit(np.gradient(points,axis=0))
        h=np.broadcast_to([0,0,1],t.shape).copy();h[np.abs(t[:,2])>.95]=[1,0,0]
        u=unit(np.cross(h,t));v=np.cross(t,u)
        a=np.linspace(0,2*PI,segments+1)
        n=u[:,None,:]*np.cos(a)[None,:,None]+v[:,None,:]*np.sin(a)[None,:,None]
        p=points[:,None,:]+r*n
        self.geo(name,p,n,grid_ix(*p.shape[:2]),mat)
    def torus(self,name,r,z,t,mat,tilt=0):
        a=np.linspace(0,2*PI,129)
        p=np.stack([r*np.cos(a),r*np.sin(a)*np.cos(tilt),z+r*np.sin(a)*np.sin(tilt)],-1)
        self.tube(name,p,t,mat,12)
    def cylinder(self,name,r0,r1,z0,z1,mat,steps=48,theta=0):
        a=np.linspace(0,2*PI,steps+1)+theta
        p=np.stack([np.stack([r*np.cos(a),r*np.sin(a),np.full_like(a,z)],-1) for r,z in [(r0,z0),(r1,z1)]])
        n=unit(np.stack([np.cos(a),np.sin(a),np.full_like(a,(r0-r1)/(z1-z0+1e-9))],-1))
        self.geo(name,p,np.stack([n,n]),grid_ix(2,len(a)),mat)
        for r,z,sign in [(r0,z0,-1),(r1,z1,1)]:
            p=np.stack([np.stack([rr*np.cos(a),rr*np.sin(a),np.full_like(a,z)],-1) for rr in [0,r]])
            n=np.zeros_like(p);n[...,2]=sign
            self.geo(name+' cap',p,n,grid_ix(2,len(a)),mat)
    def write(self,path):
        self.b.extend(b'\0'*(-len(self.b)%4));self.j['buffers'][0]['byteLength']=len(self.b)
        blob=json.dumps(self.j,separators=(',',':')).encode();blob+=b' '*(-len(blob)%4)
        path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(blob)+len(self.b))+struct.pack('<II',len(blob),0x4e4f534a)+blob+struct.pack('<II',len(self.b),0x004e4942)+self.b)
def enclosure(m,kind,tint,num):
    shape=SHAPES['d10'];v=np.asarray(shape['vertices'])*90;faces=shape['faces'];vals=shape['faceValues']
    centers=np.array([v[f].mean(0) for f in faces]);inner=np.concatenate([c+(v[f]-c)*.981 for c,f in zip(centers,faces)])
    offsets=np.r_[0,np.cumsum([len(f) for f in faces])];owner=np.repeat(np.arange(len(faces)),[len(f) for f in faces]);hull=ConvexHull(inner)
    # Nearly clear optical glass, not a tinted opaque face. Single-sided to avoid doubling darkness.
    glass=m.mat('Optical crystal shell',tint,rough=.16,alphaMode='BLEND');m.j['materials'][glass]['pbrMetallicRoughness']['baseColorFactor'][3]=.035
    rim=m.mat('Crystal bevel highlights',tint,metal=.1,rough=.16,alphaMode='BLEND');m.j['materials'][rim]['pbrMetallicRoughness']['baseColorFactor'][3]=.30
    # Crystal chamfers share the glass material. No chunky metallic cage.
    S=384;cols=4;rows=3
    atlas=Image.new('RGBA',(cols*S,rows*S));p=[];n=[];uv=[];ix=[]
    for i,f in enumerate(faces):
        c,no,right,up=frame(v,f);a=inner[offsets[i]:offsets[i+1]];q=np.column_stack([(a-c)@right,-(a-c)@up]);lo=q.min(0);hi=q.max(0)
        poly=(q-(lo+hi)/2)*(S-24)/max(hi-lo)+S/2
        yy,xx=np.mgrid[:S,:S];dist=signed_dist(poly,np.stack([xx,yy],-1))
        # Off-center slightly toward the apex, leaving a window onto the centerpiece.
        label=f'{(vals[i]%10)*10:02d}' if kind=='d100' else str(vals[i]%10)
        mask,px=label_mask(label,poly.mean(0)+np.array([0,-S*.245]),np.array([0.,-1.]),S*(.25 if kind=='d100' else .29),dist,10,S)
        outline=(distance_transform_edt(~mask)<=2.0)&~mask
        rgba=np.zeros((S,S,4),np.uint8);rgba[outline]=[8,12,18,255];rgba[mask]=[*num,255]
        atlas.paste(Image.fromarray(rgba),(i%cols*S,i//cols*S))
        off=np.array([i%cols*S,i//cols*S]);base=len(p);p.extend(a);n.extend([no]*len(f));uv.extend((poly+off)/np.array([cols*S,rows*S]))
        for j in range(1,len(f)-1):ix.extend([base,base+j,base+j+1])
    p,n,ix=np.array(p),np.array(n),np.array(ix)
    m.geo('Transparent crystal facets',p*.996,n,ix.copy(),glass,inside=False)
    # Real chamfer triangles from the original collision-matched convex geometry.
    pp=[];nn=[]
    for tri,eq in zip(hull.simplices,hull.equations):
        if len(set(owner[tri]))==1:continue
        pp.extend(inner[tri]*.996);nn.extend([eq[:3]]*3)
    m.geo('Transparent crystal chamfers',pp,nn,np.arange(len(pp)),rim,inside=False)
    tex=m.texture('Front face digits with dark outline',atlas)
    digit=m.mat('Scoring numerals', [1,1,1],rough=.38,alphaMode='MASK',alphaCutoff=.5)
    m.j['materials'][digit]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    m.geo('Front-facing scoring numerals',p,n,ix.copy(),digit,uv,inside=False)
    return v
def blackhole(m):
    hole=m.mat('Event horizon | abyss', [.00005,.00005,.00007],rough=1)
    disk=m.mat('Accretion plasma | luminous outer spiral',[1,1,1],rough=.7,em=[1,1,1],strength=2.0,double=True)
    inner=m.mat('Innermost stable luminous orbit',[1,.35,.025],rough=.5,em=[1,.33,.04],strength=2.4,double=True)
    photon=m.mat('Photon arc | white-hot',[1,.69,.24],rough=.5,em=[1,.58,.15],strength=3.8)
    m.sphere('Supermassive black hole',21,hole)
    def band(r,a):
        spiral=np.clip(.52+.30*np.sin(5*a+1.1*r)+.14*np.sin(13*a-2*r)+.07*np.sin(29*a+4*r),.08,1)
        hot=np.clip((53-r)/30,0,1);c=np.stack([.28+.7*spiral,.055+.52*hot*spiral,.007+.20*hot**2*spiral],-1)
        return np.clip(c,0,1)
    rr,aa=np.meshgrid(np.linspace(23,57,384),np.linspace(0,2*PI,768),indexing='ij')
    cc=band(rr,aa);gradient=np.exp(-(rr-23)/13);cc*= (.12+.88*gradient)[...,None]
    cc=np.clip(cc,0,1);tex=m.texture('Infalling spiral plasma',Image.fromarray(np.uint8(cc*255)))
    m.j['materials'][disk]['pbrMetallicRoughness']['baseColorTexture']={'index':tex};m.j['materials'][disk]['emissiveTexture']={'index':tex}
    m.annulus('Swirling accretion disk',23,57,0,disk,warp=.8)
    m.annulus('White-hot inner accretion band',22.2,25,0,inner,lambda r,a:np.stack([np.ones_like(r),.55+.35*np.cos(a*3)**2,.25*np.ones_like(r)],-1))
    m.torus('Bright lensed photon ring',23,0,1.0,photon)
    # A pair of curved lensed arcs: geometric approximation of the distorted far-side disk.
    for sign in (-1,1):
        a=np.linspace(-.05,PI+.05,96)
        points=np.stack([26*np.cos(a),np.full_like(a,sign*4.5), sign*25*np.sin(a)],-1)
        m.tube('Lensed accretion arc',points,.85,photon)
    # Curving streams falling toward the center, crossing no shell faces.
    for k in range(9):
        a=np.linspace(k*2*PI/9,k*2*PI/9+3.4,95);r=np.linspace(60,27,len(a))
        m.tube('Infalling filament',np.stack([r*np.cos(a),r*np.sin(a),2*np.sin(a*2)],-1),.20,inner,6)
def saturn(m):
    # Actual textured sphere, with atmosphere bands and a broad annular ring system.
    y,x=np.mgrid[0:512,0:1024];lat=y/512;lon=x/1024
    rng=np.random.default_rng(521)
    perturb=gaussian_filter(rng.normal(size=y.shape),[2,7])*7
    bands=np.sin(2*PI*(lat*11+.016*np.sin(lon*21)+perturb*.013))*.093+np.sin(2*PI*lat*31+perturb)*.024
    weather=np.sin(2*PI*(lat*43+.032*np.sin(lon*28)))*.015
    base=np.stack([.86+bands+weather,.67+bands*1.4+weather,.43+bands*1.15+weather],-1)
    tex=m.texture('Saturn atmospheric cloud bands',Image.fromarray(np.uint8(np.clip(base,0,1)*255)))
    planet=m.mat('Ringed giant atmosphere',[1,1,1],rough=.68);m.j['materials'][planet]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    m.sphere('Ringed giant planet',27,planet)
    rings=m.mat('Rock and ice rings',[1,1,1],rough=.72,double=True)
    def ringcolor(r,a):
        variation=.58+.17*np.cos(r*2.9)+.11*np.cos(r*8.9)+.08*np.sin(r*14)
        return np.stack([variation*1.1,variation*.88,variation*.57],-1)
    for lo,hi in [(32.5,36),(37.0,46.0),(49,55),(55.7,59.7)]:
        m.annulus('Planetary rings | separated bands',lo,hi,0,rings,ringcolor)
def machine(m,kind):
    metal=m.mat('Brushed titanium housing',[.17,.24,.32],metal=.8,rough=.27)
    dark=m.mat('Graphite alloy structural members',[.032,.045,.065],metal=.6,rough=.40)
    accent=m.mat('Machined silver contact plates',[.58,.65,.72],metal=.78,rough=.28)
    gold=m.mat('Copper power conduits',[.66,.31,.10],metal=.75,rough=.26)
    violet=m.mat('Antimatter containment plasma',[.49,.11,.9],rough=.23,em=[.40,.07,1],strength=2.8)
    cyan=m.mat('FTL field coils',[.08,.7,1],rough=.23,em=[.03,.65,1],strength=2.6)
    if kind=='d10':
        # Spherical containment chamber; opposed field generators and cage supports.
        m.sphere('Suspended antimatter core',22,violet)
        for z in (-34,34):
            m.cylinder('Eight-sided magnetic confinement endcap',24,32,z-4,z+4,metal,8,PI/8)
            m.torus('Containment coil',23,z-np.sign(z)*5,2.6,cyan)
            m.cylinder('Power coupling',12,12,z+np.sign(z)*3,z+np.sign(z)*11,accent,12)
        for k in range(6):
            a=k*2*PI/6;pts=np.array([[27*np.cos(a),27*np.sin(a),-33],[36*np.cos(a),36*np.sin(a),-22],[36*np.cos(a),36*np.sin(a),22],[27*np.cos(a),27*np.sin(a),33]])
            m.tube('Containment frame',pts,3.5,metal)
            m.tube('Copper coolant pipe',pts*1.025,1,gold)
        m.torus('Equatorial confinement field',31,0,1.6,violet)
        for k in range(3):
            a=np.linspace(0,2*PI,100);p=np.stack([29*np.cos(a),29*np.sin(a),np.zeros_like(a)],-1)@rot(60,k*60,k*60).T
            m.tube('Magnetic flux arc',p,.65,cyan)
    else:
        # Miniature FTL drive: axial compressor, emitter nozzle, large segmented coils.
        m.cylinder('Central warp core',13,13,-42,42,dark,12)
        m.cylinder('Forward acceleration chamber',15,24,24,43,metal,12)
        m.cylinder('Aft engine bell',30,17,-44,-24,metal,16)
        m.cylinder('Bright engine exhaust aperture',19,19,-45,-44,cyan,32)
        m.cylinder('Front focus aperture',12,12,43,44,cyan,24)
        for z,r in [(-25,32),(-9,39),(9,39),(25,32)]:
            m.torus('FTL coil casing',r,z,4.4,metal)
            m.torus('Luminous superconducting coil',r,z,2.6,cyan)
            m.torus('Coil copper conductor',r,z+5,1.0,gold)
        for k in range(4):
            a=2*PI*k/4+PI/4;pts=np.array([[25*np.cos(a),25*np.sin(a),-37],[42*np.cos(a),42*np.sin(a),-12],[42*np.cos(a),42*np.sin(a),12],[22*np.cos(a),22*np.sin(a),39]])
            m.tube('Engine frame rail',pts,3.0,dark)
            m.tube('Power bus',pts*.92,.9,accent)
def build(theme,kind):
    name=theme+'-'+kind;m=Model(name)
    shape=SHAPES['d10'];i=shape['faceValues'].index(7 if kind=='d100' else 6);_,n,right,up=frame(np.array(shape['vertices']),shape['faces'][i]);view=unit(n+right*.27+up*.13);z=unit(view*.51+up*.86+right*.18);x=unit(np.cross(right,z));y=np.cross(z,x);m.R=np.column_stack([x,y,z])
    if theme=='event-horizon':blackhole(m);tint=[.80,.83,.91];num=[255,218,155]
    elif theme=='ringed-giant':saturn(m);tint=[.94,.93,.91];num=[236,245,255]
    else:machine(m,kind);tint=[.81,.94,1];num=[229,253,255]
    enclosure(m,kind,tint,num)
    path=ROOT/'assets'/f'{theme}-object-{kind}.glb';m.write(path);print(path.name,path.stat().st_size)
