"""Build 63 object-first astronomical dice with credited observational textures.
Real maps, telescope images, spacecraft data and scientific illustration are used as
source textures, not claimed to be literal 3D scans. Original geometry and visual
interpretations for hypothetical objects. Requires numpy, scipy, pillow."""
from build_objects import Model,grid_ix,rot,unit,machine
from build_universe import ROOT,SHAPES,SCALE,DESIGNS,COLLECTIONS,frame,signed_dist,label_mask,design_key
from PIL import Image
import numpy as np,math,json
from scipy.ndimage import distance_transform_edt,gaussian_filter,map_coordinates
from scipy.spatial import ConvexHull
from concurrent.futures import ProcessPoolExecutor
PI=np.pi;SRC=ROOT/'assets/astronomy'
def photo(k,maxsize=768):
    im=Image.open(SRC/(k+'.png')).convert('RGB');im.thumbnail((maxsize,maxsize));return im
def texmat(m,k,name,rough=.55,em=0):
    tex=m.texture(k+' | credited astronomical imagery',photo(k))
    mat=m.mat(name,[1,1,1],rough=rough,em=[1,1,1] if em else None,strength=em or 1)
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    if em:m.j['materials'][mat]['emissiveTexture']={'index':tex}
    return mat
def sphere(m,k,r=49,em=0):
    mat=texmat(m,k,k.title()+' | mapped globe',.6,em);m.sphere(k.title()+' globe',r,mat)
def saturn(m):
    sphere(m,'saturn',29)
    ring=Image.open(SRC/'saturn-ring.png').convert('RGBA')
    # The source is a radial band atlas; compress to a single radial profile, retaining the alpha data.
    a=np.asarray(ring);line=a[a.shape[0]//2]
    # annulus UV v runs from inner to outer; make radial profile the image vertical dimension
    im=Image.fromarray(np.repeat(line[:,None,:],16,axis=1)).resize((16,512),Image.Resampling.LANCZOS)
    tex=m.texture('Saturn ring radial texture (Solar System Scope)',im)
    mat=m.mat('Saturn | photographed ring bands',[1,1,1],rough=.65,double=True,alphaMode='BLEND')
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    m.annulus('Ringed planet | separate 3D rings',34,62,0,mat)
def bh(m):
    # The supplied NASA frame shows an edge-on, gravitationally warped image.
    # Derive the emitted light profile by sampling its bright lensed disk, and
    # apply to a spatial disk and broad curved lens profile. Lens mesh is a
    # visual approximation rather than a general-relativistic ray tracer.
    im=np.asarray(photo('blackhole',1024),dtype=float)/255
    h,w=im.shape[:2]
    # Sample the bright curved upper arc along a radial line; preserve the
    # actual bright/dark banding and warm color of the simulation.
    line=im[int(.17*h):int(.34*h),w//2-3:w//2+4].mean(1)[::-1]
    line=np.array(Image.fromarray(np.uint8(line[:,None,:]*255)).resize((1,256),Image.Resampling.BILINEAR))[:,0]/255.
    r,a=np.meshgrid(np.linspace(0,1,256),np.linspace(0,2*PI,512),indexing='ij')
    ix=np.clip(np.int32(255*(r+.025*np.sin(a*4+r*16))),0,255)
    cc=line[ix]*(.70+.30*np.cos(a+.65))[...,None]*(1-.52*r[...,None])
    im2=Image.fromarray(np.uint8(np.clip(cc,0,1)*255))
    tex=m.texture('NASA lensing simulation | reconstructed radial plasma bands',im2)
    disk=m.mat('NASA accretion disk | glowing plasma',[1,1,1],rough=.72,em=[1,1,1],strength=2.1,double=True)
    m.j['materials'][disk]['pbrMetallicRoughness']['baseColorTexture']={'index':tex};m.j['materials'][disk]['emissiveTexture']={'index':tex}
    dark=m.mat('Event horizon | light absorbing shadow',[.0001,.0001,.0001],rough=1)
    m.sphere('Central supermassive black hole',20,dark)
    m.annulus('3D accretion disk | NASA sampled radial bands',21,63,0,disk,warp=.4)
    # Curved far-side and near-side lensed bands: two annular arcs in a meridian plane.
    # Match the NASA profile using full-width bands; taper to the disk near the equator.
    for side in [-1,1]:
        r,a=np.meshgrid(np.linspace(21,36 if side>0 else 31,40),np.linspace(0,PI,129),indexing='ij')
        x=r*np.cos(a);z=side*r*np.sin(a);y=side*(3+4*np.sin(a))
        p=np.stack([x,y,z],-1);n=np.zeros_like(p);n[...,1]=side
        m.geo('Curved lensed far-side plasma' if side>0 else 'Curved lensed underside plasma',p,n,grid_ix(*r.shape),disk,np.stack([a/PI,(r-21)/(15 if side>0 else 10)],-1))
    rim=m.mat('Photon ring | narrow hot glow',[1,.24,.005],rough=.45,em=[1,.18,.002],strength=3.3)
    a=np.linspace(0,2*PI,129);m.tube('Photon ring',np.stack([20.8*np.cos(a),np.zeros_like(a),20.8*np.sin(a)],-1),.35,rim,8)
    # Thin, dim material streams converge inward, not uniform rings.
    for k in range(6):
        a=np.linspace(k*2*PI/6,k*2*PI/6+2.8,80);r=np.linspace(65,30,len(a))
        m.tube('Spiraling infall',np.stack([r*np.cos(a),r*np.sin(a),.7*np.sin(a*3)],-1),.13,rim,6)
def cloud(m,k,mode):
    # Layered, curved internal cloud surfaces. Actual telescope image on every
    # layer, with a vignetted opacity rather than a hard rectangular boundary.
    im=photo(k,720);im=im.resize((640,640),Image.Resampling.LANCZOS)
    a=np.asarray(im)/255.;yy,xx=np.mgrid[-1:1:640j,-1:1:640j];r=np.sqrt(xx*xx+yy*yy)
    fade=np.clip((1-r)/.35,0,1);lum=a.max(2)
    alpha=np.clip((lum-.06)*1.55,0,1)*fade
    if mode=='cloud':alpha*=.85
    rgba=np.dstack([a,alpha]);tex=m.texture(k+' | observation-derived cloud texture',Image.fromarray(np.uint8(rgba*255)))
    mat=m.mat(k+' | translucent nebular filaments',[1,1,1],rough=.75,em=[1,1,1],strength=1.45,double=True,alphaMode='BLEND')
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex};m.j['materials'][mat]['emissiveTexture']={'index':tex}
    u,v=np.meshgrid(np.linspace(-1,1,24),np.linspace(-1,1,24));uv=np.stack([(u+1)/2,(v+1)/2],-1)
    for i,deg in enumerate([0,64,128]):
        # Curved layers rather than a photograph on the die's exterior.
        px=u*47;py=v*44;pz=7*np.sin(2.8*u)*np.cos(3.1*v)+(i-1)*3
        p=np.stack([px,pz,py],-1)@rot(0,0,deg).T;n=np.zeros_like(p);n[...,1]=1;n=n@rot(0,0,deg).T
        m.geo('Observed cloud layer '+str(i+1),p,n,grid_ix(*u.shape),mat,uv)
    # Sparse central stars rendered as genuine tiny emissive octahedral meshes, not numerals.
    star=m.mat('Embedded stellar points',[.72,.88,1],rough=.7,em=[.72,.88,1],strength=3.2)
    rng=np.random.default_rng(741 if mode=='cloud' else 742)
    ps=[];ns=[];ids=[];octv=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    faces=ConvexHull(octv).simplices
    for i in range(24):
        q=unit(rng.normal(size=3))*rng.uniform(5,43);rr=rng.uniform(.28,.8);base=len(ps);ps.extend(q+octv*rr);ns.extend(octv);ids.extend((faces+base).ravel())
    m.geo('Stars in the cloud',ps,ns,ids,star)
    if mode=='pulsar':
        core=m.mat('Pulsar | neutron star',[.9,.94,1],rough=.4,em=[.55,.8,1],strength=5)
        m.sphere('Central neutron star',4.1,core)
        for sign in (-1,1):m.tube('Pulsar beam',np.array([[0,0,sign*4],[3,3,sign*32],[6,5,sign*48]]),.9,core)
def asteroid(m,comet=False):
    # Bennu imagery supplies authentic surface detail; topology is an original
    # irregular rubble-pile approximation, not a claimed spacecraft shape model.
    im=photo('bennu',768);a=np.asarray(im);h,w=a.shape[:2]
    # sample interior rock region without silhouetted background, map onto the full surface
    crop=im.crop((int(w*.28),int(h*.26),int(w*.75),int(h*.73))).resize((768,384))
    tex=m.texture('Bennu spacecraft mosaic | cropped surface material',crop)
    mat=m.mat('Carbonaceous rock from observed Bennu surface',[1,1,1],rough=.93)
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    th,ph=np.meshgrid(np.linspace(0,PI,34),np.linspace(0,2*PI,65),indexing='ij')
    n=np.stack([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)],-1)
    rr=(22 if comet else 39)*(1+.14*np.sin(5*th)*np.cos(3*ph)+.075*np.cos(11*ph+8*th)+.06*np.sin(7*ph-14*th))
    p=n*rr[...,None];p[...,0]*=1.12;p[...,2]*=.87
    if comet:p[...,0]-=27
    uv=np.stack([ph/(2*PI),th/PI],-1)
    m.geo('Irregular rocky nucleus' if comet else 'Bennu-inspired rubble pile',p,n,grid_ix(*th.shape),mat,uv)
    if comet:
        # NEOWISE infrared composite provides the false-color dust texture.
        ca=np.asarray(photo('comet',480),dtype=float)/255
        ca=np.clip(ca*1.3,0,1);y,x=np.mgrid[-1:1:complex(0,ca.shape[0]),0:1:complex(0,ca.shape[1])]
        alpha=np.exp(-((y/(.35+.55*x))**2)*3)*(1-x)**.7*ca.max(2)
        rgba=np.dstack([ca,alpha]);t=m.texture('NEOWISE infrared tail',Image.fromarray(np.uint8(np.clip(rgba,0,1)*255)))
        tail=m.mat('Comet dust | observed IR colors',[1,1,1],rough=.8,em=[.7,.8,1],strength=1.7,double=True,alphaMode='BLEND')
        m.j['materials'][tail]['pbrMetallicRoughness']['baseColorTexture']={'index':t};m.j['materials'][tail]['emissiveTexture']={'index':t}
        u,v=np.meshgrid(np.linspace(0,1,30),np.linspace(-1,1,20));p=np.stack([-10+68*u,(9+16*u)*v,np.zeros_like(u)],-1);n=np.zeros_like(p);n[...,2]=1
        for tilt in [0,PI/2,PI/4]:
            R=rot(np.degrees(tilt),0,0);m.geo('Dust and gas plume',p@R.T,n@R.T,grid_ix(*u.shape),tail,np.stack([u,(v+1)/2],-1))
    else:
        # Additional independent rocky fragments around the main object.
        for c,r in [([49,4,-8],5),([-48,13,7],7),([3,46,16],4.7)]:m.sphere('Orbiting rock fragment',r,mat,c)
def ice(m):
    sphere(m,'ice',43)
    plume=m.mat('Cryovolcanic plume | vapor',[.26,.78,1],rough=.7,em=[.07,.32,.55],strength=.8)
    rng=np.random.default_rng(314)
    for i in range(15):
        a=rng.uniform(0,2*PI);r=rng.uniform(1,13);h=rng.uniform(7,17);z=np.linspace(41,41+h,16)
        p=np.column_stack([(r+(z-41)*.25)*np.cos(a),(r+(z-41)*.25)*np.sin(a),-z])
        m.tube('Ice vent plume',p,.18,plume,6)
def lava(m):
    # 55 Cancri e is not resolved imagery. Use actual published concept
    # as color input, supplemented by original emissive lava fissures.
    a=np.asarray(photo('lava',768),dtype=float)/255;h,w=a.shape[:2]
    # Extract colors from actual visualization and use them to texture
    # a fictional molten globe; no assertion of true surface geography.
    yy,xx=np.mgrid[0:384,0:768];u=xx/768*2*PI;v=yy/384*PI
    coords=np.stack([np.sin(v)*np.cos(u),np.sin(v)*np.sin(u),np.cos(v)],-1)
    x,y,z=np.moveaxis(coords,-1,0)
    warped=coords+.06*np.stack([np.sin(y*17+z*11),np.sin(z*19+x*13),np.sin(x*15+y*9)],-1)
    rng=np.random.default_rng(55);seeds=rng.normal(size=(48,3));seeds/=np.linalg.norm(seeds,axis=1)[:,None]
    d0=np.full(x.shape,np.inf);d1=d0.copy()
    for seed in seeds:
        d=np.linalg.norm(warped-seed,axis=-1);d1=np.minimum(d1,np.maximum(d0,d));d0=np.minimum(d0,d)
    cracks=np.exp(-((d1-d0)/.024)**2)
    io=photo('io',1024).convert('L');io=io.crop((int(io.width*.20),int(io.height*.20),int(io.width*.80),int(io.height*.80))).resize((768,384))
    stone=np.asarray(io,dtype=float)/255;stone=np.clip((stone-np.percentile(stone,5))/(np.percentile(stone,95)-np.percentile(stone,5)+.001),0,1)
    sample=a.reshape(-1,3);hot=sample[(sample[:,0]>.38)&(sample[:,0]>sample[:,1]*1.3)]
    hi=np.maximum(np.percentile(hot,85,axis=0),[.85,.25,.025]) if len(hot) else [1,.35,.06]
    base=np.array([.055,.027,.022])+stone[...,None]*np.array([.21,.12,.08])
    color=(1-cracks[...,None])*base+cracks[...,None]*hi
    tex=m.texture('NASA Io terrain and 55 Cancri e concept palette | reconstructed fissures',Image.fromarray(np.uint8(np.clip(color,0,1)*255)))
    em=m.texture('Original glowing magma fissures',Image.fromarray(np.uint8(np.clip(cracks[...,None]*np.array(hi),0,1)*255)))
    mat=m.mat('Molten exoplanet | illustrated surface',[1,1,1],rough=.7,em=[1,1,1],strength=1.5)
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':tex};m.j['materials'][mat]['emissiveTexture']={'index':em}
    m.sphere('Fictional lava globe',48,mat)
def rogue(m):
    # Actual scientific illustration, projected onto a fictive globe.
    im=photo('rogue',768);crop=im.crop((int(im.width*.455),int(im.height*.43),int(im.width*.50),int(im.height*.52))).resize((768,384))
    t=m.texture('NASA rogue-planet illustration | adapted color map',crop)
    mat=m.mat('Illustrated rogue planet',[.62,.75,1],rough=.65,em=[.04,.06,.13],strength=.7)
    m.j['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']={'index':t}
    m.sphere('Free-floating planet | imagined surface',48,mat)
def ship(m,kind):
    if kind in ['d10','d100']:return machine(m,kind)
    metal=m.mat('Titanium shell',[.25,.31,.38],metal=.73,rough=.25)
    dark=m.mat('Carbon composite',[.036,.06,.085],metal=.45,rough=.47)
    silver=m.mat('Machined alloy',[.61,.72,.79],metal=.8,rough=.32)
    blue=m.mat('Active blue system',[.05,.48,1],rough=.28,em=[.04,.54,1],strength=2.4)
    green=m.mat('Navigation instrumentation',[.045,.78,.52],rough=.29,em=[.03,.8,.42],strength=2.2)
    gold=m.mat('Amber control lights',[.95,.53,.09],rough=.28,em=[1,.36,.04],strength=1.75)
    if kind=='d4': # navigation gyroscope
        m.sphere('Inertial navigation core',15,dark);m.torus('Gyroscope frame',31,0,3,metal)
        for t in [PI/2,PI/4]:m.torus('Gyroscope inner ring',25,0,2.4,silver,t);m.torus('Navigation alignment light',19,0,1.2,green,t)
    elif kind=='d6': # hull armor module
        for i,z in enumerate([-23,-8,8,23]):
            m.cylinder('Composite armor plate',30+i%2*3,30+i%2*3,z-5,z+5,metal if i%2==0 else dark,6,PI/6)
        for a in np.linspace(0,2*PI,6,endpoint=False):
            m.tube('Armor retention bolt',[[23*np.cos(a),23*np.sin(a),-34],[23*np.cos(a),23*np.sin(a),34]],2.1,silver)
    elif kind=='d8': # shield generator
        m.sphere('Shield power crystal',16,blue)
        for t in [0,PI/2,PI/4,-PI/4]:
            m.torus('Shield projector coil',29,0,3.1,metal,t);m.torus('Glowing field loop',33,0,.8,blue,t)
    elif kind=='d12': # sensor dish
        r,a=np.meshgrid(np.linspace(0,34,18),np.linspace(0,2*PI,72),indexing='ij');z=r*r/70-12
        p=np.stack([r*np.cos(a),r*np.sin(a),z],-1);n=unit(np.stack([-2*r*np.cos(a)/70,-2*r*np.sin(a)/70,np.ones_like(r)],-1))
        m.geo('Parabolic sensor reflector',p,n,grid_ix(*r.shape),silver);m.torus('Sensor rim',34,4,1.6,green)
        m.cylinder('Scanner mast',5,6,-38,-12,metal);m.cylinder('Receiver',5,3,0,26,dark);m.sphere('Sensor receiver',5,green,(0,0,25))
        for i in range(3):
            a=i*2*PI/3;m.tube('Dish feed support',[[30*np.cos(a),30*np.sin(a),1],[0,0,23]],1.8,metal)
    else: # command computer mainframe
        for z,r in [(-25,32),(-11,38),(4,39),(20,35)]:
            m.cylinder('Command processor deck',r,r,z,z+8,dark,8,PI/8);m.torus('Processor piping',r-3,z+4,1.4,gold)
        for a in np.linspace(0,2*PI,8,endpoint=False):
            m.tube('Command power rails',[[34*np.cos(a),34*np.sin(a),-25],[34*np.cos(a),34*np.sin(a),27]],2.5,silver)
            for z in [-16,0,16]:m.sphere('Status light',2.6,green,(35*np.cos(a),35*np.sin(a),z))
        m.cylinder('Command optical display',15,15,27,31,blue,8)
def enclosure(m,kind,tint,num):
    shape=SHAPES['d10' if kind=='d100' else kind];v=np.array(shape['vertices'])*100*SCALE[kind];faces=shape['faces'];vals=shape['faceValues'];centers=np.array([v[f].mean(0) for f in faces]);inner=np.concatenate([c+(v[f]-c)*.984 for c,f in zip(centers,faces)])
    offsets=np.r_[0,np.cumsum([len(f) for f in faces])];owner=np.repeat(np.arange(len(faces)),[len(f) for f in faces]);hull=ConvexHull(inner)
    glass=m.mat('Optical crystal shell',tint,rough=.12,alphaMode='BLEND');m.j['materials'][glass]['pbrMetallicRoughness']['baseColorFactor'][3]=.035
    rim=m.mat('Crystal bevel highlights',tint,metal=.1,rough=.15,alphaMode='BLEND');m.j['materials'][rim]['pbrMetallicRoughness']['baseColorFactor'][3]=.30
    S=384;cols=math.ceil(math.sqrt(len(faces)));rows=math.ceil(len(faces)/cols);atlas=Image.new('RGBA',(cols*S,rows*S));p=[];n=[];uv=[];ix=[];audit=[]
    for i,f in enumerate(faces):
        c,no,right,up=frame(v,f);a=inner[offsets[i]:offsets[i+1]];q=np.column_stack([(a-c)@right,-(a-c)@up]);lo=q.min(0);hi=q.max(0);poly=(q-(lo+hi)/2)*(S-24)/max(hi-lo)+S/2
        yy,xx=np.mgrid[:S,:S];dist=signed_dist(poly,np.stack([xx,yy],-1));center=poly.mean(0);mask=np.zeros((S,S),bool);labels=[]
        if kind=='d4':
            vertexvals={next(j for j in range(4) if j not in ff):val for ff,val in zip(faces,vals)}
            for j,vi in enumerate(f):
                u=unit(poly[j]-center);loc=center+(poly[j]-center)*.56
                mm,px=label_mask(str(vertexvals[vi]),loc,u,S*.22,dist,13,S);assert not (mask&mm).any();mask|=mm;labels.append({'label':str(vertexvals[vi]),'vertex':vi,'font_px':px})
        else:
            label=f'{(vals[i]%10)*10:02d}' if kind=='d100' else str(vals[i]%10) if kind=='d10' else str(vals[i]);offset={'d6':.24,'d8':.13,'d10':.245,'d100':.245,'d12':.21,'d20':.13}[kind]
            target={'d6':.39,'d8':.33,'d10':.29,'d100':.25,'d12':.35,'d20':.31}[kind]
            mask,px=label_mask(label,center+np.array([0,-S*offset]),np.array([0.,-1.]),S*target,dist,12,S);labels.append({'label':label,'font_px':px})
        outline=(distance_transform_edt(~mask)<=2.7)&~mask;rgba=np.zeros((S,S,4),np.uint8);rgba[outline]=[7,11,15,255];rgba[mask]=[*num,255];atlas.paste(Image.fromarray(rgba),(i%cols*S,i//cols*S));audit.append({'face':i,'value':vals[i],'labels':labels})
        off=np.array([i%cols*S,i//cols*S]);base=len(p);p.extend(a);n.extend([no]*len(f));uv.extend((poly+off)/[cols*S,rows*S])
        for j in range(1,len(f)-1):ix.extend([base,base+j,base+j+1])
    p,n,ix=np.array(p),np.array(n),np.array(ix);m.geo('Transparent crystal facets',p*.996,n,ix.copy(),glass,inside=False)
    pp=[];nn=[]
    for tri,eq in zip(hull.simplices,hull.equations):
        if len(set(owner[tri]))==1:continue
        pp.extend(inner[tri]*.996);nn.extend([eq[:3]]*3)
    m.geo('Transparent crystal chamfers',pp,nn,np.arange(len(pp)),rim,inside=False)
    tex=m.texture('Scoring numerals | outlined face-only atlas',atlas);digit=m.mat('Scoring numerals',[1,1,1],rough=.38,alphaMode='MASK',alphaCutoff=.5);m.j['materials'][digit]['pbrMetallicRoughness']['baseColorTexture']={'index':tex}
    m.geo('Front-facing scoring numerals',p,n,ix.copy(),digit,uv,inside=False)
    return {'faceValues':vals,'baseScale':SCALE[kind],'atlas':[cols,rows],'tileSize':S,'faces':audit}
def fit_interior(m,v):
    eq=ConvexHull(v).equations;norm=eq[:,:3];lim=-eq[:,3]
    visited=set();maximum=0
    for mesh in m.j['meshes']:
        for prim in mesh['primitives']:
            ai=prim['attributes']['POSITION']
            if ai in visited:continue
            visited.add(ai);a=m.j['accessors'][ai];bv=m.j['bufferViews'][a['bufferView']]
            p=np.frombuffer(m.b,dtype='<f4',count=a['count']*3,offset=bv['byteOffset']).reshape(-1,3)
            maximum=max(maximum,float(np.max((p@norm.T)/lim)))
            del p
    factor=min(2.4,.92/maximum)
    for ai in visited:
        a=m.j['accessors'][ai];bv=m.j['bufferViews'][a['bufferView']]
        p=np.frombuffer(m.b,dtype='<f4',count=a['count']*3,offset=bv['byteOffset']).reshape(-1,3)
        p*=factor;a['min']=p.min(0).tolist();a['max']=p.max(0).tolist();del p
    return factor
def build(job):
    theme,kind=job;name=design_key(theme,kind);m=Model(theme+'-'+kind)
    shape=SHAPES['d10' if kind=='d100' else kind];v=np.array(shape['vertices'])*SCALE[kind]*100
    # All interior objects scaled using the inradius. Use fuller utilization for spherical planets.
    hull=ConvexHull(v);inradius=-hull.equations[:,3].max();m.S=inradius/66*.94
    if name in ['mercury','venus','mars','earth','neptune','jupiter','rogue','lava','ice']:m.S=inradius/60*.95
    f=shape['faces'][shape['faceValues'].index({'d4':2,'d6':6,'d8':8,'d10':6,'d100':7,'d12':12,'d20':20}[kind])]
    _,n,right,up=frame(v,f);view=unit(n+right*.27+up*.13)
    z=unit(view*(.14 if name=='blackhole' else .51)+up*.86+right*.16);x=unit(right-z*np.dot(right,z));y=np.cross(z,x);m.R=np.column_stack([x,y,z])
    if name=='blackhole':bh(m)
    elif name=='saturn':saturn(m)
    elif name in ['mercury','venus','mars','earth','neptune','jupiter']:sphere(m,name,51)
    elif name=='nebula':cloud(m,'nebula','cloud')
    elif name=='supernova':cloud(m,'crab','remnant')
    elif name=='pulsar':cloud(m,'pulsar','pulsar')
    elif name=='asteroid':asteroid(m)
    elif name=='comet':asteroid(m,True)
    elif name=='ice':ice(m)
    elif name=='lava':lava(m)
    elif name=='rogue':rogue(m)
    elif theme=='starship-systems':ship(m,kind)
    else:raise ValueError(name)
    tint=[.83,.91,1] if name not in ('saturn','lava','blackhole') else [.98,.94,.86]
    num=[255,222,159] if name in ('blackhole','lava') else [239,249,255]
    fit=fit_interior(m,v)
    audit=enclosure(m,kind,tint,num)
    audit["interiorFitMultiplier"]=fit
    fn=ROOT/'assets'/f'{theme}-{kind}.glb';m.write(fn);print(fn.name,fn.stat().st_size,flush=True)
    return theme+'-'+kind,dict(audit,motif=name)
if __name__=='__main__':
    import sys
    keys=set(sys.argv[1:]);jobs=[(t,k) for t in COLLECTIONS for k in SCALE if not keys or t+'-'+k in keys]
    path=ROOT/'tools/astronomy-audit.json';report=json.loads(path.read_text()) if keys and path.exists() else {}
    with ProcessPoolExecutor(max_workers=6) as p:report.update(dict(p.map(build,jobs)))
    path.write_text(json.dumps(report,indent=2)+'\n')
