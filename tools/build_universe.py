"""Build 63 original Universe dice using procedural artwork and established scoring geometry.
Requires Python 3, NumPy, SciPy and Pillow. No external art or textures.
Depth effects are baked into surface maps, keeping scoring numerals opaque.
"""
from pathlib import Path
from io import BytesIO
from concurrent.futures import ProcessPoolExecutor
import json,math,struct,os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, distance_transform_edt, zoom
from scipy.spatial import ConvexHull

ROOT=Path(__file__).resolve().parents[1]
SHAPES=json.loads((ROOT/'tools/universe-shapes.json').read_text())
SCALE={'d4':1.2,'d6':.9,'d8':1.,'d10':.9,'d100':.9,'d12':.9,'d20':1.}

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf'
if not Path(FONT).exists():FONT='DejaVuSans-Bold.ttf'
def unit(a):return a/np.linalg.norm(a)
def clamp(x):return np.clip(x,0.,1.)
def mix(a,b,m):return a*(1-m[...,None])+np.asarray(b)*m[...,None]
def signed_dist(poly,xy):
    c=poly.mean(0);res=np.full(xy.shape[:-1],np.inf)
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        d=unit(b-a);n=np.array([-d[1],d[0]])
        if (c-a)@n<0:n=-n
        res=np.minimum(res,(xy-a)@n)
    return res

def bez(a,b,c,d,N=32):
    t=np.linspace(0.,1.,N)[:,None]
    return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d

def frame(verts,face):
    pts=verts[face];c=pts.mean(0)
    n=unit(np.cross(pts[1]-pts[0],pts[2]-pts[0]))
    if n@c<0:n=-n
    if len(face)==4 and np.ptp(np.linalg.norm(pts-c,axis=1))<1e-6:
        up=unit((pts[0]+pts[1])/2-c)
    elif len(face)==4:up=unit(pts[np.argmax(np.linalg.norm(pts-c,axis=1))]-c)
    else:up=unit(pts[0]-c)
    return c,n,np.cross(up,n),up

def label_mask(txt,c,up,target,dist,clearance,S):
    for px in range(round(target),round(38*S/512),-3):
        fnt=ImageFont.truetype(FONT,px)
        x0,y0,x1,y1=fnt.getbbox(txt);w=x1-x0;h=y1-y0
        im=Image.new('L',(S,S));d=ImageDraw.Draw(im)
        d.text((float(c[0]-w/2-x0),float(c[1]-h/2-y0)),txt,font=fnt,fill=255)
        if txt in ('6','9'):
            r=max(2,px*.020)
            d.ellipse((c[0]+w/2+1.5*r,c[1]+h/2-1.3*r,c[0]+w/2+3.5*r,c[1]+h/2+.7*r),fill=255)
        angle=math.degrees(math.atan2(-up[0],-up[1]))
        if abs(angle)>1e-6:im=im.rotate(angle,resample=Image.Resampling.BICUBIC,center=tuple(c))
        m=np.asarray(im)>96
        if m.any() and dist[m].min()>clearance:
            return m,px
    raise RuntimeError(f'Does not fit: {txt}')


# Palette, material, and motif assignments. The deluxe sets genuinely vary each die.
DESIGNS={
 'nebula':dict(c0=[8,10,39],c1=[69,32,149],accent=[237,65,173],num=[233,249,255],edge=[.16,.19,.26,1]),
 'blackhole':dict(c0=[2,3,10],c1=[20,9,21],accent=[255,155,37],num=[255,210,110],edge=[.12,.13,.17,1]),
 'saturn':dict(c0=[67,31,10],c1=[193,135,55],accent=[251,217,152],num=[12,12,19],edge=[.55,.47,.29,1]),
 'asteroid':dict(c0=[23,25,29],c1=[107,112,119],accent=[162,102,55],num=[239,243,248],edge=[.29,.32,.35,1]),
 'ice':dict(c0=[18,64,125],c1=[155,213,241],accent=[87,210,255],num=[5,18,50],edge=[.58,.65,.73,1]),
 'lava':dict(c0=[12,7,7],c1=[58,30,21],accent=[255,85,9],num=[255,221,115],edge=[.20,.16,.12,1]),
 'mercury':dict(c0=[37,28,27],c1=[142,125,113],accent=[212,192,159],num=[247,248,255],edge=[.35,.40,.44,1]),
 'venus':dict(c0=[77,39,12],c1=[220,157,58],accent=[255,226,154],num=[21,19,23],edge=[.35,.40,.44,1]),
 'mars':dict(c0=[59,18,7],c1=[191,75,31],accent=[229,138,66],num=[252,240,203],edge=[.35,.40,.44,1]),
 'earth':dict(c0=[2,22,70],c1=[10,104,172],accent=[105,176,67],num=[245,251,255],edge=[.35,.40,.44,1]),
 'neptune':dict(c0=[9,25,86],c1=[29,90,202],accent=[124,196,247],num=[239,251,255],edge=[.35,.40,.44,1]),
 'jupiter':dict(c0=[71,32,14],c1=[182,119,78],accent=[244,224,183],num=[19,15,22],edge=[.35,.40,.44,1]),
 'pulsar':dict(c0=[7,11,33],c1=[20,45,90],accent=[90,225,254],num=[231,253,255],edge=[.12,.15,.20,1]),
 'comet':dict(c0=[5,16,33],c1=[26,63,102],accent=[104,222,255],num=[238,250,255],edge=[.12,.15,.20,1]),
 'rogue':dict(c0=[9,10,21],c1=[57,23,91],accent=[112,45,166],num=[228,200,255],edge=[.12,.15,.20,1]),
 'supernova':dict(c0=[21,6,28],c1=[112,28,89],accent=[255,157,61],num=[255,239,194],edge=[.12,.15,.20,1]),
 'nav':dict(c0=[4,13,22],c1=[20,49,61],accent=[84,255,198],num=[198,255,241],edge=[.34,.40,.47,1]),
 'armor':dict(c0=[23,32,41],c1=[123,141,157],accent=[249,174,50],num=[238,247,255],edge=[.34,.40,.47,1]),
 'shield':dict(c0=[4,19,43],c1=[35,89,144],accent=[78,211,255],num=[236,253,255],edge=[.34,.40,.47,1]),
 'antimatter':dict(c0=[12,9,26],c1=[68,29,114],accent=[162,98,255],num=[241,239,255],edge=[.34,.40,.47,1]),
 'hyperspace':dict(c0=[2,12,29],c1=[10,54,116],accent=[31,211,255],num=[205,253,255],edge=[.34,.40,.47,1]),
 'sensor':dict(c0=[5,20,29],c1=[14,68,71],accent=[81,255,198],num=[213,255,239],edge=[.34,.40,.47,1]),
 'command':dict(c0=[15,20,33],c1=[44,61,86],accent=[252,181,64],num=[255,246,214],edge=[.34,.40,.47,1]),
}
COLLECTIONS={
 'stellar-nursery':dict(title='Stellar Nursery',design='nebula'),
 'event-horizon':dict(title='Event Horizon',design='blackhole'),
 'ringed-giant':dict(title='Ringed Giant',design='saturn'),
 'asteroid-belt':dict(title='Asteroid Belt',design='asteroid'),
 'cryovolcanic-moon':dict(title='Cryovolcanic Moon',design='ice'),
 'molten-exoplanet':dict(title='Molten Exoplanet',design='lava'),
 'grand-tour':dict(title='Grand Tour',design=dict(zip(SCALE,['mercury','venus','mars','earth','saturn','neptune','jupiter'])),edge=[.46,.50,.55,1]),
 'wonders-of-the-cosmos':dict(title='Wonders of the Cosmos',design=dict(zip(SCALE,['pulsar','asteroid','comet','nebula','blackhole','rogue','supernova'])),edge=[.13,.16,.22,1]),
 'starship-systems':dict(title='Starship Systems',design=dict(zip(SCALE,['nav','armor','shield','antimatter','hyperspace','sensor','command'])),edge=[.38,.44,.50,1]),
}
for t in COLLECTIONS.values():
    if isinstance(t['design'],str):t['edge']=DESIGNS[t['design']]['edge']
def design_key(theme,kind):
    d=COLLECTIONS[theme]['design'];return d if isinstance(d,str) else d[kind]
def design_for(theme,kind):return DESIGNS[design_key(theme,kind)]
PLANETS={'saturn','mercury','venus','mars','earth','neptune','jupiter','rogue'}
SPACE={'nebula','blackhole','pulsar','comet','supernova'}|PLANETS
TECH={'nav','armor','shield','antimatter','hyperspace','sensor','command'}

def tile_maps(theme,kind,face_i,poly,vals,faces,S,rng):
    name=design_key(theme,kind);t=DESIGNS[name]
    scl=S/512.;yy,xx=np.mgrid[:S,:S];xy=np.stack([xx,yy],axis=-1)
    dist=signed_dist(poly,xy);c=poly.mean(0)
    x=(xx-c[0])/S;y=(yy-c[1])/S
    r=np.hypot(x,y);angle=np.arctan2(y,x)
    def noise(n,m=None):
        m=n if m is None else m
        a=rng.normal(size=(n,m));b=zoom(a,(S/n,S/m),order=1)[:S,:S]
        return b/(b.std()+1e-8)
    lo=noise(7);mid=noise(19);fine=noise(48);grain=noise(95)
    cloud=clamp(.45+.23*lo+.15*mid+.07*fine)
    rgb=mix(np.array(t['c0'],float),t['c1'],cloud)
    # Every face has a unique seeded surface, shared palette and visual motif.
    light=np.zeros_like(r);height=np.zeros_like(r);rough=np.full_like(r,116.);metalness=np.full_like(r,16.)
    if name in SPACE:
        # Stars carried in a slightly cloudy background. Sparse, restrained bloom.
        stars=np.zeros((S,S),float);stars2=np.zeros_like(stars)
        for j in range(int(S*.74)):
            ix=int(rng.uniform(2,S-2));iy=int(rng.uniform(2,S-2));stars[iy,ix]=rng.uniform(.35,1)
            if j%17==0:stars2[iy,ix]=rng.uniform(.45,1)
        stars=gaussian_filter(stars,.52*scl+.22);stars2=gaussian_filter(stars2,2.3*scl+.5)
        stars=clamp(stars*3.2+stars2*27)
        light+=stars*.72
        if name=='nebula':
            ridge=clamp(1-np.abs(.55*lo+.72*mid+.14*fine)*1.8)**3
            hot=clamp(cloud*.88+ridge*.32)
            rgb=mix(rgb,[230,41,157],clamp((cloud-.28)*1.1)**2)
            rgb=mix(rgb,[52,141,253],clamp(.45+.4*mid)*ridge*.83)
            rgb=mix(rgb,[255,207,244],clamp((hot-.69)*3.8)**1.7)
            light+=clamp((hot-.58)*2.1)*.57
        elif name=='blackhole':
            # Baked miniature black hole with a lensed, inclined accretion disk.
            px=x;py=y-.105
            a=-.31;u=px*np.cos(a)-py*np.sin(a);v=px*np.sin(a)+py*np.cos(a)
            rr=np.hypot(u,v*3.0);ang=np.arctan2(v*3,u)
            disk=np.exp(-((rr-.18-.012*np.sin(ang*3))/.065)**2)
            wisps=clamp(.58+.35*np.sin(rr*190+ang*2.3+mid*.7))
            disk*=.38+.62*wisps
            halo=np.exp(-((np.hypot(px,py)-.086)/.017)**2)
            rgb=mix(rgb,[180,56,7],clamp(disk*.9));rgb=mix(rgb,[255,164,42],clamp(disk*wisps*.95+halo*.8))
            rgb=mix(rgb,[255,240,179],clamp((disk*wisps-.50)*2+halo*.6))
            hole=(np.hypot(px,py)<.075);front=(v>0)&(rr>.10)&(disk>.30)
            rgb[hole&~front]=[1,1,3];light+=clamp(disk*.95+halo*.7);light[hole&~front]=0
        elif name in PLANETS:
            # Surface color and a perspective-shaded planetary inset.
            band=np.sin((y+.018*lo+.008*mid)*61)
            if name in ('saturn','jupiter','neptune','venus'):
                rgb=mix(rgb,t['accent'],(.5+.5*band)*.50)
                rgb=mix(rgb,t['c0'],clamp(.5+.5*np.sin(y*124+lo*.8))*cloud*.33)
            elif name=='earth':
                land=clamp((lo+.40*mid+.17*fine-.40)*2.1)
                rgb=mix(rgb,[39,113,57],land*.95)
                rgb=mix(rgb,[181,163,93],land*clamp(mid*.4+.3)*.7)
                w=clamp((noise(17,6)+.42*lo+.1*fine-.65)*1.55)
                rgb=mix(rgb,[226,242,250],w*.83)
            elif name in ('mercury','mars','rogue'):
                crat=np.zeros_like(r)
                for j in range(13):
                    cx,cy=rng.uniform(-.50,.50,2);rad=rng.uniform(.018,.090)
                    q=np.hypot(x-cx,y-cy)
                    crat+=np.exp(-((q-rad)/(.009+rad*.08))**2)*.45-np.exp(-(q/(rad*.65))**2)*.18
                rgb=mix(rgb,t['accent'],clamp(crat)*.70);height+=crat*.018
            # miniature planet below the number, realistically shaded sphere, rings on Saturn.
            px=x;py=y-.135
            R=.112 if kind not in ('d10','d100') else .139
            q=np.hypot(px,py)/R;ball=q<1
            z=np.sqrt(np.maximum(0,1-q*q));shade=clamp(.24+.76*(z*.75-px/R*.30-py/R*.18))
            lat=(py/R+lo*.055)*22
            if name=='earth':
                pl=mix(np.array([9,65,143]),[68,141,55],clamp((lo+.6*mid-.25)*1.9))
                pl=mix(pl,[238,247,252],clamp((fine*.22+mid-.65)*1.7))
            elif name in ('saturn','jupiter','neptune','venus'):
                pl=mix(np.array(t['c1']),t['accent'],(.5+.5*np.sin(lat))*.75)
                if name=='jupiter':
                    spot=np.exp(-((px/R-.34)**2/.13+(py/R-.12)**2/.026))
                    pl=mix(pl,[188,70,37],spot*.75)
            else:pl=mix(np.array(t['c0']),t['accent'],cloud*.77)
            if name=='saturn':
                a=-.38;u=px*np.cos(a)-py*np.sin(a);v=px*np.sin(a)+py*np.cos(a)
                ringr=np.hypot(u,v*3.7)/R
                rings=(ringr>1.20)&(ringr<2.12)
                ringcol=mix(np.array([136,94,43]),[250,217,140],.5+.5*np.sin(ringr*43))
                rgb=mix(rgb,ringcol,rings.astype(float)*.94)
            rgb=mix(rgb,pl*shade[...,None],ball.astype(float)*.99)
            if name=='saturn':
                rgb=mix(rgb,ringcol,(rings&(v>0)).astype(float)*.95)
            if name=='rogue':light+=z*ball*.12
        elif name=='pulsar':
            rr=np.hypot(x,y-.09);beam=np.exp(-((x-.30*(y-.09))/.026)**2)*np.exp(-rr*3)
            shell=np.exp(-((rr-.065)/.022)**2)
            light+=clamp(beam+shell)
            rgb=mix(rgb,[52,168,255],clamp(beam+shell*.8))
            rgb=mix(rgb,[229,255,255],clamp((beam+shell-0.62)*2))
        elif name=='comet':
            px=x+.10;py=y-.10;rr=np.hypot(px,py)
            tail=np.exp(-((py+.32*px)/(0.025+.32*np.maximum(px,0)))**2)*np.exp(-np.maximum(px,0)*4)*(px>0)
            core=np.exp(-(rr/.048)**2)
            light+=tail*.76+core;rgb=mix(rgb,[109,211,248],clamp(tail+core));rgb=mix(rgb,[229,251,255],core)
        elif name=='supernova':
            rr=np.hypot(x,y-.09);blast=np.exp(-((rr-.18-.028*lo)/.055)**2)
            rays=clamp(.55+.45*np.sin(angle*15+mid*2))
            light+=clamp(blast*rays+.5*np.exp(-(rr/.055)**2))
            rgb=mix(rgb,[254,65,44],blast*.90);rgb=mix(rgb,[255,214,138],blast*rays*.88)
        rgb=mix(rgb,[235,243,255],stars*.88)
        rough[:]=108
    elif name in ('ice','lava','asteroid'):
        # Original warped cellular fracture network; layers of crystalline inclusions.
        u=x+.055*mid;v=y+.055*lo
        nearest=np.full_like(r,9.);second=np.full_like(r,9.);facet=np.zeros_like(r)
        for j in range(26 if name=='asteroid' else 17):
            cx,cy=rng.uniform(-.72,.72,2);d=(u-cx)**2+(v-cy)**2
            new=d<nearest;second=np.where(new,nearest,np.minimum(second,d));nearest=np.minimum(nearest,d)
            facet=np.where(new,rng.uniform(0.0,1.),facet)
        gap=np.sqrt(second)-np.sqrt(nearest)
        vein=np.exp(-(gap/(.012 if name=='lava' else .008))**2)
        if name=='lava':
            rgb=mix(rgb,[80,34,17],cloud*.35);rgb=mix(rgb,[230,45,4],vein*.95)
            rgb=mix(rgb,[255,181,24],vein**4)
            light+=clamp(vein*.95);height+=cloud*.12-vein*.18;rough[:]=179
        elif name=='ice':
            rgb=mix(rgb,[197,238,251],facet*.33);rgb=mix(rgb,[69,192,255],vein*.75);rgb=mix(rgb,[244,255,255],vein**5)
            light+=vein*.65;rough[:]=89;height+=facet*.026-vein*.042
        else:
            rgb=mix(rgb,[168,178,191],clamp(facet*.78-.14))
            rgb=mix(rgb,[151,80,38],vein*clamp(lo*.4+.45)*.75)
            rgb=mix(rgb,[211,222,233],clamp((fine-.6)*.8)*facet*.82)
            height+=facet*.23+fine*.032-vein*.08;rough=clamp(.58+.24*facet)*255;metalness[:]=118
            light+=vein*.06
    elif name in TECH:
        # Engineered panels and coherent luminous systems.
        if name=='armor':
            rgb=mix(rgb,[189,205,220],clamp(.24+.25*fine)*.65)
            groove=(np.abs(np.sin((x+y*.38)*38))<.11)|(np.abs(np.sin(y*31))<.08)
            rgb=mix(rgb,[17,24,35],groove.astype(float)*.65);height+=.12*~groove;rough[:]=156;metalness[:]=165
        elif name=='hyperspace':
            px=x;py=y-.055
            rr=np.hypot(px,py);ang=np.arctan2(py,px)
            lines=clamp((np.sin(ang*37+lo*.4)-.72)*3)*clamp(rr*4.3)
            core=np.exp(-(rr/.06)**2);light+=clamp(lines+core)
            rgb=mix(rgb,[17,190,255],lines*.84);rgb=mix(rgb,[213,250,255],clamp(lines**5+core))
        elif name=='antimatter':
            px=x;py=y-.095;rr=np.hypot(px,py)
            sphere=rr<.145;z=np.sqrt(np.clip(1-(rr/.145)**2,0,1))
            arc=clamp(1-np.abs(np.sin(13*angle+mid*2.8+rr*60))*4.4)*sphere
            rgb=mix(rgb,[102,36,221],sphere*(.20+.70*z))
            rgb=mix(rgb,[197,149,255],arc*.96);light+=sphere*z*.45+arc*.8
            ring=np.exp(-((rr-.19)/.008)**2);rgb=mix(rgb,[255,133,30],ring*.95);light+=ring*.77
        else:
            # Radar rings, hex grid, circuit paths, and command microdisplays.
            if name=='shield':
                gy=np.sin(y*52);gx=np.sin((x+y*.577)*45);gz=np.sin((x-y*.577)*45)
                grid=(np.minimum(np.abs(gx),np.minimum(np.abs(gy),np.abs(gz)))<.065).astype(float)
                light+=grid*.32;rgb=mix(rgb,t['accent'],grid*.60)
            else:
                grid=(np.abs(np.sin(x*53))<.046)|(np.abs(np.sin(y*53))<.046)
                concentric=(np.abs(np.sin(r*72))<.10)
                cross=(np.abs(x)<.006)|(np.abs(y)<.006)
                trace=concentric if name in ('nav','sensor') else grid
                trace=trace|(cross&(r<.27));rgb=mix(rgb,t['accent'],trace.astype(float)*.53);light+=trace*.45
        rough[:]=133;metalness[:]=72
    # Inset perimeter, machining ticks; no ornamental fantasy filigree.
    border=(dist>=3*scl)&(dist<6.3*scl)
    inset=(dist>=10*scl)&(dist<11.4*scl)
    rgb=mix(rgb,np.array(COLLECTIONS[theme]['edge'][:3])*175+36,border.astype(float)*.96)
    rgb=mix(rgb,t['accent'],inset.astype(float)*(.60 if name in TECH else .33))
    metalness[border]=190;rough[border]=120
    light+=inset*.10*(name in TECH)
    # Clear, high-contrast scoring numbers, sized to the actual polygon.
    num=np.zeros((S,S),bool);audit=[]
    if kind=='d4':
        vertexvals={next(j for j in range(4) if j not in f):v for f,v in zip(faces,vals)}
        for j,vi in enumerate(faces[face_i]):
            up=unit(poly[j]-c);center=c+(poly[j]-c)*.45
            value=str(vertexvals[vi]);m,px=label_mask(value,center,up,130*scl,dist,19*scl,S)
            assert not (num&m).any();num|=m
            audit.append({'label':value,'vertex':vi,'font_px':px,'minimum_edge_px':float(dist[m].min())})
    else:
        v=vals[face_i];label=f'{(v%10)*10:02d}' if kind=='d100' else str(v%10) if kind=='d10' else str(v)
        target={'d6':255,'d8':220,'d10':236,'d100':205,'d12':225,'d20':202}[kind]
        center=c+np.array([0,-31*scl if kind in ('d10','d100') and name in PLANETS|{'blackhole','antimatter','pulsar','comet'} else (0 if kind in ('d10','d100') else 0)])
        num,px=label_mask(label,center,np.array([0.,-1.]),target*scl,dist,21*scl,S)
        audit.append({'label':label,'font_px':px,'minimum_edge_px':float(dist[num].min())})
    nm=distance_transform_edt(~num)
    outline=(nm<=2.5*scl)&~num;seat=(nm>2.5*scl)&(nm<5*scl)
    dark=np.mean(t['num'])<65
    rgb=mix(rgb,[245,240,221] if dark else [8,10,13],outline.astype(float)*.94)
    rgb=mix(rgb,[28,40,55] if dark else [8,12,19],seat.astype(float)*.28)
    rgb=mix(rgb,t['num'],num.astype(float));metalness[num]=15;rough[num]=160
    # No luminous rear numbers: opaque surfaces, local emission only.
    em=clamp(light)[...,None]*np.asarray(t['accent'])*.58
    if name in ('nebula','blackhole','lava','ice','hyperspace','antimatter','pulsar','supernova','comet') or name in TECH:
        em[num]=np.asarray(t['num'])*(.09 if not dark else 0)
    else:em[num]=0
    em[outline|seat]=0
    height+=fine*.006+grain*.003
    height+=np.minimum(distance_transform_edt(num),3*scl)/max(1.,3*scl)*.34
    height+=border*.14-outline*.03
    height=gaussian_filter(height,.5)
    dy,dx=np.gradient(height)
    normal=np.stack([-dx*2.2,-dy*2.2,np.ones_like(height)],-1);normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    mr=np.stack([np.full_like(r,255),rough,metalness],-1)
    arrays={'basecolor':rgb,'normal':(normal*.5+.5)*255,'metalrough':mr,'emissive':em,'height':(height+.25)*175}
    return {k:Image.fromarray(np.uint8(np.clip(a,0,255))) for k,a in arrays.items()},audit

def append_array(data,payload,arr,atype,target):
    arr=np.ascontiguousarray(arr);payload.extend(b'\0'*(-len(payload)%4));off=len(payload)
    raw=arr.tobytes();payload.extend(raw)
    vi=len(data['bufferViews']);data['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(raw),'target':target})
    a={'bufferView':vi,'componentType':5126 if arr.dtype==np.dtype('<f4') else 5125,'count':len(arr),'type':atype}
    if atype=='VEC3':a.update(min=arr.min(axis=0).tolist(),max=arr.max(axis=0).tolist())
    ai=len(data['accessors']);data['accessors'].append(a);return ai

def embed(data,payload,k,raw):
    payload.extend(b'\0'*(-len(payload)%4));off=len(payload);payload.extend(raw)
    vi=len(data['bufferViews']);data['bufferViews'].append({'buffer':0,'byteOffset':off,'byteLength':len(raw)})
    i=len(data['images']);data['images'].append({'name':k,'bufferView':vi,'mimeType':'image/png'})
    data['textures'].append({'source':i,'sampler':0})

def mesh(data,payload,name,p,n,indices,mat,uv=None):
    attrs={'POSITION':append_array(data,payload,np.asarray(p,dtype='<f4'),'VEC3',34962),
           'NORMAL':append_array(data,payload,np.asarray(n,dtype='<f4'),'VEC3',34962)}
    if uv is not None:attrs['TEXCOORD_0']=append_array(data,payload,np.asarray(uv,dtype='<f4'),'VEC2',34962)
    prim={'attributes':attrs,'indices':append_array(data,payload,np.asarray(indices,dtype='<u4').reshape(-1),'SCALAR',34963),'material':mat}
    mi=len(data['meshes']);data['meshes'].append({'name':name,'primitives':[prim]})
    ni=len(data['nodes']);data['nodes'].append({'name':name,'mesh':mi});data['nodes'][0]['children'].append(ni)

def build(job):
    theme,kind=job;S=448 if kind in ('d10','d100') else 320
    shape=SHAPES['d10' if kind=='d100' else kind]
    v=np.array(shape['vertices'])*100*SCALE[kind];f=shape['faces'];vals=shape['faceValues']
    # Same deterministic seed for tens and units, so pair's minerals match.
    seed=9100+list(COLLECTIONS).index(theme)*141+list(SCALE).index('d10' if kind=='d100' else kind)*37
    rng=np.random.default_rng(seed)
    centers=np.array([v[ff].mean(0) for ff in f]);inner=np.concatenate([c+(v[ff]-c)*.958 for ff,c in zip(f,centers)])
    offsets=np.r_[0,np.cumsum([len(ff) for ff in f])];hull=ConvexHull(inner);owner=np.repeat(np.arange(len(f)),[len(ff) for ff in f])
    cols=math.ceil(math.sqrt(len(f)));rows=math.ceil(len(f)/cols)
    maps=('basecolor','normal','metalrough','emissive','height')
    atlas={k:Image.new('L' if k=='height' else 'RGB',(cols*S,rows*S)) for k in maps}
    p=[];n=[];uv=[];ix=[];audit=[]
    for i,face in enumerate(f):
        c,no,right,up=frame(v,face);a=inner[offsets[i]:offsets[i+1]]
        q=np.column_stack([(a-c)@right,-(a-c)@up]);lo=q.min(0);hi=q.max(0)
        poly=(q-(lo+hi)/2)*(S-48*S/512)/max(hi-lo)+S/2
        tiles,labels=tile_maps(theme,kind,i,poly,vals,f,S,rng)
        off=np.array([i%cols*S,i//cols*S]);uvs=(poly+off)/np.array([cols*S,rows*S])
        for k,im in tiles.items():atlas[k].paste(im,tuple(off))
        audit.append({'face':i,'value':vals[i],'labels':labels,'polygon':poly.round(3).tolist()})
        start=len(p);p.extend(a);n.extend([no]*len(face));uv.extend(uvs)
        for j in range(1,len(face)-1):
            ids=[0,j,j+1]
            if np.cross(a[j]-a[0],a[j+1]-a[0])@no<0:ids=[0,j+1,j]
            ix.extend(start+t for t in ids)
    t=design_for(theme,kind)
    data={'asset':{'version':'2.0','generator':'Laendra original Universe procedural dice'},'scene':0,'scenes':[{'nodes':[0]}],
          'nodes':[{'name':f"{COLLECTIONS[theme]['title']} {kind.upper()}",'children':[]}],'meshes':[],'buffers':[{'byteLength':0}],
          'bufferViews':[],'accessors':[],'images':[],'textures':[],
          'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],
          'materials':[{'name':'Numbered cosmic surface','pbrMetallicRoughness':{
              'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':2},'metallicFactor':1,'roughnessFactor':1},
              'normalTexture':{'index':1,'scale':.65},'emissiveTexture':{'index':3},'emissiveFactor':[1,1,1]},
              {'name':'Shaped metal chamfers','pbrMetallicRoughness':{'baseColorFactor':COLLECTIONS[theme]['edge'],'metallicFactor':.78,'roughnessFactor':.30}}]}
    payload=bytearray()
    outdir=ROOT/'assets/universe-source';outdir.mkdir(parents=True,exist_ok=True)
    for k in maps:
        if k=='height':
            atlas[k].save(outdir/f'{theme}-{kind}-height.png',compress_level=6);continue
        bio=BytesIO();atlas[k].save(bio,format='PNG',compress_level=6);embed(data,payload,k,bio.getvalue())
    mesh(data,payload,'Numbered cosmic faces',p,n,ix,0,uv)
    p=[];n=[];ix=[]
    for tri,eq in zip(hull.simplices,hull.equations):
        if len(set(owner[tri]))==1:continue
        a=inner[tri];no=eq[:3]
        if np.cross(a[1]-a[0],a[2]-a[0])@no<0:a=a[[0,2,1]]
        ix.extend(range(len(p),len(p)+3));p.extend(a);n.extend([no]*3)
    mesh(data,payload,'Metal chamfers and corner facets',p,n,ix,1)
    payload.extend(b'\0'*(-len(payload)%4));data['buffers'][0]['byteLength']=len(payload)
    blob=json.dumps(data,separators=(',',':')).encode();blob+=b' '*(-len(blob)%4)
    total=12+8+len(blob)+8+len(payload)
    path=ROOT/'assets'/f'{theme}-{kind}.glb'
    path.write_bytes(struct.pack('<4sII',b'glTF',2,total)+struct.pack('<II',len(blob),0x4e4f534a)+blob+struct.pack('<II',len(payload),0x004e4942)+payload)
    print(theme,kind,len(f),'faces',path.stat().st_size,flush=True)
    return f'{theme}-{kind}',{'faceValues':vals,'baseScale':SCALE[kind],'atlas':[cols,rows],'tileSize':S,'faces':audit}


