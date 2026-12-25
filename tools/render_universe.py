"""Render actual Universe GLBs in a studio lineup; requires Blender 4.x.
Run via blender -b -t 8 --python tools/render_universe.py.
This is an offline studio renderer, not a Foundry screenshot.
"""
import bpy,json,sys
from mathutils import Vector, Matrix
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
shapes=json.loads((ROOT/'tools/universe-shapes.json').read_text())
all_themes=['stellar-nursery','event-horizon','ringed-giant','asteroid-belt','cryovolcanic-moon','molten-exoplanet','grand-tour','wonders-of-the-cosmos','starship-systems']
mode=sys.argv[-1] if sys.argv[-1] in ('standard','deluxe','percentile','event-horizon') else 'standard'
themes=['event-horizon'] if mode=='event-horizon' else all_themes if mode=='percentile' else all_themes[:6] if mode=='standard' else all_themes[6:]
percentile=mode=='percentile'
types=['d100','d10'] if mode=='event-horizon' or percentile else ['d4','d6','d8','d10','d100','d12','d20']
values=[7,6] if mode=='event-horizon' or percentile else [2,6,8,6,7,12,20]
def frame(v,f):
    p=[v[i] for i in f];c=sum(p,Vector())/len(p)
    n=(p[1]-p[0]).cross(p[2]-p[0]).normalized()
    if n.dot(c)<0:n=-n
    if len(f)==4 and max((q-c).length for q in p)-min((q-c).length for q in p)<1e-6:up=((p[0]+p[1])/2-c).normalized()
    elif len(f)==4:up=(max(p,key=lambda a:(a-c).length)-c).normalized()
    else:up=(p[0]-c).normalized()
    return up.cross(n),up,n
for row,theme in enumerate(themes):
    for col,(kind,val) in enumerate(zip(types,values)):
        before=set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(ROOT/'assets'/f'{theme}-{kind}.glb'))
        added=set(bpy.context.scene.objects)-before
        for obj in added:
            if obj.type!='MESH':continue
            for mat in obj.data.materials:
                if not mat or not mat.use_nodes or mat.get('frontEmulated'):continue
                if not any(tag in mat.name for tag in ('Scoring numerals','Optical crystal shell','Crystal bevel highlights')):continue
                mat['frontEmulated']=True;nt=mat.node_tree;out=next(n for n in nt.nodes if n.type=='OUTPUT_MATERIAL');link=out.inputs['Surface'].links[0];src=link.from_socket;nt.links.remove(link);g=nt.nodes.new('ShaderNodeNewGeometry');tr=nt.nodes.new('ShaderNodeBsdfTransparent');mix=nt.nodes.new('ShaderNodeMixShader');nt.links.new(g.outputs['Backfacing'],mix.inputs[0]);nt.links.new(src,mix.inputs[1]);nt.links.new(tr.outputs[0],mix.inputs[2]);nt.links.new(mix.outputs[0],out.inputs['Surface'])
        s=shapes['d10' if kind=='d100' else kind]
        v=[Vector((x,-z,y)) for x,y,z in s['vertices']]
        f=s['faces'][s['faceValues'].index(val)]
        x,y,n=frame(v,f)
        back=(n+x*(.40 if kind in ('d4','d6') else .27)+y*(.22 if kind in ('d4','d6') else .13)).normalized()
        cy=(y-y.dot(back)*back).normalized();cx=cy.cross(back).normalized()
        src=Matrix((cx,cy,back)).transposed()
        tgt=Matrix((Vector((1,0,0)),Vector((0,0,1)),Vector((0,-1,0)))).transposed()
        rot=tgt@src.transposed()
        for o in added:
            if o.parent is None:
                o.scale=(.01,.01,.01);o.rotation_mode='QUATERNION'
                o.rotation_quaternion=rot.to_quaternion()
                o.location=(((row%3-1)*5.55+(col-.5)*2.18),0,((1-row//3)*3.25)) if percentile else ((col-.5)*2.5,0,0) if mode=='event-horizon' else ((col-3)*2.5,0,((len(themes)-1)/2-row)*2.5)
bpy.ops.object.camera_add(location=(0,-25,0))
cam=bpy.context.object;cam.rotation_euler=Vector((0,1,0)).to_track_quat('-Z','Y').to_euler()
cam.data.type='ORTHO';cam.data.ortho_scale=5.3 if mode=='event-horizon' else 17.2 if percentile else 18.1;bpy.context.scene.camera=cam
def area(label,loc,power,color,size):
    bpy.ops.object.light_add(type='AREA',location=loc)
    o=bpy.context.object;o.name=label;o.data.energy=power;o.data.color=color
    o.data.shape='DISK';o.data.size=size;o.rotation_euler=(-o.location).to_track_quat('-Z','Y').to_euler()
area('Soft cool key',(-6,-8,9),3200,(.87,.93,1),10)
area('Warm trim', (7,0,7),2300,(1,.84,.58),9)
area('Soft fill',(1,-10,-8),2400,(1,.93,.86),10)
area('Front',(6,-8,1),1500,(1,1,1),8)
scene=bpy.context.scene;scene.world=bpy.data.worlds.new('Studio');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.06,.06,.06,1)
scene.world.node_tree.nodes['Background'].inputs[1].default_value=.65
scene.render.engine='CYCLES';scene.cycles.samples=96 if mode=='event-horizon' else 32;scene.cycles.use_denoising=False
scene.render.resolution_x=1800;scene.render.resolution_y=950 if mode=='event-horizon' else 1100 if percentile else 1550 if mode=='standard' else 820;scene.render.resolution_percentage=100
scene.view_settings.view_transform='AgX';scene.view_settings.exposure=-.45
scene.render.image_settings.file_format='PNG'
scene.render.filepath=str(ROOT/'docs'/f'astronomy-{mode}-studio.png')
bpy.ops.render.render(write_still=True)
