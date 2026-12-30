/** DSN 6.4.6 GLTFLoader and face-scoring test, executed in a temporary Node environment.
 * PNG content decoded independently by Python. Browser GPU rendering still needs Foundry testing.
 */
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {GLTFLoader} from './node_modules/three/examples/jsm/loaders/GLTFLoader.js';
import {Quaternion,Euler,MathUtils,Vector3} from 'three';
import {pathToFileURL} from 'node:url';
globalThis.self=globalThis;
globalThis.createImageBitmap=async(blob)=>{
 const a=new Uint8Array(await blob.arrayBuffer());
 assert.deepEqual([...a.slice(0,8)],[137,80,78,71,13,10,26,10]);const d=new DataView(a.buffer);
 return {width:d.getUint32(16),height:d.getUint32(20),close(){}};
};
const root=process.argv[2];
const {shapes}=await import(pathToFileURL(path.join(root,'scripts/colliders.mjs')).href);
const {THEMES,TYPES}=await import(pathToFileURL(path.join(root,'scripts/register.mjs')).href);
const native=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
const audit=JSON.parse(fs.readFileSync(path.join(root,'tools/astronomy-audit.json'),'utf8'));
const shapeFor={d4:native,d6:shapes.d6,d8:shapes.d8,d10:shapes.d10,d100:shapes.d10,d12:shapes.d12,d20:shapes.d20};
const baseScale={d4:1.2,d6:.9,d8:1,d10:.9,d100:.9,d12:.9,d20:1};
let total=0;
for(const theme of THEMES){
 let directed=0;
 for(const kind of TYPES.filter(t=>!["d2","dc","df"].includes(t))){
  const s=shapeFor[kind],key=theme.key+'-'+kind,entry=audit[key];assert(entry,key);
  const raw=fs.readFileSync(path.join(root,'assets',key+'.glb'));
  const gltf=await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength),'');
  assert.equal(gltf.scene.children.length,1,key);
  const meshes=gltf.scene.children[0].clone().children.filter(c=>c.isMesh);
  assert(meshes.length>=4,key);
  const body=meshes.find(m=>m.name.startsWith("Front-facing_scoring_numerals"));
  const glass=meshes.find(m=>m.name.startsWith("Transparent_crystal_facets"));
  assert(glass?.material.transparent&&glass.material.opacity===.035,key+" shell");
  assert(body?.material.alphaTest===.5&&body.material.side===0&&body.geometry.attributes.uv,key);
  const v=s.vertices.map(a=>new Vector3(...a).normalize().multiplyScalar(100*baseScale[kind]));
  const normals=s.faces.map(f=>{
   const [a,b,c]=f.map(i=>v[i].clone());const n=b.sub(a).cross(c.sub(a)).normalize();
   return n.dot(v[f[0]])<0?n.negate():n;
  });
  const planes=s.faces.map((f,i)=>v[f[0]].dot(normals[i]));
  const p=new Vector3(),uv=body.geometry.attributes.uv,a=body.geometry.attributes.position;
  for(const m of meshes)for(let i=0;i<m.geometry.attributes.position.count;i++){
   p.fromBufferAttribute(m.geometry.attributes.position,i);
   for(let j=0;j<planes.length;j++)assert(p.dot(normals[j])-planes[j]<.015,key+': model outside collider');
  }
  const [cols,rows]=entry.atlas;
  assert.deepEqual(entry.faceValues,s.faceValues);
  let off=0;
  for(let i=0;i<s.faces.length;i++){
   const f=s.faces[i];
   for(let j=0;j<f.length;j++){
    p.fromBufferAttribute(a,off+j);
    assert(Math.abs(p.dot(normals[i])-planes[i])<.01,key+' plane '+i);
    assert.equal(Math.floor(uv.getX(off+j)*cols),i%cols,key+' U '+i);
    assert.equal(Math.floor(uv.getY(off+j)*rows),Math.floor(i/cols),key+' V '+i);
   }
   off+=f.length;
   const labels=entry.faces[i].labels;
   if(kind==='d4'){
    assert.equal(labels.length,3,key);
    for(const l of labels){
     const opposite=s.faces.findIndex(f=>!f.includes(l.vertex));assert.equal(Number(l.label),s.faceValues[opposite]);assert(f.includes(l.vertex));
    }
   }else{
    const val=s.faceValues[i];const expected=kind==='d100'?String((val%10)*10).padStart(2,'0'):kind==='d10'?String(val%10):String(val);
    assert.equal(labels[0].label,expected,key);
   }
  }
  assert.equal(off,a.count,key);
  let count=0;
  for(const [key,rot] of Object.entries(s.rotationCombinations)){
   const [a,b]=key.split(',').map(Number),q=new Quaternion().setFromEuler(new Euler(...rot.map(MathUtils.degToRad)));
   const i=s.faceValues.indexOf(a),j=s.faceValues.indexOf(b);
   assert(normals[j].clone().applyQuaternion(q).distanceTo(normals[i])<1e-6);
   assert(normals[i].clone().applyQuaternion(q.clone().invert()).distanceTo(normals[j])<1e-6);count+=2;
  }
  assert.equal(count,s.faceValues.length*(s.faceValues.length-1));directed+=count;
  console.log(key+': DSN loader, interior object and transparent crystal, face UV, labels and '+count+' scoring rotations passed');
 }
 total+=directed;console.log(theme.name+': '+directed+' directed rotations passed');
}
assert.equal(total,7110);console.log('All 63 Universe models passed, '+total+' directed rotations.');

