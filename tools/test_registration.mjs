import {isExtended,specialtyShape} from "../scripts/extended.mjs";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {ID,TITLE} from "../scripts/identity.mjs";
import {register,PRESETS,TYPES,THEMES,applyGlow} from "../scripts/register.mjs";
import {shapes} from "../scripts/colliders.mjs";
import {filterPreviewConfig,installPreviewFilter,registerPreviewFilter,SETTING} from "../scripts/preview-filter.mjs";
const root=fileURLToPath(new URL("..",import.meta.url));
const manifest=JSON.parse(fs.readFileSync(path.join(root,"module.json"),"utf8"));
assert.equal(path.basename(root.replace(/\/$/,"")),ID);
assert.equal(manifest.id,ID);assert.equal(manifest.title,TITLE);assert.equal(manifest.authors[0].name,"Laendra");
assert.equal(manifest.relationships.requires[0].id,"dice-so-nice");
const systems=new Map(),colliders=new Set(),presets=[];
class DiceSystem{
 constructor(id,name,mode,group){assert.equal(group,TITLE);this.id=id;this.name=name;this.mode=mode;}
 addSettingRange(setting){this.setting=setting;}
 registerProcessMaterialCallback(cb){this.callback=cb;}
}
const dice3d={
 addDiceShape(s){assert(s.name.startsWith(ID+"."));assert(!colliders.has(s.name));colliders.add(s.name);return true;},
 addSystem(s){assert(s.id.startsWith(ID+"."));assert(!systems.has(s.id));systems.set(s.id,s);},
 addDicePreset(p,s){assert(systems.has(p.system));assert(s===null||colliders.has(s));presets.push([p,s]);assert(fs.existsSync(path.join(root,p.modelFile.split("/").slice(2).join("/"))));}
};
register(dice3d,DiceSystem);
assert.equal(colliders.size,5);assert.equal(systems.size,9);assert.equal(presets.length,171);assert.equal(PRESETS.length,171);
for(const theme of THEMES){
 const sys=systems.get(theme.systemId);assert.equal(sys.name,theme.name);
 assert.equal(sys.setting.defaultValue,theme.defaultGlow);assert.equal(sys.setting.id,"glow");
 const ps=presets.filter(([p])=>p.system===theme.systemId);
 assert.deepEqual(ps.map(([p])=>p.type),TYPES);
 for(const [p,s] of ps){
  assert.equal(s,isExtended(p.type)?specialtyShape(p.type,shapes):["d2","dc","d4"].includes(p.type)?null:shapes[p.type==="df"?"d6":p.type==="d100"?"d10":p.type].name);
  assert.equal(p.modelFile,`modules/${ID}/assets/${theme.key}-${p.type}${isExtended(p.type)?"-extended":["d2","dc","df"].includes(p.type)?"-special":""}.glb`);
  const m={emissiveMap:{}};
  sys.callback(p.type,m,{});assert.equal(m.emissiveIntensity,theme.defaultGlow);
  sys.callback(p.type,m,{systemSettings:{glow:0}});assert.equal(m.emissiveIntensity,0);
  sys.callback(p.type,m,{systemSettings:{glow:9}});assert.equal(m.emissiveIntensity,2);
  sys.callback(p.type,m,{systemSettings:{glow:"bad"}});assert.equal(m.emissiveIntensity,theme.defaultGlow);
 }
 const cfg={appearance:{global:{system:theme.systemId}}};
 assert.deepEqual(filterPreviewConfig(cfg).dieTypes,TYPES);
 assert.equal(filterPreviewConfig(cfg,false),cfg);
 assert.equal(filterPreviewConfig({...cfg,role:"damage"}).dieTypes,undefined);
 assert.deepEqual(filterPreviewConfig({...cfg,dieTypes:["d10","d100","d2"]}).dieTypes,["d10","d100","d2"]);
}
// Do not intercept the standard preview or Middle-earth collections.
for(const system of ["standard","laendras-dice-of-middle-earth.one-ring","laendras-dice-of-middle-earth.rivendell","laendras-dice-of-elona.istan"]){
 const cfg={appearance:{global:{system}}};assert.equal(filterPreviewConfig(cfg),cfg);
}
const all=[...TYPES];
let cfg={appearance:{global:{system:THEMES[0].systemId}}}, enabled=true;
const view={diceList:all.map(userData=>({userData})),async showcase(c){assert.equal(this,view);this.diceList=(c.dieTypes??all).map(userData=>({userData}));}};
const app={id:"dice-config",isUser:true,showcaseView:view,getShowcaseAppearance:()=>cfg};
assert(installPreviewFilter(app,()=>enabled));assert(!installPreviewFilter(app,()=>enabled));
assert.deepEqual(view.diceList.map(x=>x.userData),TYPES);
cfg={appearance:{global:{system:"standard"}}};await view.showcase(cfg);assert.deepEqual(view.diceList.map(x=>x.userData),all);
enabled=false;cfg={appearance:{global:{system:THEMES[1].systemId}}};await view.showcase(cfg);assert.deepEqual(view.diceList.map(x=>x.userData),all);
let setting,handlers={};globalThis.game={settings:{register(...a){setting=a;},get(){return true;}}};globalThis.Hooks={on(n,f){handlers[n]=f;}};
registerPreviewFilter();assert.equal(setting[0],ID);assert.equal(setting[1],SETTING);assert.equal(typeof handlers.renderDiceConfig,"function");
assert.throws(()=>register({...dice3d,addDiceShape:()=>false},DiceSystem),/rejected/);
console.log("All 171 preset paths, nine themed systems, five namespaced colliders, glow controls and preview isolation passed.");

