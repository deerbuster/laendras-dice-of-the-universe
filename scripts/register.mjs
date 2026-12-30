import {TYPES,isExtended,specialtyShape} from "./extended.mjs";
import {ID, TITLE} from "./identity.mjs";
import {shapes} from "./colliders.mjs";
export {ID};
export {TYPES};
export const THEMES = Object.freeze([
    {key:"stellar-nursery",name:"Stellar Nursery",setting:"Nebula glow",defaultGlow:0.85},
    {key:"event-horizon",name:"Event Horizon",setting:"Accretion glow",defaultGlow:0.9},
    {key:"ringed-giant",name:"Ringed Giant",setting:"Planetary shimmer",defaultGlow:0.4},
    {key:"asteroid-belt",name:"Asteroid Belt",setting:"Mineral glint",defaultGlow:0.3},
    {key:"cryovolcanic-moon",name:"Cryovolcanic Moon",setting:"Ice glow",defaultGlow:0.75},
    {key:"molten-exoplanet",name:"Molten Exoplanet",setting:"Magma glow",defaultGlow:1},
    {key:"grand-tour",name:"Grand Tour [Deluxe]",setting:"Celestial shimmer",defaultGlow:0.6},
    {key:"wonders-of-the-cosmos",name:"Wonders of the Cosmos [Deluxe]",setting:"Cosmic radiance",defaultGlow:0.85},
    {key:"starship-systems",name:"Starship Systems [Deluxe]",setting:"System illumination",defaultGlow:1}
].map(t=>Object.freeze({...t,systemId:ID+"."+t.key})));
export const PRESETS = Object.freeze(THEMES.flatMap(theme=>TYPES.map(type=>Object.freeze({
    type,system:theme.systemId,modelFile:`modules/${ID}/assets/${theme.key}-${type}${isExtended(type)?"-extended":["d2","dc","df"].includes(type)?"-special":""}.glb`,
    shape:isExtended(type)?specialtyShape(type,shapes):["d2","dc","d4"].includes(type)?null:shapes[type==="df"?"d6":type==="d100"?"d10":type].name
}))));
const originalEmission=new WeakMap();
export function applyGlow(defaultGlow,type,material,appearance){
    if(!TYPES.includes(type)||!(material?.emissiveMap||material?.emissive?.getHex?.()))return;
    if(!originalEmission.has(material))originalEmission.set(material,material.emissiveIntensity??1);
    const setting=appearance?.systemSettings?.glow;
    const intensity=setting==null||setting===""?defaultGlow:Number(setting);
    material.emissiveIntensity=originalEmission.get(material)*(Number.isFinite(intensity)?Math.min(2,Math.max(0,intensity)):defaultGlow);
}
export function register(dice3d,DiceSystem){
    if(typeof dice3d.addDiceShape!=="function")throw new Error("Dice So Nice custom physics API unavailable.");
    for(const shape of Object.values(shapes)){
        if(!dice3d.addDiceShape(shape))throw new Error("Dice So Nice rejected collider: "+shape.name);
    }
    for(const theme of THEMES){
        const system=new DiceSystem(theme.systemId,theme.name,"default",TITLE);
        system.addSettingRange({id:"glow",name:theme.setting,defaultValue:theme.defaultGlow,min:0,max:2,step:0.05});
        system.registerProcessMaterialCallback((type,material,appearance)=>applyGlow(theme.defaultGlow,type,material,appearance));
        dice3d.addSystem(system);
        for(const {type,system,modelFile,shape} of PRESETS.filter(p=>p.system===theme.systemId))
            dice3d.addDicePreset({type,system,modelFile},shape);
    }
}
