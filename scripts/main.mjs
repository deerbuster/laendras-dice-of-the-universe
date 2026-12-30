import {DiceSystem} from "../../dice-so-nice/api.js";
import {ID,TITLE} from "./identity.mjs";
import {register,THEMES,TYPES} from "./register.mjs";
import {registerPreviewFilter} from "./preview-filter.mjs";
import {registerCredits,creditsPath} from "./credits.mjs";
let status="waiting";
Hooks.once("init",()=>{
    registerPreviewFilter();
    registerCredits();
    game.modules.get(ID).api=Object.freeze({
        get status(){return status;},
        systems:Object.freeze(Object.fromEntries(THEMES.map(t=>[t.key,t.systemId]))),
        types:TYPES,
        credits:creditsPath
    });
});
Hooks.once("diceSoNiceReady",dice3d=>{
    if(status!=="waiting")return;
    status="loading";
    try{
        register(dice3d,DiceSystem);
        status="ready";
        console.info(TITLE+" | 171 astronomy dice registered",THEMES.map(t=>t.systemId));
    }catch(error){
        status="error";
        console.error(TITLE+" | Collection registration failed",error);
        ui.notifications?.error(TITLE+" could not register. See the browser console.");
    }
});
