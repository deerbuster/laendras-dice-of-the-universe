import {ID} from "./identity.mjs";
export const creditsPath = "modules/"+ID+"/docs/image-credits.html";
export function registerCredits() {
    const onRender = app => {
        if (app.id !== "dice-config" || app.isUser !== true) return;
        const root = app.element?.[0] ?? app.element;
        if (!root?.querySelector || root.querySelector("[data-universe-credits]")) return;
        const p = document.createElement("p");
        const a = document.createElement("a");
        p.dataset.universeCredits = "true";
        p.style.cssText = "text-align:center;font-size:0.85em";
        a.href = globalThis.foundry?.utils?.getRoute?.(creditsPath) ?? creditsPath;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        a.textContent = "Astronomical image credits";
        p.append(a);
        (root.querySelector("form") ?? root).append(p);
    };
    Hooks.on("renderDiceConfig", onRender);
    Hooks.on("renderApplicationV2", onRender);
}
