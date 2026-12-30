# Laendra's Dice of the Universe

## Installation using a manifest URL

1. Ensure Foundry VTT v14 and Dice So Nice 6.4.6 or later are installed.
2. In Foundry Setup, open **Add-on Modules > Install Module**.
3. Enter the following manifest URL:

   ```
   https://github.com/deerbuster/laendras-dice-of-the-universe/releases/latest/download/module.json
   ```

4. Select **Install**, then enable Dice So Nice and **Laendra's Dice of the Universe** in your world.
5. Open **3D Dice Settings > Appearance**, select **Global**, and choose a collection under **Dice Pack** (called **Dice Presets (Faces)** in older versions). Enable **Show more dice types** to view all 19 supported dice types, then save your settings. If per-die appearance overrides exist, select the desired collection for those dice as well.

## Manual ZIP installation

1. Download the module ZIP from the [latest release](https://github.com/deerbuster/laendras-dice-of-the-universe/releases/latest).
2. Close Foundry VTT or stop the server.
3. Create the `Data/modules/laendras-dice-of-the-universe` directory in your Foundry user data and extract the ZIP into that folder. Verify that `module.json` is at `Data/modules/laendras-dice-of-the-universe/module.json`.
4. Restart Foundry, open your world and enable Dice So Nice and **Laendra's Dice of the Universe** under Manage Modules.
5. Select your collection in **3D Dice Settings > Appearance** as described above.
