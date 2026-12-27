// Rebuild the README illustration with the same Expert game on each run.
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { loadDemo, runBrowserSmoke } from "../tests/web/browser_smoke.mjs";

const destinations = [
  "3,6", "2,6", "4,5", "3,5", "4,4",
  "2,4", "2,5", "1,6", "2,5", "1,5",
];

await runBrowserSmoke(async (page, { url, directFile }) => {
  if (!directFile) return;
  await page.send("Emulation.setDeviceMetricsOverride", {
    width: 1440, height: 900, deviceScaleFactor: 1, mobile: false,
  });
  const dialogs = await loadDemo(page, url);
  await page.click("input[name=opponent][value=rank5Derived]");
  await page.click("input[name=difficulty][value=expert]");
  await page.click("input[name=order][value=two]");
  await page.click("#newGameButton");
  for (const point of destinations) {
    const target = '#boardTargets button[data-point="' + point + '"]';
    await page.waitFor("!!document.querySelector(" + JSON.stringify(target) + ")",
      "Expected a legal move to " + point, 8000);
    await page.click(target);
  }
  await page.waitFor(
    "document.querySelector('#plyLabel').textContent === 'Move 33' && " +
    "document.querySelector('#statusLabel').textContent === 'Your turn'",
    "Expert did not reach the documented position.", 8000,
  );
  assert.deepEqual(dialogs, []);
  await page.evaluate(() => {
    document.querySelector(".control-panel").scrollTop = 0;
    document.activeElement.blur();
    return document.fonts.ready.then(() => true);
  });
  const { data } = await page.send("Page.captureScreenshot", { format: "png" });
  await writeFile(new URL("../docs/assets/expert-game.png", import.meta.url),
    Buffer.from(data, "base64"));
});
