const canvas = document.querySelector("canvas");
const statusText = document.querySelector("#status");
var Module = {
  canvas,
  onAbort(reason) {
    statusText.hidden = false;
    statusText.textContent = `GPU Bench could not start: ${reason}`;
  },
};
// The app reports its screen as "Screen|results|verified|composite|zh", which
// the page's checks read from the canvas.
globalThis.gbScreen = function (state) {
  const [screen, results, verified, composite] = state.split("|");
  if (!canvas.dataset.screen && !globalThis.gizletInput?.hosted) canvas.focus();
  Object.assign(canvas.dataset, { screen, results, verified, composite });
  statusText.hidden = true;
};
