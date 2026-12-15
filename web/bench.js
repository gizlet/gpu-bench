// The browser side of GPU Bench: the canvas size, saved results and what the
// page knows about the GPU. Linked with `--js-library`.
addToLibrary({
  gb_screen_pixels(axis) {
    const viewport = globalThis.gizletViewport;
    if (viewport) return axis === 0 ? viewport.pixelWidth : viewport.pixelHeight;
    const canvas = document.querySelector("#canvas");
    const size = axis === 0 ? canvas.clientWidth : canvas.clientHeight;
    return Math.max(1, Math.round(size * (globalThis.devicePixelRatio || 1)));
  },

  // Results live in the player's storage: the game frame has none of its own.
  gb_store_load__deps: ["$stringToNewUTF8"],
  gb_store_load() {
    try {
      const value = globalThis.gizletInput?.storage?.getItem("io.gizlet.gpu-bench.results.v1");
      return value == null ? 0 : stringToNewUTF8(value);
    } catch (error) {
      console.warn("Could not read saved results", error.message);
      return 0;
    }
  },
  gb_store_save__deps: ["$UTF8ToString"],
  gb_store_save(json) {
    try {
      globalThis.gizletInput.storage.setItem("io.gizlet.gpu-bench.results.v1", UTF8ToString(json));
      return 1;
    } catch {
      return 0;
    }
  },

  // 0 and 1: the GPU's vendor and renderer, unmasked where the browser allows;
  // 2: browser and system; 3: logical processors.
  gb_web_info__deps: ["$stringToNewUTF8"],
  gb_web_info(which) {
    let text = "";
    try {
      if (which <= 1) {
        // Asking the canvas again returns the context raylib made.
        const gl = Module.canvas?.getContext("webgl2") ?? Module.canvas?.getContext("webgl");
        const ext = gl?.getExtension("WEBGL_debug_renderer_info");
        if (ext) text = gl.getParameter(which === 0 ? ext.UNMASKED_VENDOR_WEBGL : ext.UNMASKED_RENDERER_WEBGL) || "";
      } else if (which === 2) {
        const ua = navigator.userAgent;
        const match = (re) => re.exec(ua)?.[1];
        const browser = match(/Edg\/(\d+)/) ? `Edge ${match(/Edg\/(\d+)/)}`
          : match(/Firefox\/(\d+)/) ? `Firefox ${match(/Firefox\/(\d+)/)}`
          : match(/Chrome\/(\d+)/) ? `Chrome ${match(/Chrome\/(\d+)/)}`
          : match(/Version\/(\d+)[\d.]* Safari/) ? `Safari ${match(/Version\/(\d+)[\d.]* Safari/)}`
          : "Browser";
        const system = /iPhone|iPad/.test(ua) ? "iOS" : /Android/.test(ua) ? "Android" : /Mac OS X/.test(ua) ? "macOS"
          : /Windows/.test(ua) ? "Windows" : /CrOS/.test(ua) ? "ChromeOS" : /Linux/.test(ua) ? "Linux" : "";
        text = [browser, system].filter(Boolean).join(" · ");
      } else if (which === 3) {
        text = String(navigator.hardwareConcurrency || "");
      }
    } catch { /* leave it empty */ }
    return stringToNewUTF8(text);
  },
});
