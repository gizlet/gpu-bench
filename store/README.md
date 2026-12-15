# Store art

Everything here is drawn by the app itself: `./scripts/dev.sh shots SAVE_DIR` captures the screenshots at 1024×768, the cover at 1920×1080 (the combined scene without its HUD, plus the name) and the icon at 1024×1024, in hidden windows. The code for the cover and icon is the `art` module in `src/main.rs`.

The result, compare and home screenshots show two real results from one Mac with an Apple M2 Max: a native macOS run (`gpu-bench --run-all`) and a run of the web build in Chrome on the same GPU. The running and stress screenshots are live runs on that Mac. Replace them with handheld captures (from an R36MAX2, which has a 1024×768 screen) once results from Gizlet OS handhelds exist.
