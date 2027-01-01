# Store art

Everything here is drawn by the app itself: `./scripts/dev.sh shots SAVE_DIR` captures the screenshots at 1024×768, the cover at 1920×1080 (the combined scene without its HUD, plus the name) and the icon at 1024×1024, in hidden windows. The code for the cover and icon is the `art` module in `src/main.rs`.

The ranking, result, compare, features and home screenshots were captured on an R36MAX2 (1024×768 screen) with results that it made in the app: with Mesa, with the G31 driver of the same system, and the packed reference results. The running and stress screenshots are live runs on that handheld. To capture them there, run the app once for each scene with `GPU_BENCH_SCENE`, `GPU_BENCH_CAPTURE` (the path of the PNG) and `GIZLET_SAVE_DIR` set as in `scripts/shots.sh`, while the launcher is stopped.
