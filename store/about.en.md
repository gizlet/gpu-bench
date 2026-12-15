## Find out what your GPU really does

Most handhelds show 60 FPS whether their GPU could draw 61 frames a second or 300. GPU Bench runs its tests off-screen, where the display's limit does not count, and times them in batches that wait for the GPU to finish. Every device draws exactly the same frames, so the scores line up across handhelds, desktops and browsers.

## Six tests

- **Fill rate**: eight full-screen layers of blended texture.
- **Shader ALU**: a procedural landscape with lighting, almost no texture reads.
- **3D geometry**: about 24,000 triangles a frame from static buffers with hardware instancing.
- **2D batching**: thousands of small quads in 32 clipped regions, the way 2D games and menus draw.
- **Texture bandwidth**: four trilinear samples from two large mipmapped textures per pixel.
- **Combined scene**: 3D ground and rocks, sparks and a HUD, plus a run at your screen's own resolution with average FPS and 1% lows.

Each test then draws a frame whose pixels it predicts. If the driver draws something else, the test fails instead of scoring.

## Compare devices

Results are saved as files. On a Gizlet OS handheld they also go to the **Gizlet GPU Bench** folder in your home folder: copy results from other handhelds or computers there, and **Results & compare** shows them side by side, test by test. It warns you when the two results ran different systems or drivers, because then the gap is not only the hardware.

The **thermal stress** test runs the scene for three minutes and charts frame rate and temperature, so you can see whether a handheld slows down as it warms up.

## Tips

- Plug the handheld in and let it cool down before a run; heat and low batteries lower the clocks.
- 1000 points is meant to be an R36S V30 on Gizlet OS. The reference values are still estimates until they are calibrated on that handheld; differences between devices are already right.
- Press **Select** to switch between Chinese and English.

## Credits

Built with [raylib](https://www.raylib.com/), [rayui](https://github.com/gizlet/rayui) and [gizlet-device-input](https://github.com/gizlet/device-input). Source: [github.com/gizlet/gpu-bench](https://github.com/gizlet/gpu-bench) (MIT).
