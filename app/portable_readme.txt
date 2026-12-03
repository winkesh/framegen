Framegen (portable)
===================
Frame generation for any game: it captures the game window and shows extra in-between frames, like Lossless Scaling.
A game capped at 30 fps can look like 120 fps.

NEEDS
  - An NVIDIA RTX 30, 40 or 50 series GPU (desktop or laptop). RTX 20 / GTX cards won't work.
    The engines next to Framegen.exe are built for an RTX 3050 (fastest there; other RTX 30 cards usually load them).
    If Framegen says the engine failed to load, copy the 3 files from "engines for other RTX GPUs" over them:
    those run on any RTX 30/40/50 card, a little slower.
  - A recent NVIDIA driver (580 or newer; update it from nvidia.com or the NVIDIA app if Framegen won't turn on).
  - Windows 10 (2004 or newer) or Windows 11.
  - The game in BORDERLESS (or windowed fullscreen) at exactly 1920x1080. Other resolutions aren't supported yet.

USE
  1. Unzip this folder anywhere and run Framegen.exe. Its icon appears by the clock.
  2. Cap the game's frame rate (in the game, or in the NVIDIA app), e.g. 30, 40 or 60 fps.
     Turn OFF the game's own frame generation (FSR / DLSS / XeSS frame gen) so they don't stack.
  3. In the game press Ctrl+Alt+F to turn Framegen on or off. Ctrl+Alt+Q quits.
     A small badge in the top-left corner shows it's on, the fps and the GPU temperature.

  Multiplier (tray icon menu): how many frames are shown per game frame. It steps down by itself when the game
  runs too fast for the screen (fps x multiplier must stay under your refresh rate, e.g. 144 Hz).
    30 fps cap -> 4x (120)     40 fps -> 3x (120)     60 fps -> 2x (120)
  Model (tray menu or Ctrl+Alt+N): Cool is the fastest, Quality the sharpest. Cool is the default.
  GPU clock cap (tray menu): runs the GPU cooler while Framegen is on. Off by default; it only works when
  Framegen.exe is started with "Run as administrator". On an RTX 3050 laptop: 1400 MHz was enough for COD and
  AC Black Flag (about 70-74 C, no throttling), Cyberpunk needed 1600-1800. Ctrl+Alt+K runs a 21-minute test in
  the game you're playing and writes the best cap to the log.

TIPS
  - Best for single-player games. It adds a little input lag (about one game frame), so not for competitive shooters.
  - Leave headroom: the game should hold its fps cap with the GPU not maxed out, or it will stutter.
  - The log (tray menu > Open log) records fps, temperatures and any problems every 10 seconds.
  - It never touches game files or injects into games; it only reads the window like a screen recorder does.
