# wand-writer

Wand Writer is a browser-based air-drawing studio with a pastel pink cartoon interface, glowing pink ribbons, twinkling glitter particles. It lets you draw in the air using your webcam and hand movements, clear your canvas, and save your artwork as a PNG.

**Live Demo:** [https://khatisani.github.io/wand-writer/](https://khatisani.github.io/wand-writer/)

![Wand Writer UI and Pink Air Drawing](assets/screenshot-1.png)
![Wand Writer Glitter Trail and Watermark](assets/screenshot-2.png)

## Features
- **Index-Finger Air Drawing:** Raise your index finger while folding other fingers to draw glowing pink strokes; fold fingers to pause.
- **Animated Glitter Particles:** Four-point stars and sparkles burst around your wand tip with a capped particle pool for smooth frame rates.
- **Exportable Artwork with Watermark:** Save your canvas as a PNG with the **Wand Writer / by Khatisani** watermark included.
- **Friendly Camera & Permission States:** Displays clear messages and a **Try Again** button if camera access is blocked or no webcam is detected.

## How It Works & Performance Choices
- **Browser Hand Tracking:** Uses `@mediapipe/tasks-vision` (`HandLandmarker`) in `VIDEO` mode with `CPU` delegation so the app runs cleanly as a self-contained `index.html`.
- **Steady Tracking & Smooth Strokes:** Combines `640x480` camera capture, exponential smoothing, a tracking grace window, and a short draw-grace buffer to reduce mid-stroke breaks and false triggers.
- **Fast Canvas Rendering:** Uses multi-pass strokes instead of heavy per-frame `shadowBlur` passes and caps active glitter particles to keep motion responsive on Intel hardware.

## Running Locally
Because browsers restrict webcam access (`getUserMedia`) on `file://` URLs, serve the folder over a local HTTP server:

```bash
python3 -m http.server 8000
```
Then open `http://localhost:8000` in your browser and click Start Camera.