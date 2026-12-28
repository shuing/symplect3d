<h1 align="center"><picture>
  <source media="(max-width: 600px)" srcset="docs/images/cover-narrow.jpg">
  <img src="docs/images/cover.jpg" width="100%" alt="symplect3d. Mathematics as Truth. Motion as Art. A power pole and its wires against sunset clouds.">
</picture></h1>

<p align="center"><sub>Cover: a work by the owner, made with a separate renderer of their own. It is not output of the scenes built into this repository.</sub></p>

<h3 align="center">3D you can enjoy without an NVIDIA GPU</h3>

<p align="center">symplect3d draws pictures and films from formulas alone, with an ordinary processor.<br>Every picture comes as a pair: the finished image and the plain clay model underneath it.</p>

<p align="center"><b>English</b> · <a href="README.ja.md">日本語</a> · <a href="README.zh-CN.md">简体中文</a><br><br>
<a href="https://github.com/tuzuminami/symplect3d/actions/workflows/checks.yml"><img src="https://github.com/tuzuminami/symplect3d/actions/workflows/checks.yml/badge.svg" alt="Checks"></a></p>

**New here?** Just keep reading, or go straight to [your first picture](#draw-your-first-picture).<br>**Want the details?** The [guide](docs/guide.md) has every command, the math with the code behind it, and the measurements.

## One calculation, two pictures

<p><picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/versus.jpg">
  <img src="docs/images/versus.webp" width="100%" alt="A rocky coast. A line sweeps across the picture, with the finished image on its left and the same frame as gray clay on its right.">
</picture></p>

On the left is **Beauty**, the finished picture. On the right is **Clay**, the same moment with color and material taken away. The engine works out what is visible only once and paints that result twice, so the two outlines never drift apart. If a picture looks wrong, Clay tells you whether the shape or the paint is to blame.

## Water, ice, snow, stone

<p align="center">
  <img src="docs/images/gallery/11-waterfall.jpg" width="98.5%" alt="A small waterfall over mossy stones, built like a garden model on a wooden base.">
  <img src="docs/images/gallery/04-shampoo.jpg" width="49%" alt="Shampoo foam and drops running down green tiles.">
  <img src="docs/images/gallery/05-rocks.jpg" width="49%" alt="A boulder rolling down a dusty slope of stones.">
  <img src="docs/images/gallery/02-coast.jpg" width="32.3%" alt="A rocky coast with sea stacks under heavy clouds.">
  <img src="docs/images/gallery/03-tropical.jpg" width="32.3%" alt="Clear shallow water over white sand with a starfish.">
  <img src="docs/images/gallery/07-glacier.jpg" width="32.3%" alt="Ice falling from a glacier front into the sea.">
  <img src="docs/images/gallery/06-avalanche.jpg" width="49%" alt="An avalanche of powder snow running between trees.">
  <img src="docs/images/gallery/01-shoreline.jpg" width="49%" alt="Foam drawing lace patterns on wet sand.">
  <br><sub>Waterfall · foam and drops · rolling rocks · coast · clear shallows · glacier · avalanche · shoreline</sub>
</p>

Eight samples built on top of symplect3d. The engine drew the frames, found what is visible, wrote the files and checked them. Much of the look and motion of the materials was written for each sample, and **that code is not in this repository**.

The [requests given to the AI agents](prompts/README.md) are published with all ten samples, with templates you can try yourself.

## How a picture comes together

<p><picture>
  <source media="(max-width: 600px)" srcset="docs/images/stages-narrow.jpg">
  <img src="docs/images/stages.jpg" width="100%" alt="One picture of a stone ring in water, split into seven strips: distance, steps, depth, normal, clay, light and beauty.">
</picture></p>

A ring of stone standing in water, cut into the seven stages of its making. Everything here is in this repository, and [one command](#draw-your-first-picture) draws all seven.

1. **Distance.** Every point in space knows how far it is to the nearest surface.
2. **Steps.** A line of sight walks forward by that distance until it touches something. Bright means many steps.
3. **Depth.** How far each line of sight had to go.
4. **Normal.** Which way the surface faces, shown as a color.
5. **Clay.** The shape in plain gray light.
6. **Light.** Material, sun, sky and shadow. The brightest parts are still cut off.
7. **Beauty.** The brightness is eased into what a screen can show.

The pictures and their motion were imagined and put together by the owner and AI agents. By the owner's account, the first request went to GrokBot, to be implemented by GPT-6.3-Astra in Codex. Astra and Claude Opus soon rewrote it to suit GrokBot's virtual machine, and the work went on from there. [How it started](prompts/origin/README.md) has the longer story.

## The ideas behind the pictures

No formulas here, only the pictures. The curves and shapes are drawn from what the engine really computes. Each link leads to the math and to the lines of code.

### Walking by circles

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/march-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/march-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/march-dark.svg">
  <img src="docs/images/plates/march-light.svg" width="100%" alt="Side view of two rays leaving one eye. Circles along each ray show how far it may safely go. One ray shrinks its steps down to a rock and hits it, the other passes under a bar and misses.">
</picture></p>

Each circle is a safe distance: nothing is inside it. Step to its edge, ask again, and you reach the surface without ever passing through it.<br>[See the math →](docs/guide.md#42-distance-fields-and-sphere-tracing)

### Shapes that melt together

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/union-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/union-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/union-dark.svg">
  <img src="docs/images/plates/union-light.svg" width="100%" alt="Two discs joined with three values of k. At 0 they stay apart, at 0.5 a thin neck appears, at 1.0 they melt into one body. Dashed lines mark the original discs.">
</picture></p>

Put two shapes near each other and they join like drops of water. One number decides how eagerly.<br>[See the math →](docs/guide.md#43-smooth-union)

### Clouds out of noise

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/clouds-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/clouds-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/clouds-dark.svg">
  <img src="docs/images/plates/clouds-light.svg" width="100%" alt="Four steps from noise to a cloud: plain noise, noise faded out at the top and bottom of the layer, the part above a threshold, and the same part with its edges eaten away by finer noise.">
</picture></p>

Start with random blotches, keep only the thick parts, then nibble at the edges with finer blotches. What remains looks like a cloud.<br>[See the math →](docs/guide.md#45-noise-and-clouds)

### A sea made by adding

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/waves-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/waves-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/waves-dark.svg">
  <img src="docs/images/plates/waves-light.svg" width="100%" alt="A long swell, a shorter crossing swell and small ripples add up to one water surface. Foam appears near the crests.">
</picture></p>

A long swell, a shorter one crossing it, and small ripples. Add the three and you have a water surface.<br>[See the math →](docs/guide.md#46-waves)

### Motion that does not run away

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/phase-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/phase-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/phase-dark.svg">
  <img src="docs/images/plates/phase-light.svg" width="100%" alt="A swinging weight drawn as position against speed. The explicit Euler method spirals outward and its energy grows about tenfold in 60 steps. The semi-implicit method of the engine stays on a closed loop and its energy only wobbles.">
</picture></p>

A computer moves things in small steps, and small errors pile up. Move with the old speed and a swinging weight gains energy forever. Update the speed first and it keeps swinging. The second way is called *symplectic*, a word echoed in the name symplect3d. The blue ring shows how the engine moves its particles. The orange spiral is there only for comparison.<br>[See the math →](docs/guide.md#47-the-integrator-and-the-name)

### Cloth is a net

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/cloth-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/cloth-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/cloth-dark.svg">
  <img src="docs/images/plates/cloth-light.svg" width="100%" alt="Three moments of a linen sheet falling on a ball: flat, folding over it, and hanging in folds.">
</picture></p>

Let a net of threads fall a little, pull every thread back to its length, repeat. Folds appear by themselves.<br>[See the math →](docs/guide.md#48-cloth-and-threads)

### A bamboo fountain you can hear

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/shishi-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/shishi-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/shishi-dark.svg">
  <img src="docs/images/plates/shishi-light.svg" width="100%" alt="A bamboo tube fills, tips and knocks on a stone. Below, its tilt over 28 seconds and the sound of each knock, computed by the same simulation.">
</picture></p>

A shishi-odoshi is a bamboo tube that fills with water, tips over and knocks on a stone. Its tilt and its sound come from the same calculation, so the knock arrives when the bamboo does.<br>[See the math →](docs/guide.md#410-shishi-odoshi)

### From a scene to a film

<p><picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="docs/images/plates/pipeline-narrow-dark.svg"><source media="(max-width: 600px)" srcset="docs/images/plates/pipeline-narrow-light.svg"><source media="(prefers-color-scheme: dark)" srcset="docs/images/plates/pipeline-dark.svg">
  <img src="docs/images/plates/pipeline-light.svg" width="100%" alt="Flow from Scene to Fields to One hit, which splits into Beauty and Clay, joins again at QA and ends as Film. Each stop names its source file.">
</picture></p>

A scene is described by formulas. Lines of sight find what is visible, once. Beauty and Clay are painted from that, a check compares the two, and the frames become a film.

The guide also draws [soft shadows](docs/guide.md#44-soft-shadows), [light under the skin](docs/guide.md#49-light-under-the-skin), the [tone curve](docs/guide.md#411-tone-curve) and [dither](docs/guide.md#412-dither).

## Draw your first picture

**You need** [Rust](https://rustup.rs/) 1.85 or newer, with the C linker its installer asks for, and [Git](https://git-scm.com/). A graphics card is not needed.<br>
**Type** these three lines in a terminal. The first run also downloads and builds the libraries.

```bash
git clone https://github.com/tuzuminami/symplect3d.git
cd symplect3d
cargo run --release --example render_stages
```

**You get** seven pictures in `out/render_stages/`. These are `7_beauty.png` and `5_clay.png`. The text printed at the end is the check report, and `"pass": true` means the pair matches.

<p align="center">
  <img src="docs/images/stage-beauty.jpg" width="49%" alt="A ring of stone in calm water under a pink evening sky.">
  <img src="docs/images/stage-clay.jpg" width="49%" alt="The same ring in plain gray.">
</p>

Next, try one of the two built-in scenes, an evening sky with a power pole:

```bash
cargo run --release -- render --scene pole --samples 4 --out out/pole
```

`out/pole/` now holds a Beauty and a Clay image. Use `--scene shore` for a snowy beach. The [guide](docs/guide.md#3-installation--quick-start) continues from here with films, sound and checks.

## Works by the owner

Eight works by the owner. **None of them is output of the built-in scenes**, which are much simpler. The snowy shore and the evening sky were made with a separate renderer of the owner's own. The color and gray pictures here show different frames.

<p align="center">
  <img src="docs/images/work-winter-shore.jpg" width="98.5%" alt="Waves reaching a snowy beach below mountains.">
  <img src="docs/images/work-snow-edge.jpg" width="49%" alt="The melting edge of snow on wet sand in low sun.">
  <img src="docs/images/work-evening.jpg" width="49%" alt="A power pole and wires in front of orange and violet clouds.">
  <img src="docs/images/work-winter-shore-clay.jpg" width="32.3%" alt="The snowy shore in gray clay.">
  <img src="docs/images/work-snow-edge-clay.jpg" width="32.3%" alt="The edge of the snow in gray clay.">
  <img src="docs/images/work-evening-clay.jpg" width="32.3%" alt="The power pole and clouds in gray clay.">
</p>

<p align="center">
  <img src="docs/images/work-breaker.jpg" width="49%" alt="Spray bursting over dark wet rocks.">
  <img src="docs/images/work-breaker-clay.jpg" width="49%" alt="The same frame of spray and rocks in gray clay.">
</p>

Waves on rocks, one frame in Beauty and Clay. A work by the owner, made with GrokBot. The request was not kept.

## What it cannot do yet

- **Water that breaks.** The sea is a moving surface made of formulas. There is no 3D fluid simulation, no breaking wave and no foam made of separate bubbles.
- **Bent light.** Glass and clear water do not bend what lies behind them.
- **Other people's models.** It does not load 3D model files or photo textures. Shapes are written in Rust.
- **Drawing on a GPU.** Pictures are drawn by the processor. The optional GPU part only moves particles and computes noise.

Cloth, threads, leaves, skin, soap films and the bamboo fountain are parts for your own scenes. Each has an example program, but the two built-in scenes do not use them.

## Take part

Issues and pull requests are welcome, also those made with AI. [CONTRIBUTING.md](CONTRIBUTING.md) lists the checks to run, and [Releases](https://github.com/tuzuminami/symplect3d/releases) lists what changed. symplect3d is free to use under the [MIT License](LICENSE).
