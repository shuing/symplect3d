English | [日本語](ai-image-prompt-workflow.ja.md) | [简体中文](ai-image-prompt-workflow.zh-CN.md) | [All prompts](README.md)

# Tips for combining image generation with a coding agent

How to model and develop the look of a `symplect3d` scene by handing a coding agent reference images, made with GPT-image, Nano Banana or a similar tool, together with a structured prompt.

With text alone, the agent has to guess much of the proportions, silhouette, palette, material mood and lighting. A reference image shows the target, and you can put it next to the result. Any coding agent that can read images will do, from any vendor (Claude Opus, Claude Sonnet, OpenAI GPT / Codex, Gemini Neon and others). This repository has not measured how much it helps (see [what has been checked](#what-has-been-checked)).

## Step 1: Make clean reference images

**For objects, characters and garments, ask for a three-view turnaround**: front, side and back on a plain background with even light.

```text
Three-view turnaround of <subject>: front, side and back from left to right, the same
subject, scale and pose in all three. Close to orthographic. Plain light gray studio
background, even soft light, level ground line. Clean, readable silhouette.
No text, logo, watermark or frame.
```

**For environments and light, ask for a moodboard or keyframe** that settles the palette, shadow direction and atmosphere.

```text
One concept frame of <place and time of day>, 16:9.
The direction of the key light and of the shadows must be readable. Build the palette
around <main colors>. Any signage is fictional. No real brands, logos or watermarks.
```

The result may not follow the request. The three views can disagree in the number or place of parts. Compare them before you hand them over, and decide which one is right.

Examples of coding agents with built-in image generation are in [section 4 of the craft tips](../docs/craft-tips.md#4-working-with-a-coding-agent).

## Step 2: Hand over the images with a structured prompt

Images alone do not say how closely to match them or what should move. State these in text.

- The `symplect3d` version
- What to match from the image (silhouette, proportions, palette, key details)
- What to simulate (gravity, waves, snow, cloth, camera tracking)
- Lighting and shadow requirements
- Resolution, frame rate and length
- The Beauty and Clay check

A template you can paste:

```text
Use the attached reference images as the target and build this scene with symplect3d
<version>. Create a standalone Rust crate outside the symplect3d repository that depends
on symplect3d.

Subject and setting: <description>

Match from the images:
- Silhouette and proportions (reference size: <for example 1.7 m tall>)
- Palette and material mood
- Key details: <list>
Do not build these, even if the images show them: <list>
If the images disagree, follow <for example the front view> and report the difference.

Simulate: <for example cloth that hangs under gravity, waves, falling snow;
camera tracks the subject>
Light and shadow: <key light direction, time of day, contact shadow requirements>
Output: <width>x<height>, <fps> fps, <seconds> s
Check: QaReport for Beauty and Clay with pass=true, geometry_parity_mismatch_px=0 and
clay_max_chroma_diff=0.

Only look at the reference images. Do not embed them in the output or repository, and do
not ship traced copies. Implement geometry, shaders and physics as Rust code.

How to work:
1. Render low-resolution check images (preview/*.png), open them yourself and compare them
   side by side with the reference.
2. Fix silhouette, then shadows, then materials, then collisions.
3. Stop and report if the same problem survives three fixes, or if you no longer see
   improvement.
4. Start the 4K render only after I have checked the previews.
5. Report what you measured, what you looked at and what you did not check separately.
```

To leave the 4K render to the agent as well, replace step 4 with "start it once the check images pass your review".

## Step 3: Have the agent look at its own renders before 4K

1. Ask for a low-resolution turnaround from the same directions as the reference, and a contact sheet that follows the motion.
2. Ask for side-by-side images with the reference, and have the agent open them.
3. Fix in this order: silhouette and proportions, shadows and contact, materials, collisions and interpenetration.
4. After each fix, render the same view and frame again and compare.
5. Before the final render, check a few 4K stills of key moments.

`pass: true` only shows that Beauty and Clay share the same geometry and that Clay is gray. It does not judge the likeness to the reference. Look for yourself. The [tips for dressed soft-body shots](dressed-softbody-tips.md) give an example that compares silhouette overlap in numbers.

## Step 4: Shape and light first, rights clean

- **Settle shape and light first.** Before any texture, the subject should read in Clay. See the [craft tips](../docs/craft-tips.md) for the order of work and for albedo textures without baked-in light.
- **Keep reference images outside the repository.** Treat them as private or external guides, and commit no third-party or watermarked image to an MIT repository. The source check of this repository rejects unregistered image files.
- **Build in code.** With geometry, shaders and physics in Rust, running the same build again on the same machine, on the CPU, with the same parameters and inputs gives the same frames, provided your scene code does not depend on unseeded randomness, the clock or thread order. For bit-exact frames across platforms, also use `math::portable` for transcendental functions and keep the order of operations. Check by rendering twice and comparing; `render --proof` with `verify` does this for the built-in scenes only. GPU output is not byte-identical to the CPU.
- **Keep records.** For each image, note the tool, model, date and full prompt, and read the current terms of the service. Do not ask for real people, brands or characters that belong to someone else. Before you send your own photos or other people's to an external service, check that you may.
- **For external assets**, check the terms of each one, such as a public-domain dedication, and follow [section 6 of the craft tips](../docs/craft-tips.md#6-using-external-assets-safely).

## What has been checked

| Item | Status |
| --- | --- |
| Comparison of prompts with images against text alone | **Not done.** No gain in accuracy or iterations has been measured |
| An end-to-end run of the steps and prompts on this page | **Not tried** |
| The agents and image services named above, with this workflow | **Not tried** |
| The [two v0.5.0 films](v050-snow-crab-asmr-tips.md) | They only looked at reference photos supplied by the owner and did not follow this workflow |
