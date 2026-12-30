# ComfyUI Simple H3 Chain

> **Note:** I'm not a professional developer. I built this for my own MiniMax H3
> workflow, so it may have bugs or rough edges. If something breaks, please
> open an issue with your workflow and the console error, and I'll do my best
> to fix it.

Focused orchestration for the current Ref2VA, FL2VA and still-image workflows.
Native MiniMax H3 model loading, conditioning, sampling and decoding remain
unchanged. Context Loop does not need to be installed separately.

## Example workflows

`example_workflows/` (also in ComfyUI's Templates, under ComfyUI-SimpleH3Chain): Ref2VA, I2V and T2V with [Director Chat](https://github.com/elgalardi/ComfyUI-Director-Chat), the Clip Bin and Continue, on Minimax-h3 Singularity Ref2VA v2 with the DMAD 4-step LoRA, in one pass. Add your own second pass from there. The example workflows use the core node Model Attention Backend: they need a recent ComfyUI (0.38 or newer).

In these workflows the Clip Bin is what the chat watches: on 🎞 Continue it sends the LLM still frames of the newest clip (four moments and the last frame, only for the LLM, never to H3), and Previous Clip carries that clip on from its saved latent.

## Experimental composed AV context

On **Simple H3 Context**, select `context_type=composed_av` to compare with
`masked_av`. Existing connections stay unchanged; use a new output/run name
because context mode is part of checkpoint identity. Restart ComfyUI and refresh
the browser to load the appended mode. No director/LLM change is required.

The picture prefix remains 39 frames: a native 5-frame window near the first
quarter of the previous scene's delivered footage, followed by its exact final
34 frames. Selection is temporal, not a detector of wide shots, clothing or
scene changes. The windows are copied from the saved base sampled latent with
matching H3 phases; no full RGB decode, VAE re-encode or additional sampling pass
is introduced. Audio retains the original uninterrupted 39-frame tail and its
existing feathering. The entire composed prefix is trimmed once from delivery.

The first scene stays unchanged. Imported first-scene context uses the existing
guide route; composition starts after a generated scene. Short history without
a separate native earlier window falls back to ordinary masked AV. Existing
checkpoints retain full base latents, so continuation/resume uses the same
selection without a new persistent tensor cache. The HQ pass still protects its
normal recent HQ tail rather than composing or re-decoding earlier HQ footage.

The appended **composed_memory** selector defaults to `Previous Scene` (unchanged).
Choose `First Scene` to use scene 1's earlier five-frame window from scene 3 onward,
while the immediate predecessor still supplies the final 34 picture frames and
all carried audio. Scene 2 uses the normal composed context. The first checkpoint
is integrity-checked and only the small video window is materialized; no full RGB
decode or persistent tensor cache. Resume uses that same saved active-lineage scene.
Use a new run name after switching this selector. Keep `Previous Scene` for stories
whose wardrobe/location intentionally evolves: First Scene is a fixed visual anchor,
not an automatic detector of narrative changes.

### Keystone (degradation protection for long continuations)

`SimpleH3ChainContext` has a **keystone** switch (off by default). On, every
continued clip gets the first latent of the clip that started the take (the
first clip made with Use, before any drift) locked into its first carried frame,
so colour and brightness drift cannot stack up clip after clip. The keystone is
saved in each clip's `.h3ctx.safetensors` and travels with the take; starting a
new scene starts a new keystone. That carried frame is never delivered (the
one-pass route puts the real frame back). Method: roycho's keystone
([NerdNotes](https://github.com/roycho87/NerdNotes) /
[Geiru Context Suite](https://github.com/roycho87/geiru_context_suite)).

Durations now snap to the H3 lengths that are also multiples of 3 (90, 141,
192, 243, 294, 345 frames): only these put a clip's end and its carried context
exactly on the audio grid (40 audio steps a second against 24 frames), so the
carried sound cannot drift and build up down a chain. 10 s stays 243 frames.

`SimpleH3UltimateUpscale` has an **hq_pass** switch: off sends the first-pass
latent on unchanged as the finished clip (one-pass tests). Keep the same setting
for every clip of one final video.

This is a fixed two-window experiment, not Context Loop's full arbitrary-source
builder or an assistant. It may recover appearance outside the last camera
view, but can also reinforce outdated wardrobe/location or weaken continuity.
Compare short runs with the same positive seed; return to `masked_av` if joins
or intentional appearance/location changes worsen. No paid model test has been
run as part of this implementation.

## Included nodes (30)

- Scene chain: `SimpleH3ChainPlan`, `SimpleH3ChainLoopStart`,
  `SimpleH3ChainCurrent`, `SimpleH3ChainContext`, `SimpleH3LoopTrim`,
  `SimpleH3ChainSegmentSave`, `SimpleH3ChainLoopEnd`, `SimpleH3ChainAssemble`.
- Prompt plan: `SimpleH3CompactContinuousPlanJSON`.
- One-node finish: `SimpleH3ChainSaveFinish` (Simple H3 Finish Clip (to Clip
  Bin)). Replaces Segment Save + Chain End + Assemble Final Video: it saves each
  scene, continues the loop (it is the loop's end, so connect `flow` straight
  from Loop Start) and, after the last scene, joins them into the run's clip, a
  temporary file. It has no preview and keeps nothing in output: connect
  `video_path` to the Clip Bin, which keeps, shows and joins the clips. Next to
  the clip it saves the last scene's sampled AV latent and context frames
  (`.h3ctx.safetensors`), which travel with the clip into the Clip Bin.
- Continue from the last clip: `SimpleH3PreviousClip` (Simple H3 Previous Clip
  (Continue)). With `continue_previous` on (connect the `continue` output of
  Director Chat), the newest clip of the Clip Bin becomes the run's
  continuation context, prepared like Existing Video — Continuation Context
  without prepending it: the new clip starts where the previous one ended and
  holds only the new part. When the clip has the latent Finish Clip
  saved, the first scene continues the same take with masked AV, exactly as
  scenes continue inside one run (no texture or quality jump at the join);
  clips without it (made elsewhere or before this version) are continued from
  their video through the VAE guide, as before. Off, or an empty bin: the run
  starts fresh. Connect `external_context` to Simple H3 Start / Resume. Leave
  its `bin_name` empty: it uses the Clip Bin of the same workflow.
- One place for your files: the Clip Bin's `bin_name`. Leave the Plan's
  `output_name` empty too: its working files (checkpoints, temporary
  previews) go to `<bin_name>/_work`, emptied the first time a new ComfyUI
  session uses it.
- Clip bin: `SimpleH3ClipBin` (Simple H3 Clip Bin (Preview & Pick)). Connect
  `video_path` of Simple H3 Assemble Final Video; each run's finished clip is
  copied into `output/<bin_name>/clips` (the chain replaces its own clip on the
  next run), and the node shows every saved clip with a player. Pick the good
  ones in the order they should play and press Assemble: they are joined into
  one final MP4 in the bin folder (the video stream copied when the clips match,
  otherwise a single H.264 re-encode; the sound is rebuilt clip by clip to each
  clip's exact video length, with silence where a clip has none, so it never
  drifts however many clips are joined), and after a
  confirmation every clip in the bin is deleted. The final has its own Pick
  button: pick it first, then the clips made after it, and Assemble saves a new,
  longer final (the earlier one stays saved). Every final carries the ComfyUI
  workflow of its newest clip (saved with each clip when it enters the bin),
  so dropping the final on ComfyUI loads the settings it was made with. With
  Director Chat (ComfyUI-Director-Chat) in the workflow, each clip keeps the prompt
  that made it (shown on its card) and every final saves the prompts of its
  clips, in order, in `<final>.prompts.txt` next to the video. Clips the
  chat's Auto Review turns down go to the bin's `rejected` folder with a note
  of the problem (emptied with the session). Suggested Assemble Final Video
  settings: `save_output` off and `preserve_recovery` on, so the scene and final
  players keep their files, each run replaces the previous run's files, and no
  per-run finals pile up. Needs ffmpeg on the PATH or the imageio-ffmpeg package.
  Each ComfyUI session starts with an empty bin: the first time the bin is used
  after a start, the clips left from the earlier session (and the chat's
  `rejected` clips) are deleted and takes are numbered from `take_0001` again.
  Saved finals are kept.
- Base context decode: `SimpleH3BaseContextDecode` decodes the aligned tail only
  when Plan's `base_preview=false`; it displays no video and avoids a full base decode.
- Existing-video continuation: `SimpleH3ExistingVideoContext` prepares a base-size
  tail for Start / Resume. When `prepend_original=true`, the original is
  normalized to 24 fps and the optional delivery canvas before final assembly.
- Frame routing: `SimpleH3FrameGate`.
- Local video preview: `SimpleH3DirectEditPreview`. With `save_output=false`,
  one temporary MP4 per node is overwritten rather than creating saved copies.
  Set `preview_output_subfolder=Sexy AI Studio/Previews` to keep these
  overwrite-only files under the output directory instead of the temp directory.
- Optional model LoRA: `SimpleH3OptionalLoraLoader`.
- Smaller text encoder: `SimpleH3TextEncoderKey` turns a Load CLIP (Qwen 3.5,
  Qwen 3.8, Gemma 4...) into a text encoder H3 understands, using a Plato's Key
  file from `ComfyUI/models/clip_projections/`. It runs the Plato's Key runtime
  of ComfyUI-H3-Text-Encoders (vendored in `third_party/platos_key`): pk_lora
  keys, reference pictures through the encoder's vision tower when the key
  supports it, token alignment and the first-word fix. Unlike the original
  node, the key survives LoRA loaders and CLIP Set Last Layer.
- Optional upscale: `SimpleH3LatentUpscaleResolution`, `SimpleH3LatentUpscaleRefine`.
- Ultimate upscale: `SimpleH3UltimateUpscale`, `SimpleH3UltimateUpscaleAdvanced`, `SimpleH3LatentUpscaleParams`,
  `SimpleH3LatentUpscaleWithModelParams`, `SimpleH3TemporalSplitParams`,
  `SimpleH3SpatialSplitParams`. See [ULTIMATE_UPSCALE.md](ULTIMATE_UPSCALE.md)
  for the default `keep_model_loaded` behavior and memory tradeoffs.
- Still image: `SimpleH3ImageBatchPrepare`, `SimpleH3ImageSampling`,
  `SimpleH3ImageDecode`, `SimpleH3ImageSelect`.
- Canvas calculator: `SimpleH3DimensionsScale` takes numeric `width` and `height`,
  scales their pixel area to the selected decimal megapixels, and rounds both
  outputs to the nearest positive `multiple` (default 32). Aspect ratio and pixel
  area are approximate after rounding. It does not resize an image or latent and
  works independently of the generation model.

## Two-pass scene delivery

For base generation followed by Ultimate Upscale, connect the raw **base**
sampler output and trimmed **base** images to Save Scene's checkpoint inputs
and Loop End. Connect trimmed **refined** images to Save Scene's optional
`delivery_images`, and refined trimmed audio to its audio input. Use the same
Context trim contract on both branches. With a regular full-scene base decoder,
keep `base_preview=true`. For tail-only operation, use `SimpleH3BaseContextDecode`,
set `base_preview=false`, and connect that tail directly to checkpoint/Loop End
image inputs. Set the refined Trim's `delivery_frames=true` so it still trims
the complete HQ decode. See [ULTIMATE_UPSCALE.md](ULTIMATE_UPSCALE.md) for refined
prefix protection and checkpoint wiring.

Connect final `delivery_width` and `delivery_height` to Chain Plan together.
These dimensions participate in the generation fingerprint and imported-video
validation, without changing the base sampling/context canvas. The final
assembly uses refined MP4 segments; resume checkpoints retain base latents.
Older graphs without these optional inputs keep their existing behavior.
Save Scene's `show_preview=true` displays its saved MP4 directly. Connected
audio is muxed without re-encoding the video; a separate Direct Edit Preview
is not needed. There is no approval pause.

`SimpleH3ExistingVideoContext` accepts either native VIDEO or decoded
IMAGE/AUDIO, never both routes. Imported videos must contain enough frames for
the plan's context (39 frames for Masked AV). It does not provide a streaming
decoder: loading a long video can require substantial system RAM.

## First / last frame routing

`SimpleH3FrameGate` passes the original first frame only in scene 1 and omits it
for continuations. The optional last frame passes through in every scene.
Output slots are first frame (0), first-scene flag (1), status (2), last frame (3).
It does not resize or copy images. Replace `MiniMaxH3ChainFirstSceneImage` with
this node when migrating FL2VA from Context Loop.

## Shared seed and output

Connect one `PrimitiveInt` to the director, sampler, and compact plan's `seed`.
The plan records the supplied seed on each scene. Connect/assign the sampler
steps to the plan's optional `steps` input when changing the default of 6.

The Studio workflows use `Sexy AI Studio/Video`, `Sexy AI Studio/I2V` and
`Sexy AI Studio/Images` under ComfyUI's output directory. Scene files, checkpoints
and previews belong to the configured run folder. Still-image dimensions support
up to 6144 pixels per axis, aligned to 32; high resolutions require sufficient VRAM.

The optional learned upscale requires `Comfyui_Minimax_h3_latent_Upscaler` and
its compatible model only when enabled. ComfyUI provides the native H3 nodes;
other workflow dependencies such as KJNodes are separate packages.

## Install and compatibility

Clone this repository into ComfyUI/custom_nodes and restart ComfyUI. Update
existing installations with `git pull`. The September 2026 cleanup removes
experimental storyboard, review and alternate refinement node IDs. Older
workflows using those IDs require a prior revision.

`stable_engine` is retained internal runtime code required by the scene chain,
not another installed node pack. See THIRD_PARTY_NOTICES.md and LICENSE.

Offline frame-routing checks: `python -B tests/test_frame_gate.py`.
These checks do not load models or execute ComfyUI generations.
# Source-video editing in exact blocks

`Source Video — Metadata Only Plan` removes the initial one-frame loader entirely.
Select the input file in the single VHS Upload loader inside the loop, with cap/skip
connected to VHS Block Parameters. The plan resolves that chain's selection from the
submitted graph and reads duration/dimensions with FFprobe only. Its width/height
outputs preserve the former canvas pixel budget and 32-pixel rounding; no frames
are decoded for sizing. The workflow's `simple_h3_full_source_preview` property makes
this VHS node preview the full source, independently of generation cap/skip. It only
changes browser-preview parameters, not loader inputs or generated frame counts.

For VHS loading, select the input file directly in `VHS Load Video (Upload)`.
This initial loader uses `frame_load_cap=1` for canvas sizing; connect its `video_info`
directly to `Source Video — VHS Block Plan`. The plan reads the upstream Upload
selection from the submitted graph and outputs `video_path`; connect that output to
`VHS Load Video (Path)` inside the loop. No pasted path or second selection is needed.
The plan uses the full source duration, capped by `max_seconds`.
Inside the loop, Current's state feeds `VHS Block Parameters`; connect
its outputs to the second loader's `frame_load_cap` and `skip_first_frames`.
Send that loader's IMAGE and the same state to `Prepare Loaded Block`, then route its
real frames to Driven and its H3-padded frames to the VAE. Both VHS loaders must use
`force_rate=24`, `select_every_nth=1`, `format=None`, with no VAE or Meta Batch attached.
The final block loads only the remaining real frames. VHS/OpenCV traverses skipped
frames, so later blocks can take longer than the seek-based file loader below.

For source-motion transfer choose `transfer_av` / audio `match_video` in Context.
This mode keeps the protected 39-frame generated AV/HQ prefix, but VHS loads the
real preceding source frames together with each new block. Driven receives only
the new real window; `encode_frames` includes the real pre-roll for Ref2VA and
VAE encoding. Intermediate block lengths snap near the requested duration to the
native H3 grid, avoiding frozen tail padding in the next context. Only the final
block can have tail padding, excluded from delivery. Source timing and total
duration remain exact; a nominal 10-second block is not always exactly 240 frames.
No full-source decode, extra LLM call, SAM or ControlNet is introduced. Start in a
new output folder after switching modes; generated motion/audio still require
visual testing and are not guaranteed seamless.

For the unchanged continuous source-edit behavior choose `masked_av` / audio `match_video` in Context.
VHS Block Plan automatically follows its connected chain's Context mode, even if
its standalone `masked_av` fallback widget is stale. Each continuation generates an extra
39-frame protected AV prefix without moving the source block boundaries. Prepare
Loaded Block adds a placeholder prefix that Context replaces with the previous
generated latent; Driven still sees only the new source window. Delivery trims the
repeated head and H3-grid tail, retaining the exact source duration. This explicit
source timeline disables final-scene overlap compensation. Keep the protected-HQ
upscale state/checkpoint connections and start a new output project after changing
context mode. AV context helps continuity but does not guarantee identical music
or voices across generations.

Continuous source blocks pass the first and previous accepted generation prompts
to the director as continuity memory, including when resuming from saved segments.
Established appearance and audio remain the reference contract; current source
frames guide new actions and visible transitions. This adds no extra LLM call.

For file-based input use `Source Video — File Block Plan` and `Source Video — Load Current File Block`.
The plan probes metadata and decodes just one canvas frame, not the whole video. Connect its `source`
output to the file-block node and Current's state to that node inside the loop. Each iteration seeks
to its start time and decodes only its own window at 24 fps. FFmpeg/FFprobe must be on PATH.
Use an absolute local video path; `max_seconds=0` plans the full file, otherwise it limits the planned
duration without loading that many frames up front. Short final blocks retain their source duration.
File identity uses resolved path, size and modification timestamp, not a decoded-frame hash.
The uploaded/decoded IMAGE-batch nodes below remain available, but do not avoid full-video decoding.

`Source Video — Block Plan` partitions a decoded **24 fps** IMAGE batch into exact source windows (default: 10 seconds). `Source Video — Current Block` sends only the current real window to Driven and a tail-padded, H3-valid version of that same window to the VAE. Use `source_control_cut` with audio context off; this source-timeline path does not add the 39-frame extension overlap. Delivery Trim removes the grid-padding tail, including on a short final block.

Run the director inside the loop with Scenes=1, Hold=false and Cut=false. `Source Block — Director Prompt` extracts its one scene prompt and records the actual text in checkpoint state. The original request identifies the resumable plan; saved prompt/media/checkpoint artifacts retain their integrity checks. Source content fingerprints distinguish videos with identical dimensions and frame counts. Each block executes its own director analysis/generation, so API usage grows with block count. Generated audio remains supported; copying the source soundtrack is a separate workflow choice.

For original-audio conditioning, `Prepare Loaded AV Block` accepts the **same block VHS loader's AUDIO output**. One `use_video_audio` switch can control that node and final assembly. Enabled, `guide_audio` includes VHS's existing skip/cap and transfer pre-roll, with only native-grid tail silence added; connect it to the base native `MiniMax H3 Add Guide` audio input. `Audio Guide — Optional Native Add Guide` applies that same audio to HQ conditioning without adding another video guide. Disabled or without a source audio stream, it passes conditioning through unchanged. Original-audio final assembly uses the source soundtrack from the beginning up to delivered duration; this is independent of the current loop block's offset. No extra video frames or director API calls are required. Audio guidance is conditioning, not a guarantee of exact generated lip sync.

## Learned 2D latent upscale

`SimpleH3LatentUpscale2D` (Simple H3 Latent Upscale — Learned 2D) is bundled with this package and needs no external LBH node installation. It uses LBH-compatible 2D checkpoints in `models/latent_upscale_models`, including `minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors`. Download weights from https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler. Supports target dimensions, scale or megapixels, sharpness 1–6, and temporal chunking. Video-only and joint H3 AV latents are accepted; audio and metadata are retained, and video masks are resized with nearest-neighbor sampling.

When using an external upscale before Ultimate Upscale in a scene chain, connect the original first-pass latent to Ultimate Upscale `base_context_latent`. Feed the upscaled AV latent to its normal `latent` input. This keeps low-resolution continuation separate from the protected HQ tail. Existing internal-upscale workflows need no change. See THIRD_PARTY_NOTICES.md for LBH attribution.

## Support

If this saves you time, you can buy me a coffee on
[Ko-fi](https://ko-fi.com/davidgalardi). Thank you!

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/davidgalardi)
