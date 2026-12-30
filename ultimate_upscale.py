# Adapted from PlagueKind/ComfyUI-PlagueKind-Nodes (MIT).
# See licenses/PlagueKind-UltimateUpscale-MIT.txt. H3-only fork; optional explicit unloads.
"""SimpleH3 Ultimate Upscale - one node for the full latent re-enhancement loop.

Pipeline (auto, no graph wiring):
    input AV latent
      -> temporal split (outer loop)
      ->   latent upscale  (H3 3D upscaler, per chunk, video only)
      ->   spatial split   (inner loop)
      ->   per-tile sampling with preview
      ->   spatial stitch
      -> temporal stitch
      -> output AV latent

Helpers (frame/token mapping, re-anchoring, spatial tiling, seam blending,
stitching) are self-contained copies of the logic used by the
Comfyui-MiniMax-H3-LatentSplit project so this plugin has no dependency on it.

Frame/token mapping mirrors comfy.ldm.minimax.model:
  * video latent token k covers FRAME_PER_TOKEN[k % 5] = (1, 4, 4, 4, 4) pixel
    frames (periodic grid, 17 frames per 5 tokens)
  * audio latent frames run at FRAME_RESCALE = 5/3 per pixel frame (40 vs 24 Hz)

The H3 3D upscaler inference code (model classes, loading, normalization stats)
is copied from the Comfyui_Minimax_h3_latent_Upscaler plugin so it works with
the minimax_h3_latent_upscaler_3d checkpoints directly.
"""

import glob
import logging
import math
import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
import latent_preview
from comfy_api.latest import io
from comfy_extras.nodes_custom_sampler import Noise_RandomNoise

try:
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
except Exception:
    FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
    FRAME_RESCALE = 5.0 / 3.0

H3_UPSCALE_PARAM = io.Custom("H3_UPSCALE_PARAM")
H3_TEMPORAL_PARAM = io.Custom("H3_TEMPORAL_PARAM")
H3_SPATIAL_PARAM = io.Custom("H3_SPATIAL_PARAM")
H3_CHAIN_STATE = io.Custom("H3_CHAIN_STATE")

# Spatial compression factor of the Minimax H3 3D VAE (16x).
VAE_DOWNSAMPLE = 16

# ---------------------------------------------------------------------------
# frame <-> token helpers (copied from Comfyui-MiniMax-H3-LatentSplit)
# ---------------------------------------------------------------------------

def frames_for_tokens(n):
    """Pixel frames covered by the first `n` video latent tokens."""
    return sum(FRAME_PER_TOKEN[i % 5] for i in range(n))


def tokens_for_frames(f):
    """Smallest token count whose cumulative frames reach at least `f`."""
    n, acc = 0, 0
    while acc < f:
        acc += FRAME_PER_TOKEN[n % 5]
        n += 1
    return n


def audio_range(f0, f1):
    """Audio latent token range [a0, a1) for the pixel-frame span [f0, f1)."""
    return round(f0 * FRAME_RESCALE), round(f1 * FRAME_RESCALE)


def compute_segments(tv, chunk_length, overlap):
    """Per-chunk (video_token_start, frame_start, video_token_end, frame_end).

    Same rules as the Split node: every boundary is snapped to a keyframe token
    (index % 5 == 0), the realized overlap is a whole number of 17-frame grid
    steps, and the last chunk always ends on the exact total frame count.
    """
    frame_count = frames_for_tokens(tv)
    if chunk_length <= 0:
        raise ValueError("chunk_length must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if chunk_length <= overlap:
        raise ValueError("overlap must be smaller than chunk_length")

    hop = chunk_length - overlap
    bounds = []
    prev_end_k = 0
    i = 0
    while True:
        s = i * hop
        e = min(s + chunk_length, frame_count)
        if i == 0:
            k0, f0 = 0, 0
        else:
            k0, f0 = snap_frame_boundary(s, tv, phase=5)
            if k0 > prev_end_k:
                k0, f0 = prev_end_k, frames_for_tokens(prev_end_k)
        if e >= frame_count:
            k1, f1 = tv, frame_count
        else:
            k1, f1 = snap_frame_boundary(e, tv, phase=5)
            if k1 <= k0:
                k1 = k0 + 5
                f1 = frames_for_tokens(k1)
            if k1 >= tv:
                k1, f1 = tv, frame_count
        bounds.append((k0, f0, k1, f1))
        if k1 >= tv:
            break
        prev_end_k = k1
        i += 1
    return bounds, frame_count


def snap_frame_boundary(f, max_tokens, phase=None):
    """Nearest video-token boundary to pixel frame f (optionally on a phase grid)."""
    step = phase if phase is not None else 1
    best_k, best_f, best_d = 0, 0, f
    for k in range(0, max_tokens + 1, step):
        acc = frames_for_tokens(k)
        d = abs(acc - f)
        if d < best_d:
            best_k, best_f, best_d = k, acc, d
    return best_k, best_f


def is_h3_av_latent(samples):
    return (samples is not None and samples.is_nested and len(samples.tensors) == 2
            and samples.tensors[0].ndim == 5 and samples.tensors[0].shape[1] == 24
            and samples.tensors[1].ndim == 4 and samples.tensors[1].shape[1] == 32)


# ---------------------------------------------------------------------------
# spatial tiling helpers (copied from Comfyui-MiniMax-H3-LatentSplit)
# ---------------------------------------------------------------------------

def _grid_1d(size, tile, ol, min_tile):
    """Tile origins/dims for one axis plus per-seam overlaps.

    If the leftover edge tile would be smaller than min_tile, the last origin is
    pulled left until the edge reaches min_tile; the extra overlap that creates
    is reported per-seam so stitching blends over its full width."""
    if size <= tile:
        return [0], [size], [0]
    sh = tile - ol
    n = math.ceil((size - ol) / sh)
    if (n - 1) * sh + tile < size:
        n += 1
    rows = [i * sh for i in range(n)]
    trows = [min(tile, size - r) for r in rows]
    if min_tile > 0 and n >= 2:
        edge = size - rows[-1]
        if edge < min_tile:
            new_last = size - min_tile
            if rows[-2] < new_last < rows[-2] + trows[-2]:
                rows[-1] = new_last
                trows[-1] = size - new_last
    ovl = [0] * n
    for i in range(1, n):
        ovl[i] = max(0, rows[i - 1] + trows[i - 1] - rows[i])
    return rows, trows, ovl


def compute_spatial_grid(h, w, th, tw, ol_h, ol_w, min_th=0, min_tw=0):
    """Tile a latent of size (h, w) with tiles (th, tw) and overlap (ol_h, ol_w).

    Returns (row_offsets, col_offsets, true_row_dims, true_col_dims,
    row_overlaps, col_overlaps) in latent units. Horizontal and vertical
    overlaps are independent. min_th/min_tw (0 = disabled) force the leftover
    edge tile to at least that size when possible, growing the seam overlap."""
    if th <= 0 or tw <= 0:
        raise ValueError("tile dimensions must be positive")
    if ol_h >= th or ol_w >= tw:
        raise ValueError("overlap must be smaller than the tile size")
    if min_th < 0 or min_tw < 0:
        raise ValueError("minimum tile size must be non-negative")
    if min_th > th or min_tw > tw:
        raise ValueError("minimum tile size must not exceed the tile size")
    rows, trows, row_ovl = _grid_1d(h, th, ol_h, min_th)
    cols, tcols, col_ovl = _grid_1d(w, tw, ol_w, min_tw)
    return rows, cols, trows, tcols, row_ovl, col_ovl


def spatial_fade_mask(tile_h, tile_w, ol_h, ol_w, done_top, done_left, fade_h=0, fade_w=0):
    """Per-tile video noise mask [tile_h, tile_w]: 1 = re-sample freely, 0 = frozen.

    Every tile is sampled at its true extent (no padding), so the mask only
    freezes the overlap strips shared with an already-processed neighbor
    (done_top / done_left). Each overlap strip splits into a FROZEN segment on
    the seam side (mask = 0, keeps the neighbour's content) and a FADE segment
    on the interior side (mask rises 0 -> 1 toward the tile interior).
    fade_width/fade_height is the FADE segment length; the frozen segment takes
    the rest of the overlap strip (ol - fade). 0 (default) = whole strip
    frozen. The two axes use independent fade widths."""
    mask = torch.ones(tile_h, tile_w, dtype=torch.float32)
    if done_left and ol_w > 0:
        if fade_w == 0:
            mask[:, :ol_w] = 0.0
        else:
            f = min(fade_w, ol_w)
            frozen_w = ol_w - f
            w = torch.linspace(0.0, 1.0, f)
            mask[:, :frozen_w] = 0.0
            mask[:, frozen_w:ol_w] = torch.minimum(mask[:, frozen_w:ol_w], w[None, :])
    if done_top and ol_h > 0:
        if fade_h == 0:
            mask[:ol_h, :] = 0.0
        else:
            f = min(fade_h, ol_h)
            frozen_h = ol_h - f
            w = torch.linspace(0.0, 1.0, f)
            mask[:frozen_h, :] = 0.0
            mask[frozen_h:ol_h, :] = torch.minimum(mask[frozen_h:ol_h, :], w[:, None])
    return mask


def blend_weights(t, overlap_blend, overlap_mode):
    """Weight given to the NEW tile's content across an overlap band.

    t runs 0..1 from the done-seam toward the tile interior. overlap_mode 'later'
    hands the band to the new tile; 'earlier' to the accumulated content.
    overlap_blend selects the transition shape."""
    if overlap_blend == "overwrite":
        return torch.ones_like(t) if overlap_mode == "later" else torch.zeros_like(t)
    if overlap_mode != "earlier":
        # 'later' gives most of the band to the new tile, but must still start from the finished content at the
        # seam and reach the new tile before the band ends; the former 1 - step jumped at the band's inner edge.
        t = torch.clamp(2.0 * t, 0.0, 1.0)
    if overlap_blend == "midpoint":
        step = (t >= 0.5).to(t.dtype)
    elif overlap_blend == "smoothstep":
        step = t * t * (3.0 - 2.0 * t)
    else:
        step = t
    return step


def _solve_equal_tiles(total_px, count, base_overlap_px, granularity):
    """Solve (tile_px, overlap_px) so `count` tiles of EXACTLY equal size cover
    total_px, edge tiles included: count*tile - (count-1)*overlap == total_px.

    The solved overlap is a multiple of `granularity` (one latent token:
    16px for MiniMax H3, 32px for LTX). `base_overlap_px` is the user's desired
    overlap; the search starts from the smallest tile that honours it, so the
    solved overlap lands as close to it as the divisibility constraints allow.
    Returns (tile_px, overlap_px); raises ValueError if no solution exists."""
    g = int(granularity)
    if count <= 1:
        return -(-int(total_px) // g) * g, 0
    start = -(-((int(total_px) + (count - 1) * int(base_overlap_px)) // count) // g) * g
    # s - overlap == (total - s) / (count - 1), so s is bounded from above too:
    # every tile needs at least one token of non-overlapped content.
    upper = int(total_px) - g * (count - 1)
    if start > upper:
        raise ValueError(
            f"Cannot split {total_px}px into {count} equal tiles with "
            f"{base_overlap_px}px overlap: tiles would have no unique content. "
            f"Reduce the overlap or the tile count.")
    for s in range(start, upper + 1, g):
        num = count * s - int(total_px)
        if num % (count - 1) == 0:
            o = num // (count - 1)
            if o % g == 0 and 0 <= o <= s - g:
                return s, o
    raise ValueError(
        f"No equal-tile solution for {total_px}px / {count} tiles / overlap "
        f"{base_overlap_px}px on a {g}px grid; adjust the overlap slightly.")


# The INT8-Fast kernels fault with an illegal memory access above ~74,898
# tokens in one forward, and attention cost is ~quadratic below that, so the
# sequence length per tile is the number that decides both whether a render
# completes and how long it takes. It is worth being able to solve for it
# instead of hand-picking a grid per megapixel.
TOKEN_CEILING = 74898


def tokens_per_forward(tile_w_px, tile_h_px, video_tokens):
    """Sequence length of ONE forward over a tile of this pixel size.

    H3 patchifies a 2x2 block of 16px latent tokens, so a forward sees
    (w/32) x (h/32) spatial positions for every video latent token in the
    chunk. A 102-frame chunk is 30 video tokens, so a 2048x864 strip is
    64 * 27 * 30 = 51,840.
    """
    return (int(tile_w_px) // 32) * (int(tile_h_px) // 32) * int(video_tokens)


def solve_grid_for_budget(frame_w_px, frame_h_px, video_tokens,
                          ol_w_px, ol_h_px, budget, min_tile_px, max_side=9):
    """Fewest equal tiles whose per-tile forward fits `budget` tokens.

    Fewest wins because every extra tile is another forward on every step.
    Ties are broken towards splitting the LONGER frame axis, so a tall frame
    comes out as horizontal strips rather than a checkerboard: 3x1 has two
    seam lines, 2x2 has two plus a crossing where four tiles meet.

    Returns (grid_rows, grid_cols, tile_w_px, tile_h_px, ol_w_px, ol_h_px),
    or None if even a 9x9 grid cannot get under the budget.
    """
    for total in range(1, max_side * max_side + 1):
        best = None
        for gr in range(1, max_side + 1):
            if total % gr:
                continue
            gc = total // gr
            if gc > max_side:
                continue
            try:
                twpx, owpx = _solve_equal_tiles(frame_w_px, gc, ol_w_px, 32)
                thpx, ohpx = _solve_equal_tiles(frame_h_px, gr, ol_h_px, 32)
            except ValueError:
                continue
            if twpx < min_tile_px or thpx < min_tile_px:
                continue
            if tokens_per_forward(twpx, thpx, video_tokens) > budget:
                continue
            long_split = gr if frame_h_px >= frame_w_px else gc
            rank = (-long_split, abs(gr - gc))
            if best is None or rank < best[0]:
                best = (rank, gr, gc, twpx, thpx, owpx, ohpx)
        if best is not None:
            return best[1:]
    return None


def resolve_grid_on_frame(sp, w, h, t, ol_w, ol_h, min_tile):
    """Re-solve the tile grid against the frame ACTUALLY in hand.

    The params node solves its equal-tile grid from upscale_width/height,
    because it runs before any latent exists and has nothing else to go on.
    That turns those two widgets into a promise about a frame this node has
    not seen, and a stale promise fails silently: a grid solved for 544x544
    and applied to 832x1248 came out 7 rows x 2 cols when ONE column was
    asked for, so a vertical seam appeared in a layout chosen to have none.

    Here the actual chunk is in hand, so the promise is not needed.

      rows_cols - the SHAPE is the setting: ask for 3 rows and 1 column and
                  that is what you get at 1MP, at 5MP, at anything.
      auto      - the SEQUENCE LENGTH is the setting: the shape is solved
                  from it, so raising the megapixel dial adds tiles by
                  itself instead of walking into the token ceiling.

    All four values in and out are LATENT tokens (16px), which is what the
    callers work in.
    """
    mode = str(sp.get("tile_size_mode") or "")
    tw, th = None, None

    if mode == "auto":
        budget = int(sp.get("token_budget") or TOKEN_CEILING)
        got = solve_grid_for_budget(w * 16, h * 16, t, ol_w * 16, ol_h * 16,
                                    budget, min_tile * 16)
        if got is None:
            raise ValueError(
                "auto tiling: no grid up to 9x9 fits %d tokens on a %dx%dpx "
                "frame of %d video tokens (min_tile_size %dpx). Raise "
                "token_budget, lower min_tile_size, or shorten the temporal "
                "chunk." % (budget, w * 16, h * 16, t, min_tile * 16))
        _gr, _gc, _twpx, _thpx, _owpx, _ohpx = got
        seq = tokens_per_forward(_twpx, _thpx, t)
        whole = tokens_per_forward(w * 16, h * 16, t)
        print("[SimpleH3] auto tiling on the real frame %dx%dpx (%d video tokens): "
              "%dx%d grid, tiles %dx%dpx, overlap w=%d h=%d | %d tokens per "
              "forward vs %d whole-frame, budget %d"
              % (w * 16, h * 16, t, _gr, _gc, _twpx, _thpx, _owpx, _ohpx,
                 seq, whole, budget))
        tw, th = _twpx // 16, _thpx // 16
        ol_w, ol_h = _owpx // 16, _ohpx // 16

    elif mode == "rows_cols":
        _gr = max(1, int(sp.get("grid_rows") or 1))
        _gc = max(1, int(sp.get("grid_cols") or 1))
        _twpx, _owpx = _solve_equal_tiles(w * 16, _gc, ol_w * 16, 32)
        _thpx, _ohpx = _solve_equal_tiles(h * 16, _gr, ol_h * 16, 32)
        if _twpx < min_tile * 16 or _thpx < min_tile * 16:
            raise ValueError(
                "rows_cols: a %dx%d grid over the real %dx%dpx frame solves to "
                "%dx%dpx tiles, below min_tile_size (%dpx). Ask for fewer "
                "rows/cols, raise the megapixel target, or lower min_tile_size."
                % (_gr, _gc, w * 16, h * 16, _twpx, _thpx, min_tile * 16))
        print("[SimpleH3] rows_cols solved on the real frame %dx%dpx: %dx%d grid, "
              "tiles %dx%dpx, overlap w=%d h=%d | %d tokens per forward"
              % (w * 16, h * 16, _gr, _gc, _twpx, _thpx, _owpx, _ohpx,
                 tokens_per_forward(_twpx, _thpx, t)))
        tw, th = _twpx // 16, _thpx // 16
        ol_w, ol_h = _owpx // 16, _ohpx // 16

    if tw is None:
        return None, None, ol_w, ol_h
    return tw, th, ol_w, ol_h


def crop_keyframes_to_tile(cond, src_h, src_w, r0, c0, tr, tc):
    """Spatially crop every keyframe's video latent to a tile of the source frame.

    Keyframes whose latent already matches the source spatial size are cropped to
    the tile's latent region. If a keyframe is at a DIFFERENT spatial scale (e.g.
    the source was latent-upscaled before tiling, or a different VAE/resolution
    produced the conditioning), it is resized to the source spatial size first so
    the cropped keyframe exactly matches the tile's row count - otherwise the
    model's cond/video row broadcast (`all_video_rows[~img_update] = cond_video_rows`)
    fails with a shape mismatch. Audio keyframes are untouched (audio is not spatial)."""
    out = []
    for tensor, d in cond:
        nd = dict(d)
        kfs = nd.get("minimax_keyframes")
        if kfs:
            cropped = []
            for kf in kfs:
                nkf = dict(kf)
                lt = kf.get("latent")
                if lt is not None:
                    kh, kw = lt.shape[3], lt.shape[4]
                    if kh == src_h and kw == src_w:
                        nkf["latent"] = lt[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                    else:
                        # Keyframe latent is at a different spatial scale than the
                        # tile source. Resize it to (src_h, src_w) so the crop
                        # produces a keyframe that matches the tile dimensions.
                        B, C, T, H, W = lt.shape
                        lt_r = torch.nn.functional.interpolate(
                            lt.to(torch.float32).reshape(B * T, C, H, W),
                            size=(src_h, src_w), mode="bilinear", align_corners=False,
                        ).reshape(B, C, T, src_h, src_w)
                        nkf["latent"] = lt_r[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                    cropped.append(nkf)
                else:
                    cropped.append(nkf)
            nd["minimax_keyframes"] = cropped
        out.append([tensor, nd])
    return out


def trim_keyframe(kf, f0, f1):
    """Copy a keyframe cut to the portion fully inside pixel frames [f0, f1)."""
    idx = kf["resolved_frame_index"]
    latent = kf.get("latent")
    audio_latent = kf.get("audio_latent")
    has_v = latent is not None
    has_a = audio_latent is not None

    if not has_v and not has_a:
        if idx < f0 or idx >= f1:
            return None
        return {"resolved_frame_index": idx - f0}

    out = {}
    if has_v:
        t_start = t_end = None
        pos = idx
        for k in range(latent.shape[2]):
            span = FRAME_PER_TOKEN[k % 5]
            if f0 <= pos and pos + span <= f1:
                if t_start is None:
                    t_start = k
                t_end = k + 1
            pos += span
        if t_start is None:
            return None
        out["latent"] = latent[:, :, t_start:t_end].contiguous()
        out["resolved_frame_index"] = idx + frames_for_tokens(t_start) - f0
    if has_a:
        rt = audio_latent.shape[-1]
        a_start = max(0, math.ceil((f0 - idx) * FRAME_RESCALE))
        a_end = min(rt, math.floor((f1 - idx) * FRAME_RESCALE))
        if a_end > a_start:
            out["audio_latent"] = audio_latent[..., a_start:a_end].contiguous()
            if "resolved_frame_index" not in out:
                out["resolved_frame_index"] = max(0, idx - f0)
    if "latent" not in out and "audio_latent" not in out:
        return None
    return out


def reanchor_conditioning(cond, f0, f1, spatial=None):
    """Cut/re-anchor minimax_keyframes to the pixel-frame segment [f0, f1).

    When `spatial` (latent_h, latent_w) is given, keyframe video latents whose
    spatial size differs are resized to it (bilinear)."""
    out = []
    for tensor, d in cond:
        nd = dict(d)
        kfs = nd.get("minimax_keyframes")
        if kfs:
            trimmed = [trim_keyframe(kf, f0, f1) for kf in kfs]
            trimmed = [kf for kf in trimmed if kf is not None]
            if trimmed:
                if spatial is not None:
                    for kf in trimmed:
                        lt = kf.get("latent")
                        if lt is not None and (lt.shape[3] != spatial[0] or lt.shape[4] != spatial[1]):
                            B, C, T, H, W = lt.shape
                            kf["latent"] = F.interpolate(
                                lt.view(B * T, C, H, W), size=spatial, mode="bilinear", align_corners=False
                            ).view(B, C, T, spatial[0], spatial[1])
                nd["minimax_keyframes"] = trimmed
            else:
                nd.pop("minimax_keyframes", None)
        out.append([tensor, nd])
    return out


def anchor_conditioning(cond, prev_video, f0, strength):
    """Replace the frame-0 keyframe with the previous chunk's re-sampled frame.

    Mirrors the 'Anchor MiniMax H3 Latent' node: keyframes are frozen rows in
    the H3 packed sequence, so pinning frame 0 to the content the previous chunk
    ended with removes the detail mismatch at the seam. `strength` becomes
    minimax_visual_cond_noise_aug (0.999 = model default)."""
    t = tokens_for_frames(f0)
    if t >= prev_video.shape[2]:
        raise ValueError("previous result does not extend to the current segment's start frame")
    anchor_kf = {"resolved_frame_index": 0, "latent": prev_video[:, :, t:t + 1].contiguous()}
    aug = max(0.0, min(1.0, float(strength)))
    out = []
    for tensor, d in cond:
        nd = dict(d)
        kfs = nd.get("minimax_keyframes")
        if kfs:
            kept = [kf for kf in kfs if kf.get("resolved_frame_index") != 0 or "latent" not in kf]
            nd["minimax_keyframes"] = [anchor_kf] + kept
        else:
            nd["minimax_keyframes"] = [anchor_kf]
        nd["minimax_visual_cond_noise_aug"] = aug
        out.append([tensor, nd])
    return out


def normalize_minimax_refs(cond):
    """Make minimax_refs blocks SELF-CONSISTENT for the H3 packed layout.

    The model counts frozen rows from two paths that must agree exactly:
      * PackedLayout reserves ref rows from each block's METADATA
        (latent_h/latent_w/latent_t) and does NOT check whether the block
        actually carries a "latent";
      * cond_video_latents delivers rows from blocks where "latent" EXISTS,
        sized by the latent's real shape.
    If an upstream node/version writes metadata that disagrees with the latent
    (or emits a visual block without a latent), layout reserves one or more
    phantom frames and sampling crashes with
    'all_video_rows[~img_update] = cond_video_rows: shape mismatch'.
    Here we drop visual blocks without a latent and rewrite the metadata from
    the real latent shape, so both paths can never diverge."""
    out = []
    for tensor, d in cond:
        nd = dict(d)
        refs = nd.get("minimax_refs")
        if refs:
            fixed = []
            for blk in refs:
                nblk = dict(blk)
                lt = nblk.get("latent")
                if lt is None:
                    # visual block without a latent would reserve phantom rows
                    if nblk.get("kind") in ("image", "video", "video_audio"):
                        continue
                    fixed.append(nblk)
                    continue
                nblk["latent_h"] = int(lt.shape[3])
                nblk["latent_w"] = int(lt.shape[4])
                if nblk.get("kind") in ("video", "video_audio"):
                    nblk["latent_t"] = int(lt.shape[2])
                fixed.append(nblk)
            nd["minimax_refs"] = fixed
        out.append([tensor, nd])
    return out


def _crossfade(a, b, dim):
    n = a.shape[dim]
    w = torch.linspace(0.0, 1.0, n, device=a.device, dtype=a.dtype)
    shape = [1] * a.ndim
    shape[dim] = n
    w = w.view(shape)
    return a + (b - a) * w


# ---------------------------------------------------------------------------
# H3 3D latent upscaler (copied from Comfyui_Minimax_h3_latent_Upscaler)
# ---------------------------------------------------------------------------

_LATENT_UPSCALE_FOLDER = "latent_upscale_models"
if _LATENT_UPSCALE_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        _LATENT_UPSCALE_FOLDER,
        os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_FOLDER)
    )

LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180265264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523
]


def _make_norm_tensors(device, dtype):
    mean = torch.tensor(LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std


def _normalization(channels):
    return nn.GroupNorm(32, channels)


def _zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class _AttnBlock3D(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.norm = _normalization(in_channels)
        self.q = nn.Conv3d(in_channels, in_channels, 1)
        self.k = nn.Conv3d(in_channels, in_channels, 1)
        self.v = nn.Conv3d(in_channels, in_channels, 1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, 1)

    def forward(self, x):
        h = self.norm(x)
        b, c, t, hh, w = h.shape
        q = self.q(h).flatten(2).transpose(1, 2)
        k = self.k(h).flatten(2).transpose(1, 2)
        v = self.v(h).flatten(2).transpose(1, 2)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).view(b, c, t, hh, w)
        return x + self.proj_out(h)


class _ResBlockEmb3D(nn.Module):
    def __init__(self, channels, emb_channels, dropout=0, out_channels=None):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            _normalization(channels), nn.SiLU(),
            nn.Conv3d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(), nn.Linear(emb_channels, 2 * self.out_channels),
        )
        self.out_norm = _normalization(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(p=dropout),
            _zero_module(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip = (
            nn.Conv3d(channels, self.out_channels, 1)
            if self.out_channels != channels else nn.Identity()
        )

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return self.skip(x) + h


class _TemporalConv(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        padding = kernel_size // 2
        self.norm = _normalization(channels)
        self.dwconv = nn.Conv3d(channels, channels,
                                kernel_size=(kernel_size, 1, 1),
                                padding=(padding, 0, 0),
                                groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x):
        identity = x
        h = self.norm(x)
        h = F.silu(h)
        h = self.dwconv(h)
        h = self.pwconv(h)
        return identity + h


class _LatentResizer3D(nn.Module):
    def __init__(self, in_channels=24, in_blocks=12, out_blocks=12,
                 channels=512, dropout=0.1, attn=False,
                 temporal_every=2, temporal_kernel=5):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        embed_dim = 64
        self.embed = nn.Sequential(
            nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            if (b == 1 or b == in_blocks - 1) and attn:
                self.in_blocks.append(_AttnBlock3D(channels))
            self.in_blocks.append(_ResBlockEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.in_blocks.append(_TemporalConv(channels, temporal_kernel))

        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            if (b == 1 or b == out_blocks - 1) and attn:
                self.out_blocks.append(_AttnBlock3D(channels))
            self.out_blocks.append(_ResBlockEmb3D(channels, embed_dim, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.out_blocks.append(_TemporalConv(channels, temporal_kernel))

        self.norm_out = _normalization(channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x, scale=None, target_size=None):
        if target_size is not None:
            size = target_size
        elif scale is not None:
            size = tuple(int(round(s * scale)) for s in x.shape[-3:])
        else:
            return x

        if size == x.shape[-3:]:
            return x

        scale_emb = torch.tensor(
            [scale - 1 if scale is not None else 0.0],
            dtype=x.dtype, device=x.device).unsqueeze(0)
        emb = self.embed(scale_emb)

        x = self.conv_in(x)
        for b in self.in_blocks:
            if isinstance(b, _ResBlockEmb3D):
                emb_t = emb.expand(x.shape[0], -1)
                x = b(x, emb_t)
            else:
                x = b(x)

        x = F.interpolate(x, size=size, mode="trilinear", align_corners=False)

        for b in self.out_blocks:
            if isinstance(b, _ResBlockEmb3D):
                emb_t = emb.expand(x.shape[0], -1)
                x = b(x, emb_t)
            else:
                x = b(x)

        x = self.norm_out(x)
        x = F.silu(x)
        x = self.conv_out(x)
        return x




def _get_models_dir():
    return folder_paths.get_folder_paths(_LATENT_UPSCALE_FOLDER)[0]


def _scan_models():
    files = []
    model_dir = _get_models_dir()
    for ext in ("*.pth", "*.safetensors"):
        files.extend(glob.glob(os.path.join(model_dir, ext)))
    names = sorted(os.path.basename(f) for f in files)
    if not names:
        return [f"(no upscale models found in: {model_dir})"]
    return names


def _load_raw_sd(path):
    if path.endswith('.safetensors'):
        from safetensors.torch import load_file
        sd = load_file(path, device='cpu')
    else:
        sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    sd = {k: v.to(torch.float16) if v.dtype == torch.float8_e4m3fn else v
          for k, v in sd.items()}
    return sd


def _extract_upscaler_sd(sd):
    if any(k.startswith("upscaler.") for k in sd):
        return {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    return sd


def _detect_arch(sd):
    cfg = {
        "in_channels": 24, "in_blocks": 12, "out_blocks": 12, "channels": 512,
        "dropout": 0.1, "attn": False, "temporal_every": 2, "temporal_kernel": 5,
    }
    conv_key = 'conv_in.weight'
    if conv_key in sd:
        cfg["in_channels"] = sd[conv_key].shape[1]
        cfg["channels"] = sd[conv_key].shape[0]

    in_ids, out_ids = set(), set()
    temporal_in_indices, temporal_out_indices = set(), set()
    for k in sd.keys():
        m = re.match(r'in_blocks\.(\d+)\.in_layers\.', k)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r'out_blocks\.(\d+)\.in_layers\.', k)
        if m:
            out_ids.add(int(m.group(1)))
        m = re.match(r'in_blocks\.(\d+)\.dwconv\.weight', k)
        if m:
            temporal_in_indices.add(int(m.group(1)))
        m = re.match(r'out_blocks\.(\d+)\.dwconv\.weight', k)
        if m:
            temporal_out_indices.add(int(m.group(1)))

    if in_ids:
        cfg["in_blocks"] = len(in_ids)
    if out_ids:
        cfg["out_blocks"] = len(out_ids)

    if temporal_in_indices or temporal_out_indices:
        cfg["temporal_every"] = 2
        for k in sd.keys():
            if 'dwconv.weight' in k and k.endswith('dwconv.weight'):
                cfg["temporal_kernel"] = sd[k].shape[2]
                break
    else:
        cfg["temporal_every"] = 0

    cfg["attn"] = False
    return cfg


def load_upscale_model(name, device, precision):

    path = os.path.join(_get_models_dir(), name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    raw_sd = _load_raw_sd(path)
    up_sd = _extract_upscaler_sd(raw_sd)
    cfg = _detect_arch(up_sd)
    if cfg["in_channels"] != 24:
        raise ValueError(
            f"Checkpoint '{name}' is not an H3 latent upscaler "
            f"(expected 24 input channels, got {cfg['in_channels']})."
        )

    model = _LatentResizer3D(
        in_channels=cfg["in_channels"], in_blocks=cfg["in_blocks"], out_blocks=cfg["out_blocks"],
        channels=cfg["channels"], dropout=cfg["dropout"], attn=cfg["attn"],
        temporal_every=cfg["temporal_every"], temporal_kernel=cfg["temporal_kernel"],
    )
    model.load_state_dict(up_sd, strict=True)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}.get(precision, torch.float32)
    model = model.to(device).eval()
    if dtype != torch.float32:
        model = model.to(dtype)

    print(f"[SimpleH3-UltimateUpscale] Loaded upscale model: {name}")
    return model


def _compute_upscale_target(width, height, h_in, w_in):
    """Pixel target W/H + effective scale from EXPLICIT target dimensions.

    The upscale target is always an exact pixel size (it must match the
    conditioning's generation size)."""
    ds = VAE_DOWNSAMPLE
    w_px = float(width)
    h_px = float(height)
    eff = (w_px / (w_in * ds) + h_px / (h_in * ds)) / 2.0

    w_px_f = round(w_px / ds) * ds
    h_px_f = round(h_px / ds) * ds
    w_out = max(1, int(w_px_f // ds))
    h_out = max(1, int(h_px_f // ds))
    return h_out, w_out, eff


def upscale_video(video, param, model_cache=None):
    """Upscale one chunk's video latent with the H3 3D upscaler. Audio untouched.

    Returns (upscaled_video, new_h, new_w). The target is computed in pixel
    space (explicit width/height, snapped to the VAE 16x grid), then the
    H3 network resizes to it. scale 1.0 (or an equivalent target) is a no-op."""
    model_name = param["model_name"]
    width = int(param["width"])
    height = int(param["height"])
    device = param["device"]
    precision = param["precision"]

    orig_dtype = video.dtype
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    compute_dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[precision]

    _, c, t, h_in, w_in = video.shape
    h_out, w_out, eff = _compute_upscale_target(width, height, h_in, w_in)

    if eff < 1.0 and (w_out < w_in or h_out < h_in):
        raise ValueError("This model only supports upscaling (effective scale >= 1.0).")
    if w_out == w_in and h_out == h_in:
        return video, h_in, w_in

    if str(model_name).startswith('('):
        raise ValueError("Please place H3 upscale model files into the latent_upscale_models directory")

    s = video.to(device=dev, dtype=compute_dtype, copy=True)
    key = (model_name, str(dev), precision)
    if model_cache is not None and key in model_cache:
        model = model_cache[key].to(dev)
    else:
        model = load_upscale_model(model_name, dev, precision)
    norm_mean, norm_std = _make_norm_tensors(dev, compute_dtype)

    s = s.sub(norm_mean).div(norm_std)
    out = model(s, scale=eff, target_size=(t, h_out, w_out))
    del s
    out = out.mul(norm_std).add(norm_mean)

    out = out.to(device="cpu", dtype=orig_dtype)
    model.to('cpu')
    if model_cache is not None:
        model_cache[key] = model
    else:
        del model
    return out, h_out, w_out


def upscale_video_interp(video, param):
    """Model-free upscale of one chunk's video latent via interpolation (audio
    untouched) - mirrors ComfyUI's 'Upscale Latent' node. Returns (upscaled_video,
    new_h, new_w); the video latent [B,24,T,H,W] is resized in HxW only."""
    method = param["method"]
    width = int(param["width"])
    height = int(param["height"])

    _, c, t, h_in, w_in = video.shape
    h_out, w_out, _ = _compute_upscale_target(width, height, h_in, w_in)
    if h_out == h_in and w_out == w_in:
        return video, h_in, w_in

    video_bt = video.permute(0, 2, 1, 3, 4).reshape(-1, c, h_in, w_in)
    up = torch.nn.functional.interpolate(video_bt, size=(h_out, w_out), mode=method)
    up = up.reshape(video.shape[0], t, c, h_out, w_out).permute(0, 2, 1, 3, 4).contiguous()
    return up, h_out, w_out


def upscale_latent(video, param, model_cache=None):
    """Dispatch a chunk's video upscale: H3 3D model (param has 'model_name') or
    model-free interpolation (param has 'method'). Audio is never touched."""
    if "model_name" in param:
        return upscale_video(video, param, model_cache=model_cache)
    return upscale_video_interp(video, param)


# ---------------------------------------------------------------------------
# sampling helpers
# ---------------------------------------------------------------------------

def build_guider(model, cond, negative, cfg):
    guider = comfy.samplers.CFGGuider(model)
    if negative is not None:
        guider.set_conds(cond, negative)
        guider.set_cfg(cfg)
    else:
        guider.inner_set_conds({"positive": cond})
    return guider


class _PreparedNoise:
    """Hands back a noise tensor that was made earlier, instead of a new one.

    WHY THIS EXISTS - THE SEAM.

    Every tile used to call noise.generate_noise(its own latent), which is
    comfy.sample.prepare_noise(shape, seed). The seed is the same for all of
    them, but torch.randn fills a tensor ROW-MAJOR from the generator's
    stream, so the value that lands at a given spatial position depends on the
    tensor's WIDTH. Two tiles that overlap have different widths and different
    offsets, so for one picture position inside the shared band, tile A reads
    stream index y*W_A + x while tile B reads y*W_B + (x - offset). Those are
    unrelated numbers.

    The consequence is not subtle: the two tiles denoise the SAME region from
    DIFFERENT noise, converge on two different pictures, and the stitcher then
    cross-fades between them. That is a seam by construction. Overlap width,
    fade length and blend curve all act downstream of it, which is why tuning
    them can soften the edge but never remove it.

    The fix is to make the noise a property of the CHUNK rather than of the
    tile: draw one field at the chunk's full size, then hand each tile the
    slice that sits under it. Both tiles then see identical noise where they
    overlap and, given the same conditioning and the same schedule, converge on
    very nearly the same picture there - so the blend is joining two views of
    one image rather than two different images.

    This is the same reason a tiled VAE decode has no seams: it is
    deterministic, so neighbouring tiles cannot disagree.
    """

    def __init__(self, seed, noise):
        self.seed = seed
        self._noise = noise

    def generate_noise(self, input_latent):
        return self._noise


class _UpscaleProgress:
    """One node bar; sampling callbacks never restart it for a tile."""

    def __init__(self, chunks):
        self.bar = comfy.utils.ProgressBar(chunks * 1000)
        self.chunk = 0
        self.completed = 0
        self.steps = 1
        self.value = 0
        self.bar.update_absolute(0)

    def start_chunk(self, index):
        self.chunk = index
        self.completed = 0

    def sampling(self, steps):
        self.steps = max(1, steps)
        self.update(0)

    def update(self, step, preview=None):
        value = self.chunk * 1000 + 100 + int(850 * min(self.steps, self.completed + step) / self.steps)
        self.value = max(self.value, value)
        self.bar.update_absolute(self.value, preview=preview)

    def advance(self, steps):
        self.completed += steps
        self.update(0)

    def finish_chunk(self):
        self.value = (self.chunk + 1) * 1000 - 1
        self.bar.update_absolute(self.value)

    def finish(self):
        self.bar.update_absolute(self.bar.total)


def sample_piece(piece, cond, model, noise, sampler, sigmas, negative, cfg, progress=None):
    """Sample one piece (full chunk or tile). Mirrors SamplerCustomAdvanced,
    including the x0 preview callback. Returns nested samples (video+audio)."""
    if len(sigmas) < 2:
        return piece["samples"]
    latent = dict(piece)
    latent_image = latent["samples"]
    latent_image = comfy.sample.fix_empty_latent_channels(
        model, latent_image,
        latent.get("downscale_ratio_spacial", None),
        latent.get("downscale_ratio_temporal", None),
    )
    latent["samples"] = latent_image
    noise_mask = latent.get("noise_mask")

    guider = build_guider(model, cond, negative, cfg)
    x0_output = {}
    steps = sigmas.shape[-1] - 1
    if progress is None:
        callback = latent_preview.prepare_callback(guider.model_patcher, steps, x0_output)
    else:
        previewer = latent_preview.get_previewer(
            guider.model_patcher.load_device, guider.model_patcher.model.latent_format)

        def callback(step, x0, x, total_steps):
            preview = None
            if previewer:
                preview_latent = x0.tensors[0] if x0.is_nested else x0
                preview = previewer.decode_latent_to_preview_image("JPEG", preview_latent)
            progress.update(min(step + 1, steps), preview)
    disable_pbar = not comfy.utils.PROGRESS_BAR_ENABLED
    samples = guider.sample(
        noise.generate_noise(latent), latent_image, sampler, sigmas,
        denoise_mask=noise_mask, callback=callback,
        disable_pbar=disable_pbar, seed=noise.seed,
    )
    samples = samples.to(comfy.model_management.intermediate_device())
    if progress is not None:
        progress.advance(steps)
    return samples


# ---------------------------------------------------------------------------
# stitching helpers
# ---------------------------------------------------------------------------

def temporal_append(acc_v, acc_a, chunk_v, chunk_a, index, k0, f0):
    """Stitch one re-sampled chunk into the accumulated latent (cross-fade).
    Mirrors 'Append MiniMax H3 Latents'. Returns (result_v, result_a)."""
    if acc_v is None:
        return chunk_v, chunk_a

    gi = k0
    agi = round(f0 * FRAME_RESCALE)
    total_v = max(acc_v.shape[2], gi + chunk_v.shape[2])
    total_a = max(acc_a.shape[-1], agi + chunk_a.shape[-1])
    result_v = torch.zeros((1, acc_v.shape[1], total_v, acc_v.shape[3], acc_v.shape[4]),
                           device=acc_v.device, dtype=acc_v.dtype)
    result_a = torch.zeros((1, 32, 2, total_a), device=acc_a.device, dtype=acc_a.dtype)
    result_v[:, :, :acc_v.shape[2]] = acc_v
    result_a[:, :, :, :acc_a.shape[-1]] = acc_a

    v = chunk_v
    a = chunk_a
    ov = (acc_v.shape[2] - gi) if index > 0 else 0
    if ov > 0:
        ov = min(ov, v.shape[2])
        tail = result_v[:, :, gi:gi + ov].clone()
        result_v[:, :, gi:gi + ov] = _crossfade(tail, v[:, :, :ov], dim=2)
        v = v[:, :, ov:]
    write_v = gi + max(ov, 0)
    if v.shape[2] > 0:
        result_v[:, :, write_v:write_v + v.shape[2]] = v

    ova = (acc_a.shape[-1] - agi) if index > 0 else 0
    if ova > 0:
        ova = min(ova, a.shape[-1])
        tail = result_a[:, :, :, agi:agi + ova].clone()
        result_a[:, :, :, agi:agi + ova] = _crossfade(tail, a[:, :, :, :ova], dim=3)
        a = a[:, :, :, ova:]
    write_a = agi + max(ova, 0)
    if a.shape[-1] > 0:
        result_a[:, :, :, write_a:write_a + a.shape[-1]] = a

    return result_v, result_a


def _feather_mask(tr, tc, ovh, ovw, top, left, bottom, right, device, dtype):
    """A tile's weight in the accumulator: 1 in the middle, ramping to 0 on any
    edge that has a neighbour. Straight out of comfy.utils.tiled_scale_multidim,
    which is what a tiled VAE decode uses - the same bookkeeping, applied to a
    model prediction instead of a finished tile.
    """
    # COSINE, NOT LINEAR. A linear ramp meets 1.0 with a kink - the weight is
    # continuous but its slope is not, and that discontinuity is visible as a
    # faint line at the inner edge of the band. A raised cosine leaves at zero
    # slope and arrives at zero slope. TenStrip's LTX tiled sampler uses the
    # same window and its changelog records the same hunt, which is decent
    # evidence it is worth the two extra lines.
    def ramp(n, rising):
        i = torch.arange(n, device=device, dtype=dtype)
        w = 0.5 * (1.0 - torch.cos(math.pi * i / n))
        return w if rising else torch.flip(w, (0,))

    m = torch.ones((tr, tc), device=device, dtype=dtype)
    if left and ovw > 0:
        m[:, :ovw] *= ramp(min(ovw, tc), True)[None, :]
    if right and ovw > 0:
        m[:, -ovw:] *= ramp(min(ovw, tc), False)[None, :]
    if top and ovh > 0:
        m[:ovh, :] *= ramp(min(ovh, tr), True)[:, None]
    if bottom and ovh > 0:
        m[-ovh:, :] *= ramp(min(ovh, tr), False)[:, None]
    return m


class _ZeroNoise:
    """No noise. Every step after the first starts from the latent as it is."""

    def __init__(self, seed):
        self.seed = seed

    def generate_noise(self, input_latent):
        t = input_latent["samples"]
        if hasattr(t, "tensors"):
            return comfy.nested_tensor.NestedTensor(
                tuple(torch.zeros_like(x) for x in t.tensors))
        return torch.zeros_like(t)


def spatial_process_joint(chunk_v, chunk_a, cond, sp, model, noise, sampler,
                          sigmas, negative, cfg, video_mask=None, progress=None):
    """Tiles that are stepped TOGETHER instead of finished one at a time.

    WHY THIS EXISTS.

    A tiled VAE decode has no seams, and it is worth being precise about why:
    its per-tile function is a single deterministic pass, so two tiles that
    overlap compute the SAME pixels twice and the feathered accumulator simply
    reconstructs them. The mask is bookkeeping, not repair.

    spatial_process() borrows that accumulator but hands it a whole denoising
    TRAJECTORY per tile. A trajectory is not deterministic across tiles: the
    same latent patch sits at the edge of one tile and in the middle of
    another, so the transformer sees different neighbours and returns different
    content. The accumulator is then averaging two different pictures, and a
    blend between two different pictures is a seam. That is why widening the
    overlap, lengthening the fade or changing the curve only ever softened it.

    So this keeps comfy's accumulator exactly and changes what is accumulated:
    ONE forward per tile per step, merged into ONE latent, stepped once. A
    single forward is near enough deterministic given the same input, which is
    the property the decode has and a trajectory does not. Tiles are
    re-synchronised after every step, so they never get the chance to diverge.

    Cost is the same as before - tiles x steps forwards, one tile of
    activations at a time. What changes is that the tiles are solving one
    problem together rather than N problems separately.
    """
    tw = int(sp["tile_width"]) // 16
    th = int(sp["tile_height"]) // 16
    ol_w = int(sp["spatial_w_overlap"]) // 16
    ol_h = int(sp["spatial_h_overlap"]) // 16
    min_tile = int(sp["min_tile_size"]) // 16
    if tw <= 0 or th <= 0:
        raise ValueError("tile_width/tile_height must be multiples of 32 pixels")
    if ol_w >= tw or ol_h >= th:
        raise ValueError("overlap must be smaller than the tile")

    _, c, t, h, w = chunk_v.shape

    # Re-solve the grid against the frame in hand; see
    # resolve_grid_on_frame() for why the params node cannot.
    _tw, _th, ol_w, ol_h = resolve_grid_on_frame(
        sp, w, h, t, ol_w, ol_h, min_tile)
    if _tw is not None:
        tw, th = _tw, _th
    rows, cols, trows, tcols, row_ovl, col_ovl = compute_spatial_grid(
        h, w, th, tw, ol_h, ol_w, min_tile, min_tile)
    odd = ([x * 16 for x in tcols if x % 2] + [x * 16 for x in trows if x % 2])
    if odd:
        raise ValueError(
            "Tile grid produced an extent that is not a multiple of 32px: %s. "
            "H3 patchifies 2x2 latent tokens." %
            ", ".join("%dpx" % v for v in sorted(set(odd))))

    nrows, ncols = len(rows), len(cols)
    if progress is not None:
        progress.sampling(nrows * ncols * (len(sigmas) - 1))
    ta = chunk_a.shape[-1]
    dev, dt = chunk_v.device, chunk_v.dtype
    seed = getattr(noise, "seed", 0)

    # ONE noise field for the chunk, sliced per tile - so the region two tiles
    # share starts from identical noise as well as identical latent.
    try:
        base = noise.generate_noise({
            "samples": comfy.nested_tensor.NestedTensor((chunk_v, chunk_a))})
        nv_full, na_full = base.tensors[0], base.tensors[1]
    except Exception as e:
        raise RuntimeError("could not draw the chunk noise field: %s" % e)

    # cond and mask per tile, built once rather than per step
    tiles = []
    for i in range(nrows):
        for j in range(ncols):
            r0, c0, tr, tc = rows[i], cols[j], trows[i], tcols[j]
            m = _feather_mask(tr, tc, row_ovl[i] or ol_h, col_ovl[j] or ol_w,
                              top=(i > 0), left=(j > 0),
                              bottom=(i < nrows - 1), right=(j < ncols - 1),
                              device=dev, dtype=torch.float32)
            tiles.append({
                "r0": r0, "c0": c0, "tr": tr, "tc": tc,
                "cond": crop_keyframes_to_tile(cond, h, w, r0, c0, tr, tc),
                "mask": m[None, None, None],
            })
    print("[SimpleH3] joint tiling: %dx%d = %d tiles, %d step(s), stepped together"
          % (nrows, ncols, len(tiles), max(1, len(sigmas) - 1)))

    x = chunk_v
    zero = _ZeroNoise(seed)
    audio_out = chunk_a
    # audio is never tiled and never re-sampled: it is frozen in every piece,
    # exactly as the sequential path froze it.
    ma = torch.zeros((1, 32, 2, ta), device=chunk_a.device, dtype=chunk_a.dtype)

    for step in range(len(sigmas) - 1):
        two = sigmas[step:step + 2]
        acc = torch.zeros_like(x, dtype=torch.float32)
        wsum = torch.zeros((1, 1, 1, x.shape[3], x.shape[4]),
                           device=dev, dtype=torch.float32)
        for td in tiles:
            r0, c0, tr, tc = td["r0"], td["c0"], td["tr"], td["tc"]
            xt = x[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
            mv = torch.ones((1, 1, 1, tr, tc), device=dev, dtype=torch.float32)
            if video_mask is not None:
                mv = video_mask[:, :, :, r0:r0 + tr, c0:c0 + tc]
            piece = {
                "samples": comfy.nested_tensor.NestedTensor((xt, audio_out)),
                "noise_mask": comfy.nested_tensor.NestedTensor((mv, ma)),
            }
            if step == 0:
                nv = nv_full[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                n = _PreparedNoise(seed, comfy.nested_tensor.NestedTensor(
                    (nv, na_full)))
            else:
                n = zero
            out = sample_piece(piece, td["cond"], model, n, sampler, two,
                               negative, cfg, progress)
            ot = out.tensors[0].to(device=dev, dtype=torch.float32)
            if video_mask is not None:
                ot = torch.where(mv == 0, xt.to(dtype=torch.float32), ot)
            acc[:, :, :, r0:r0 + tr, c0:c0 + tc] += ot * td["mask"]
            wsum[:, :, :, r0:r0 + tr, c0:c0 + tc] += td["mask"][:, :, 0]
        x = (acc / wsum.clamp(min=1e-8)).to(dtype=dt)
        if video_mask is not None:
            x = torch.where(video_mask == 0, chunk_v, x)

    info = {"rows": rows, "cols": cols, "tile_rows": trows, "tile_cols": tcols,
            "row_overlaps": row_ovl, "col_overlaps": col_ovl,
            "orig_h": h, "orig_w": w, "joint": True,
            "steps": max(1, len(sigmas) - 1), "tiles": len(tiles)}
    return x, info


def spatial_process(chunk_v, chunk_a, cond, sp, model, noise, sampler, sigmas, negative, cfg,
                    video_mask=None, progress=None):
    """Inner loop: spatial split -> per-tile sampling -> spatial stitch.
    Mirrors the spatial split/extract/append trio. Audio is carried unchanged
    (frozen in every tile, never re-sampled). Returns (reassembled_video, info)."""
    tw = int(sp["tile_width"]) // 16
    th = int(sp["tile_height"]) // 16
    ol_w = int(sp["spatial_w_overlap"]) // 16
    ol_h = int(sp["spatial_h_overlap"]) // 16
    fw = int(sp["fade_width"]) // 16
    fh = int(sp["fade_height"]) // 16
    min_tile = int(sp["min_tile_size"]) // 16
    overlap_mode = sp["overlap_mode"]
    overlap_blend = sp["overlap_blend"]

    if tw <= 0 or th <= 0:
        raise ValueError("tile_width/tile_height must be multiples of 32 pixels")
    if ol_w >= tw or ol_h >= th:
        raise ValueError("spatial_w_overlap/spatial_h_overlap must be smaller than the tile size")
    if min_tile > th or min_tile > tw:
        raise ValueError("min_tile_size must not exceed the tile size")

    _, c, t, h, w = chunk_v.shape

    # Re-solve the grid against the frame in hand; see
    # resolve_grid_on_frame() for why the params node cannot.
    _tw, _th, ol_w, ol_h = resolve_grid_on_frame(
        sp, w, h, t, ol_w, ol_h, min_tile)
    if _tw is not None:
        tw, th = _tw, _th
    rows, cols, trows, tcols, row_ovl, col_ovl = compute_spatial_grid(h, w, th, tw, ol_h, ol_w, min_tile, min_tile)
    # Every tile extent must be an EVEN number of latent tokens: patchify_video
    # takes a 2x2 patch, floors the odd token away and then demands it back. The
    # failure lands deep in the model on the cropped keyframe, long after the
    # upscale, so check it here where the number is still legible.
    _odd = ([x * 16 for x in tcols if x % 2] + [x * 16 for x in trows if x % 2])
    if _odd:
        raise ValueError(
            "Tile grid produced an extent that is not a multiple of 32px: %s. "
            "H3 patchifies 2x2 latent tokens, so every tile side must be a "
            "multiple of 32. Adjust tile size / overlap / the upscale target "
            "(all multiples of 32), or use a different grid_rows/grid_cols."
            % ", ".join("%dpx" % v for v in sorted(set(_odd))))
    nrows, ncols = len(rows), len(cols)
    if progress is not None:
        progress.sampling(nrows * ncols * (len(sigmas) - 1))
    ta = chunk_a.shape[-1]

    acc_v = chunk_v.clone()
    tile_info = {
        "rows": rows, "cols": cols, "tile_h": th, "tile_w": tw,
        "overlap_h": ol_h, "overlap_w": ol_w,
        "row_overlaps": row_ovl, "col_overlaps": col_ovl, "min_tile": min_tile,
        "tile_rows": trows, "tile_cols": tcols, "n_cols": ncols,
        "orig_h": h, "orig_w": w, "overlap_mode": overlap_mode, "overlap_blend": overlap_blend,
    }

    # ONE NOISE FIELD FOR THE WHOLE CHUNK, sliced per tile. See _PreparedNoise
    # for why this is the difference between a visible join and none. Drawn at
    # the chunk's full spatial size so a tile's slice sits at the same picture
    # position for every tile that covers it.
    _seed = getattr(noise, "seed", 0)
    _tiled_noise = None
    try:
        _full = comfy.nested_tensor.NestedTensor((chunk_v, chunk_a))
        _base = noise.generate_noise({"samples": _full})
        _tiled_noise = (_base.tensors[0], _base.tensors[1])
    except Exception as _e:
        # Never fail the render over this: fall back to per-tile noise, which
        # is what it did before, and say so rather than seaming silently.
        print("[SimpleH3] shared tile noise unavailable (%s) - falling back to "
              "per-tile noise, expect visible joins" % _e)

    for i in range(nrows):
        for j in range(ncols):
            r0, c0 = rows[i], cols[j]
            tr, tc = trows[i], tcols[j]
            ovh = row_ovl[i]
            ovw = col_ovl[j]

            tile = torch.zeros((1, c, t, tr, tc), device=chunk_v.device, dtype=chunk_v.dtype)
            tile[:, :, :, :, :] = chunk_v[:, :, :, r0:r0 + tr, c0:c0 + tc]
            # pre-fill done-overlap strips from the accumulated re-sampled result
            if j > 0 and ovw > 0:
                tile[:, :, :, :, :ovw] = acc_v[:, :, :, r0:r0 + tr, c0:c0 + ovw]
            if i > 0 and ovh > 0:
                tile[:, :, :, :ovh, :] = acc_v[:, :, :, r0:r0 + ovh, c0:c0 + tc]

            m = spatial_fade_mask(tr, tc, ovh, ovw,
                                  done_top=(i > 0), done_left=(j > 0),
                                  fade_h=fh, fade_w=fw)
            mv = m[None, None, None]
            if video_mask is not None:
                mv = mv * video_mask[:, :, :, r0:r0 + tr, c0:c0 + tc]
            ma = torch.zeros((1, 32, 2, ta), device=chunk_a.device, dtype=chunk_a.dtype)
            piece = {
                "samples": comfy.nested_tensor.NestedTensor((tile, chunk_a)),
                "noise_mask": comfy.nested_tensor.NestedTensor((mv, ma)),
            }

            cond_tile = crop_keyframes_to_tile(cond, h, w, r0, c0, tr, tc)
            _n = noise
            if _tiled_noise is not None:
                _nv = _tiled_noise[0][:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                _n = _PreparedNoise(_seed, comfy.nested_tensor.NestedTensor(
                    (_nv, _tiled_noise[1])))
            out = sample_piece(piece, cond_tile, model, _n, sampler, sigmas, negative, cfg, progress)
            tile_v = out.tensors[0]
            if video_mask is not None:
                locked = video_mask[:, :, :, r0:r0 + tr, c0:c0 + tc] == 0
                tile_v = torch.where(locked, chunk_v[:, :, :, r0:r0 + tr, c0:c0 + tc], tile_v)

            region = acc_v[:, :, :, r0:r0 + tr, c0:c0 + tc].clone()
            if j > 0 and ovw > 0:
                tt = torch.linspace(0.0, 1.0, ovw, device=region.device, dtype=region.dtype)
                wts = blend_weights(tt, overlap_blend, overlap_mode)
                region[:, :, :, :, :ovw] = (region[:, :, :, :, :ovw] * (1.0 - wts[None, None, None, None, :])
                                            + tile_v[:, :, :, :, :ovw] * wts[None, None, None, None, :])
            if i > 0 and ovh > 0:
                tt = torch.linspace(0.0, 1.0, ovh, device=region.device, dtype=region.dtype)
                wts = blend_weights(tt, overlap_blend, overlap_mode)
                region[:, :, :, :ovh, :] = (region[:, :, :, :ovh, :] * (1.0 - wts[None, None, None, :, None])
                                            + tile_v[:, :, :, :ovh, :] * wts[None, None, None, :, None])
            band = torch.zeros((1, 1, 1, tr, tc), device=region.device, dtype=torch.bool)
            if j > 0 and ovw > 0:
                band[:, :, :, :, :ovw] = True
            if i > 0 and ovh > 0:
                band[:, :, :, :ovh, :] = True
            region = torch.where(band, region, tile_v)
            acc_v[:, :, :, r0:r0 + tr, c0:c0 + tc] = region

    if video_mask is not None:
        acc_v = torch.where(video_mask == 0, chunk_v, acc_v)

    return acc_v, tile_info


# ---------------------------------------------------------------------------
# parameter nodes
# ---------------------------------------------------------------------------

class SimpleH3LatentUpscaleWithModelParams(io.ComfyNode):
    """Bundle the H3 3D model-based latent upscale settings consumed by the Ultimate Upscale node."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SimpleH3LatentUpscaleWithModelParams",
            display_name="SimpleH3 Latent Upscale with Model Params",
            category="Simple H3 Chain/Upscale",
            description=(
                "Bundle the H3 3D latent upscale settings for the 'SimpleH3 Ultimate "
                "Upscale' node. Uses the minimax_h3_latent_upscaler_3d checkpoints "
                "from the latent_upscale_models folder (not the standard LatentUpscale "
                "loader - the H3 weights do not match its supported architectures)."
            ),
            search_aliases=["h3 upscale params", "upscale param", "h3 upscale"],
            inputs=[
                io.Combo.Input("model_name", options=_scan_models(),
                               tooltip="The H3 latent upscale model file in the latent_upscale_models folder (e.g. minimax_h3_latent_upscaler_3d_*.safetensors). Loading a non-H3 upscale model may error."),
                io.Int.Input("width", default=1280, min=64, max=4096, step=32,
                             tooltip="Target overall pixel width of the upscaled frame (snapped to a multiple of 32, the H3 upscaler's required grid). Must match the conditioning's generation size."),
                io.Int.Input("height", default=704, min=64, max=4096, step=32,
                             tooltip="Target overall pixel height of the upscaled frame (snapped to a multiple of 32, the H3 upscaler's required grid). Must match the conditioning's generation size."),
                io.Combo.Input("device", options=["cuda", "cpu"], default="cuda"),
                io.Combo.Input("precision", options=["fp16", "fp32", "bf16"], default="fp16"),
            ],
            outputs=[
                H3_UPSCALE_PARAM.Output("latent_upscale_param",
                                        tooltip="Upscale settings consumed by 'SimpleH3 Ultimate Upscale'."),
            ],
        )

    @classmethod
    def execute(cls, model_name, width, height, device, precision) -> io.NodeOutput:
        width = int(round(width / 32.0)) * 32
        height = int(round(height / 32.0)) * 32
        param = {
            "model_name": model_name,
            "width": width,
            "height": height,
            "device": device,
            "precision": precision,
        }
        return io.NodeOutput(param)


class SimpleH3LatentUpscaleParams(io.ComfyNode):
    """Bundle model-free latent upscale settings (interpolation) consumed by the
    Ultimate Upscale node. The video latent is resized spatially, audio passes
    through. Mirrors ComfyUI's 'Upscale Latent' node but keeps the H3 nested
    (video+audio) structure intact."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SimpleH3LatentUpscaleParams",
            display_name="SimpleH3 Latent Upscale Params",
            category="Simple H3 Chain/Upscale",
            description=(
                "Bundle model-free latent upscale settings for the 'SimpleH3 Ultimate "
                "Upscale' node. The chunk's video latent is resized spatially by "
                "interpolation (audio untouched) - no H3 upscale model is loaded. "
                "Target size must match the conditioning's generation size. Reference: "
                "ComfyUI 'Upscale Latent'."
            ),
            search_aliases=["h3 upscale params", "upscale param", "h3 latent upscale", "model-free upscale"],
            inputs=[
                io.Combo.Input("method", options=["nearest-exact", "bilinear", "area", "bicubic"],
                               default="bilinear",
                               tooltip="Interpolation used to resize the video latent's spatial HxW (same as Upscale Latent)."),
                io.Int.Input("width", default=1280, min=64, max=4096, step=32,
                                tooltip="Target overall pixel width of the upscaled frame (snapped to a multiple of 32). Must match the conditioning's generation size."),
                io.Int.Input("height", default=704, min=64, max=4096, step=32,
                                tooltip="Target overall pixel height of the upscaled frame (snapped to a multiple of 32). Must match the conditioning's generation size."),
            ],
            outputs=[
                H3_UPSCALE_PARAM.Output("latent_upscale_param",
                                        tooltip="Model-free upscale settings consumed by 'SimpleH3 Ultimate Upscale'."),
            ],
        )

    @classmethod
    def execute(cls, method, width, height) -> io.NodeOutput:
        width = int(round(width / 32.0)) * 32
        height = int(round(height / 32.0)) * 32
        param = {
            "method": method,
            "width": width,
            "height": height,
        }
        return io.NodeOutput(param)


class SimpleH3TemporalSplitParams(io.ComfyNode):
    """Bundle the temporal split settings consumed by the Ultimate Upscale node."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SimpleH3TemporalSplitParams",
            display_name="SimpleH3 Temporal Split Params",
            category="Simple H3 Chain/Upscale",
            description=(
                "Bundle the temporal split settings for the 'SimpleH3 Ultimate Upscale' "
                "node: how the input latent is cut into overlapping time chunks "
                "(outer loop) and how seams are anchored."
            ),
            search_aliases=["h3 temporal params", "temporal split param", "time split"],
            inputs=[
                io.Int.Input("chunk_length", default=136, min=17, max=100000, step=17,
                             tooltip="Target pixel frames per chunk (at 24 fps). MUST be a multiple of 17 (one keyframe grid step). 136 = ~5.7s, 153 = ~6.4s."),
                io.Int.Input("temporal_overlap", default=17, min=0, max=100000, step=17,
                             tooltip="Pixel frames of overlap between consecutive chunks. MUST be a multiple of 17; recommended 17. Must be smaller than chunk_length."),
                io.Float.Input("anchor_strength", default=0.999, min=0.0, max=1.0, step=0.01,
                               tooltip="How much of the previous chunk's re-sampled boundary the frozen frame-0 anchor keeps: 1.0 = exact content, 0.999 = model default, 0.0 = no anchoring."),
            ],
            outputs=[
                H3_TEMPORAL_PARAM.Output("temporal_split_param",
                                         tooltip="Temporal split settings consumed by 'SimpleH3 Ultimate Upscale'."),
            ],
        )

    @classmethod
    def execute(cls, chunk_length, temporal_overlap, anchor_strength) -> io.NodeOutput:
        if chunk_length % 17 != 0:
            raise ValueError(f"chunk_length must be a multiple of 17 (the model's keyframe grid step); got {chunk_length}")
        if temporal_overlap % 17 != 0:
            raise ValueError(f"temporal_overlap must be a multiple of 17 (the model's keyframe grid step); got {temporal_overlap}")
        if temporal_overlap >= chunk_length:
            raise ValueError("temporal_overlap must be smaller than chunk_length")
        param = {
            "chunk_length": chunk_length,
            "temporal_overlap": temporal_overlap,
            "anchor_strength": anchor_strength,
        }
        return io.NodeOutput(param)


class SimpleH3SpatialSplitParams(io.ComfyNode):
    """Bundle the spatial split settings consumed by the Ultimate Upscale node."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SimpleH3SpatialSplitParams",
            display_name="SimpleH3 Spatial Split Params",
            category="Simple H3 Chain/Upscale",
            description=(
                "Bundle the spatial tile settings for the 'SimpleH3 Ultimate Upscale' "
                "node: tile size, per-axis overlap and fade, and seam stitching "
                "rules (inner loop). Two tile sizing modes: enter explicit pixel "
                "sizes, or enter a row/column count and let the node solve an "
                "equal-size tile grid (all tiles identical, edge tiles included) - "
                "the resolved tile size is exposed as tile_width/tile_height outputs."
            ),
            search_aliases=["h3 spatial params", "spatial split param", "tile param"],
            inputs=[
                io.Int.Input("upscale_width", default=1024, min=32, max=100000, step=32,
                             tooltip="NOT USED. The tile grid is solved against the frame actually produced by the upscale, at sampling time, in every mode - so this widget cannot go stale and does not need to match anything. Kept only so saved workflows keep their widget positions."),
                io.Int.Input("upscale_height", default=1024, min=32, max=100000, step=32,
                             tooltip="NOT USED. See upscale_width. Kept only so saved workflows keep their widget positions."),
                io.Combo.Input("tile_size_mode", options=["specific_size", "rows_cols", "auto"], default="specific_size",
                               tooltip="How the tile size is determined. 'specific_size' (default): use tile_width/tile_height below. 'rows_cols': split the frame into grid_rows x grid_cols EQUAL-SIZE tiles (edge tiles included) - the per-axis overlap is auto-solved so every tile ends up exactly the same size; errors out if the solved tiles would be smaller than min_tile_size. 'auto': solve the grid from token_budget on the REAL frame - the fewest equal tiles whose per-tile forward fits the budget, preferring strips on the long axis. In 'auto' the megapixel dial moves freely and the tile count follows it; grid_rows/grid_cols and tile_width/tile_height are ignored. Both 'rows_cols' and 'auto' resolve at sampling time against the frame actually in hand, so upscale_width/height below are not used."),
                io.Int.Input("tile_width", default=512, min=32, max=100000, step=32,
                             tooltip="[specific_size mode] Tile width in PIXELS at the (upscaled) chunk resolution. Must be a multiple of 32."),
                io.Int.Input("tile_height", default=512, min=32, max=100000, step=32,
                             tooltip="[specific_size mode] Tile height in PIXELS at the (upscaled) chunk resolution. Must be a multiple of 32."),
                io.Int.Input("grid_rows", default=2, min=1, max=9, step=1,
                             tooltip="[rows_cols mode] Number of tile ROWS along the height axis (1-9)."),
                io.Int.Input("grid_cols", default=2, min=1, max=9, step=1,
                             tooltip="[rows_cols mode] Number of tile COLUMNS along the width axis (1-9)."),
                io.Int.Input("spatial_w_overlap", default=128, min=0, max=100000, step=32,
                             tooltip="Horizontal overlap in PIXELS between neighbouring tiles. Must be a multiple of 32 and smaller than the tile width. In rows_cols mode this is the DESIRED overlap; the node auto-solves the actual value (multiple of 16px, the H3 latent token) so all tiles stay equal."),
                io.Int.Input("spatial_h_overlap", default=128, min=0, max=100000, step=32,
                             tooltip="Vertical overlap in PIXELS between neighbouring tiles. Must be a multiple of 32 and smaller than the tile height. In rows_cols mode this is the DESIRED overlap; the node auto-solves the actual value (multiple of 16px, the H3 latent token) so all tiles stay equal."),
                io.Int.Input("fade_width", default=32, min=0, max=100000, step=32,
                             tooltip="Width in PIXELS of the FADE segment (mask 0->1) at the interior edge of the overlap band. The overlap band splits into a FROZEN segment (seam side, mask=0, keeps the neighbour's content) + this FADE segment (interior side). fade_width sets the fade length; the frozen segment takes the rest (overlap - fade). Default 32. Set to 0 to freeze the entire overlap strip. Clamped to the solved overlap in rows_cols mode."),
                io.Int.Input("fade_height", default=32, min=0, max=100000, step=32,
                             tooltip="Height in PIXELS of the FADE segment (mask 0->1) at the interior edge of the overlap band. The overlap band splits into a FROZEN segment (seam side, mask=0, keeps the neighbour's content) + this FADE segment (interior side). fade_height sets the fade length; the frozen segment takes the rest (overlap - fade). Default 32. Set to 0 to freeze the entire overlap strip. Clamped to the solved overlap in rows_cols mode."),
                io.Int.Input("min_tile_size", default=256, min=0, max=100000, step=32,
                             tooltip="Minimum PIXEL size of edge tiles. If a leftover edge tile would be smaller, the last tile is pulled back until it reaches at least this size; the seam overlap then grows and is blended over its full width. 256 (default) keeps small leftover tiles as-is. Must not exceed the tile size. In rows_cols mode an error is raised if the solved tile size falls below this."),
                io.Combo.Input("overlap_mode", options=["earlier", "later"], default="earlier",
                               tooltip="Who wins each shared overlap band when stitching. 'earlier' (default): the already-stitched content wins. 'later': the re-sampled tile wins. Does NOT affect the noise mask."),
                io.Combo.Input("overlap_blend", options=["linear", "smoothstep", "overwrite", "midpoint"], default="linear",
                               tooltip="How the overlap band transitions when stitching: linear cross-fade (default), smoothstep (eased), overwrite (whole band from the overlap_mode side), midpoint (hard switch at the band's middle)."),
                io.Boolean.Input("joint_steps", default=True,
                                 tooltip="Step every tile TOGETHER through each sampling step and merge them into one latent, instead of finishing each tile alone and blending the results. On: seams are structurally impossible, because there is only ever one picture being denoised. Off: the original sequential behaviour, kept so this can be compared."),
                io.Int.Input("token_budget", default=70000, min=4096, max=1000000, step=1024,
                             tooltip="[auto mode] Largest sequence length allowed in ONE tile forward, in tokens. A tile of W x H pixels over a chunk of N video latent tokens is (W/32) * (H/32) * N. The INT8-Fast kernels fault with an illegal memory access above ~74,898, and attention cost is ~quadratic below it, so this is both the crash line and the speed dial. 70000 leaves a margin under the ceiling; lower it for faster steps and more tiles, raise it for fewer, larger tiles. Ignored in the other two modes."),
            ],
            outputs=[
                H3_SPATIAL_PARAM.Output("spatial_split_param",
                                        tooltip="Spatial split settings consumed by 'SimpleH3 Ultimate Upscale'."),
                io.Int.Output("tile_width",
                              tooltip="Resolved tile width in PIXELS: the validated input in specific_size mode, or the equal-tile solution computed from upscale_width/grid_cols in rows_cols mode."),
                io.Int.Output("tile_height",
                              tooltip="Resolved tile height in PIXELS: the validated input in specific_size mode, or the equal-tile solution computed from upscale_height/grid_rows in rows_cols mode."),
            ],
        )

    @classmethod
    def execute(cls, upscale_width, upscale_height, tile_size_mode, tile_width,
                tile_height, grid_rows, grid_cols,
                spatial_w_overlap, spatial_h_overlap,
                fade_width, fade_height, min_tile_size, overlap_mode,
                overlap_blend, joint_steps, token_budget=70000) -> io.NodeOutput:
        if tile_size_mode == "auto":
            # Nothing to solve yet: the grid comes from the frame the upscale
            # actually produces, which does not exist until sampling. Carry the
            # budget through and hand back placeholder tiles that satisfy the
            # downstream sanity checks (overlap < tile) and nothing more.
            for name, v in (("spatial_w_overlap", spatial_w_overlap),
                            ("spatial_h_overlap", spatial_h_overlap),
                            ("min_tile_size", min_tile_size)):
                if v % 32 != 0:
                    raise ValueError(f"'{name}' must be a multiple of 32 pixels (the model's 2x2 latent patch grid); got {v}.")
            ph_w = max(spatial_w_overlap + 32, min_tile_size, 512)
            ph_h = max(spatial_h_overlap + 32, min_tile_size, 512)
            param = {
                "tile_width": ph_w, "tile_height": ph_h,
                "spatial_w_overlap": spatial_w_overlap,
                "spatial_h_overlap": spatial_h_overlap,
                "fade_width": min(fade_width, spatial_w_overlap),
                "fade_height": min(fade_height, spatial_h_overlap),
                "min_tile_size": min_tile_size,
                "overlap_mode": overlap_mode, "overlap_blend": overlap_blend,
                "tile_size_mode": tile_size_mode, "joint_steps": joint_steps,
                "token_budget": int(token_budget),
            }
            print(f"[SimpleH3 Spatial Split Params] auto mode: grid solved at "
                  f"sampling time for <= {int(token_budget)} tokens per tile "
                  f"forward (desired overlap h={spatial_h_overlap} "
                  f"w={spatial_w_overlap}, min tile {min_tile_size}px). "
                  f"tile_width/tile_height outputs are placeholders.")
            return io.NodeOutput(param, ph_w, ph_h)

        if tile_size_mode == "rows_cols":
            # The SHAPE is the setting; the tile size that realises it depends on
            # the frame, which does not exist yet. Solving it here from
            # upscale_width/height made those two widgets a promise about an
            # unseen frame, and a stale promise fails: 3x1 asked for, 7x2
            # delivered, and later a hard stop when the real frame was smaller
            # than the promised tile. So carry the shape and resolve it in
            # spatial_process*(), where the actual chunk is in hand.
            for name, v in (("spatial_w_overlap", spatial_w_overlap),
                            ("spatial_h_overlap", spatial_h_overlap),
                            ("min_tile_size", min_tile_size)):
                if v % 32 != 0:
                    raise ValueError(f"'{name}' must be a multiple of 32 pixels (the model's 2x2 latent patch grid); got {v}.")
            if grid_rows < 1 or grid_cols < 1:
                raise ValueError("grid_rows and grid_cols must be at least 1")
            ph_w = max(spatial_w_overlap + 32, min_tile_size, 512)
            ph_h = max(spatial_h_overlap + 32, min_tile_size, 512)
            param = {
                "tile_width": ph_w, "tile_height": ph_h,
                "spatial_w_overlap": spatial_w_overlap,
                "spatial_h_overlap": spatial_h_overlap,
                "fade_width": min(fade_width, spatial_w_overlap),
                "fade_height": min(fade_height, spatial_h_overlap),
                "min_tile_size": min_tile_size,
                "overlap_mode": overlap_mode, "overlap_blend": overlap_blend,
                "tile_size_mode": tile_size_mode, "joint_steps": joint_steps,
                "grid_rows": grid_rows, "grid_cols": grid_cols,
                "token_budget": int(token_budget),
            }
            print(f"[SimpleH3 Spatial Split Params] rows_cols mode: {grid_rows}x{grid_cols} "
                  f"grid, tiles solved at sampling time against the real frame "
                  f"(desired overlap h={spatial_h_overlap} w={spatial_w_overlap}, "
                  f"min tile {min_tile_size}px). upscale_width/upscale_height are "
                  f"not used; tile_width/tile_height outputs are placeholders.")
            return io.NodeOutput(param, ph_w, ph_h)

        for name, v in (("tile_width", tile_width), ("tile_height", tile_height),
                        ("spatial_w_overlap", spatial_w_overlap), ("spatial_h_overlap", spatial_h_overlap),
                        ("fade_width", fade_width), ("fade_height", fade_height),
                        ("min_tile_size", min_tile_size)):
            if v % 32 != 0:
                raise ValueError(f"'{name}' must be a multiple of 32 pixels (the model's 2x2 latent patch grid); got {v}.")
        if spatial_w_overlap >= tile_width:
            raise ValueError("spatial_w_overlap must be smaller than tile_width")
        if spatial_h_overlap >= tile_height:
            raise ValueError("spatial_h_overlap must be smaller than tile_height")
        if fade_width > spatial_w_overlap:
            raise ValueError("fade_width must not exceed spatial_w_overlap")
        if fade_height > spatial_h_overlap:
            raise ValueError("fade_height must not exceed spatial_h_overlap")
        if min_tile_size > tile_width or min_tile_size > tile_height:
            raise ValueError("min_tile_size must not exceed the tile size")
        param = {
            "tile_width": tile_width,
            "tile_height": tile_height,
            "spatial_w_overlap": spatial_w_overlap,
            "spatial_h_overlap": spatial_h_overlap,
            "fade_width": fade_width,
            "fade_height": fade_height,
            "min_tile_size": min_tile_size,
            "overlap_mode": overlap_mode,
            "overlap_blend": overlap_blend,
            "tile_size_mode": tile_size_mode,
            "joint_steps": joint_steps,
            "token_budget": int(token_budget),
        }
        return io.NodeOutput(param, tile_width, tile_height)


# ---------------------------------------------------------------------------
# main node
# ---------------------------------------------------------------------------

def _skip_hq_pass(latent, base_context_latent, state):
    """HQ pass off: the first-pass AV latent goes on as the finished clip. Its tail is also stored as the
    refined context, so a later clip continues from exactly these frames."""
    source = base_context_latent if base_context_latent is not None else latent
    samples = source["samples"]
    if not is_h3_av_latent(samples):
        raise ValueError("SimpleH3UltimateUpscale expects a MiniMax H3 AV latent (nested video [B,24,T,H,W] + audio [B,32,2,T])")
    video, audio = samples.tensors[0], samples.tensors[1]
    real = source.get("_simple_h3_keystone_real") if isinstance(source, dict) else None
    if real is not None and tuple(real.shape[-2:]) == tuple(video.shape[-2:]):
        # the keystone only guided sampling: the finished clip gets its real first frame back
        delivered = video.clone()
        delivered[:, :, 0:1] = real.to(device=video.device, dtype=video.dtype)
    else:
        delivered = video
    out = {"samples": comfy.nested_tensor.NestedTensor((delivered, audio))}
    context = dict(source)
    if state is not None:
        context_frames = int(state["plan"]["compatibility"]["context_length"])
        tail_tokens = min(tokens_for_frames(context_frames), int(video.shape[2]))
        audio_tokens = min(round(context_frames * FRAME_RESCALE), int(audio.shape[-1]))
        context["_simple_h3_refined_latent"] = {"samples": comfy.nested_tensor.NestedTensor((
            video[:, :, -tail_tokens:].clone(), audio[..., -audio_tokens:].clone()))}
    logging.info("Simple H3 Ultimate Upscale: HQ pass off, the first-pass latent %s is the finished clip.",
                 tuple(video.shape[-2:]))
    return out, [], [], context


class SimpleH3UltimateUpscale(io.ComfyNode):
    """One node for the full latent re-enhancement pipeline."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SimpleH3UltimateUpscale",
            display_name="Simple H3 Ultimate Upscale",
            category="Simple H3 Chain/Upscale",
            description=(
                "Re-sample an already-denoised MiniMax H3 AV latent through the full "
                "auto pipeline in one node: temporal split (outer loop) -> latent "
                "upscale (per chunk) -> spatial split (inner loop) -> per-tile "
                "sampling with preview -> spatial stitch -> temporal stitch. Each "
                "chunk/tile is sampled with a fresh guider built from the per-piece "
                "conditioning (re-anchored and cropped keyframes), keeping peak VRAM "
                "to one tile. 'latent_upscale_param', 'temporal_split_param' and "
                "'spatial_split_param' are optional - leave any unconnected to skip "
                "that stage (no upscale / single chunk / full-chunk sampling)."
            ),
            search_aliases=["h3 ultimate upscale", "ultimate upscale", "h3 auto upscale", "h3 enhance"],
            inputs=[
                io.Model.Input("model", tooltip="The diffusion model used to re-sample every chunk/tile (guider is built internally)."),
                io.Conditioning.Input("conditioning",
                                      tooltip="Conditioning used to generate this latent. Per chunk it is re-anchored in time; per tile its keyframes are spatially cropped; the frame-0 keyframe is pinned to the previous chunk's re-sampled frame."),
                io.Latent.Input("latent", tooltip="Denoised MiniMax H3 AV latent to enhance."),
                io.Noise.Input("noise", tooltip="Noise source; one noise tensor is generated per piece."),
                io.Sampler.Input("sampler", tooltip="Sampler used for every chunk/tile."),
                io.Sigmas.Input("sigmas", tooltip="Sigma schedule used for every chunk/tile."),
                io.Conditioning.Input("negative", optional=True,
                                      tooltip="Negative conditioning. When connected, a CFGGuider is used with the 'cfg' value; otherwise a basic guider (positive only)."),
                io.Boolean.Input("keep_model_loaded", default=True,
                                 tooltip="Skip this node\'s explicit H3 unloads. ComfyUI may still offload for VRAM pressure or VAE decoding. Turn off if memory is insufficient."),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01,
                               tooltip="CFG scale used when 'negative' is connected."),
                io.Boolean.Input("hq_pass", default=True, label_on="on", label_off="off (one pass)",
                                 tooltip="Off: skip this pass and send the first-pass result on unchanged (the base_context_latent "
                                         "when it is connected, otherwise the latent input), so the clip is decoded at the first-pass "
                                         "size. Keep the same setting for every clip of one final video: clips of different sizes "
                                         "cannot be joined."),
                H3_UPSCALE_PARAM.Input("latent_upscale_param", optional=True,
                                       tooltip="Output of 'SimpleH3 Latent Upscale with Model Params' (H3 3D upscaler) OR 'SimpleH3 Latent Upscale Params' (model-free interpolation). Leave unconnected to skip upscaling."),
                H3_TEMPORAL_PARAM.Input("temporal_split_param", optional=True,
                                        tooltip="Output of 'SimpleH3 Temporal Split Params'. Leave unconnected to process the latent as a single chunk."),
                H3_SPATIAL_PARAM.Input("spatial_split_param", optional=True,
                                       tooltip="Output of 'SimpleH3 Spatial Split Params'. Leave unconnected to sample each chunk whole (no tiling)."),
                H3_CHAIN_STATE.Input("state", optional=True,
                                     tooltip="Current Scene state for protected previous-refined context in Masked AV scene chains."),
                io.Latent.Input("base_context_latent", optional=True,
                    tooltip="Original first-pass AV latent when an external upscaler already resized the sampling input. Keeps continuation at base resolution while storing a separate HQ tail."),
            ],
            outputs=[
                io.Latent.Output("latent", tooltip="Upscaled, re-sampled, stitched MiniMax H3 AV latent."),
                io.Dict.Output("segments_info",
                               tooltip="DEBUG ONLY. Per-chunk metadata: frame start/count, video/audio token ranges, upscale applied."),
                io.Dict.Output("tiles_info",
                               tooltip="DEBUG ONLY. Per-chunk spatial grid metadata: offsets, tile extents, overlaps, stitching mode."),
                io.Latent.Output("context_latent",
                                 tooltip="Base sampled latent plus the compact refined tail. Connect to scene checkpoints and Loop End, not to the high-resolution decoder."),
            ],
        )

    @classmethod
    def execute(cls, latent, conditioning, model, noise, sampler, sigmas,
                negative=None, cfg=1.0,
                temporal_split_param=None, spatial_split_param=None,
                latent_upscale_param=None, keep_model_loaded=True, state=None, base_context_latent=None,
                hq_pass=True) -> io.NodeOutput:
        if not hq_pass:
            return io.NodeOutput(*_skip_hq_pass(latent, base_context_latent, state))
        samples = latent["samples"]
        if base_context_latent is not None:
            base_samples = base_context_latent.get("samples")
            if not is_h3_av_latent(base_samples):
                raise ValueError("base_context_latent must contain the original first-pass H3 AV latent.")
            if not is_h3_av_latent(samples) or base_samples.tensors[0].shape[:3] != samples.tensors[0].shape[:3] or base_samples.tensors[1].shape != samples.tensors[1].shape:
                raise ValueError("Base context and refinement input must have identical AV batch/channel/time geometry; only spatial resolution may differ.")
        if not is_h3_av_latent(samples):
            raise ValueError("SimpleH3UltimateUpscale expects a MiniMax H3 AV latent (nested video [B,24,T,H,W] + audio [B,32,2,T])")
        video = samples.tensors[0]
        audio = samples.tensors[1]
        if video.shape[0] != 1:
            raise ValueError("SimpleH3UltimateUpscale expects a single-video latent (batch 1)")

        # keep the H3 packed layout and cond row counts in lockstep (refs metadata
        # rewritten from the real latents; phantom latent-less visual refs dropped)
        conditioning = normalize_minimax_refs(conditioning)

        # fail early if the upscale target is smaller than the spatial tile size;
        # tiles can never cover a chunk smaller than one tile, which would only
        # surface as a confusing error during the sampling/stitching phase.
        #
        # ONLY in specific_size mode. In rows_cols and auto the tile size is not
        # a setting at all - it is solved from the frame at sampling time, and
        # the value carried here is a placeholder. Checking it turned a lowered
        # megapixel dial into "Upscale width (832) must be >= tile_width (2560)",
        # which is the stale-promise failure this pipeline is supposed to have
        # stopped having: the SHAPE is the setting, the resolution is free.
        _sp_mode = str((spatial_split_param or {}).get("tile_size_mode") or "")
        if (latent_upscale_param is not None and spatial_split_param is not None
                and _sp_mode not in ("rows_cols", "auto")):
            up_w = int(latent_upscale_param["width"])
            up_h = int(latent_upscale_param["height"])
            tile_w = int(spatial_split_param["tile_width"])
            tile_h = int(spatial_split_param["tile_height"])
            if up_w < tile_w:
                raise ValueError(
                    f"Upscale width ({up_w}) must be >= tile_width ({tile_w})"
                )
            if up_h < tile_h:
                raise ValueError(
                    f"Upscale height ({up_h}) must be >= tile_height ({tile_h})"
                )

        tv = video.shape[2]
        ta = audio.shape[-1]
        context_frames = 39
        previous_video = None
        if state is not None:
            cfg_plan = state["plan"]["compatibility"]
            context_frames = int(cfg_plan["context_length"])
            fingerprint = str(cfg_plan.get("generation_fingerprint", ""))
            masked_chain = any(f"type={mode}" in fingerprint for mode in ("masked_av", "transfer_av", "composed_av"))
            previous = state.get("previous_refined_latent") if masked_chain else None
            if previous is not None:
                parts = previous["samples"]
                previous_video = parts[0] if isinstance(parts, (list, tuple)) else parts.tensors[0]
            elif masked_chain and int(state["index"]) > 1:
                raise ValueError("Refined continuity checkpoint is missing. Start scene 1 in a new project folder.")
        protected_tokens = tokens_for_frames(context_frames) if previous_video is not None else 0

        if temporal_split_param is not None:
            chunk_length = int(temporal_split_param["chunk_length"])
            overlap = int(temporal_split_param["temporal_overlap"])
            bounds, frame_count = compute_segments(tv, chunk_length, overlap)
            anchor_strength = temporal_split_param["anchor_strength"]
        else:
            frame_count = frames_for_tokens(tv)
            bounds = [(0, 0, tv, frame_count)]
            anchor_strength = 0.999

        acc_v = None
        acc_a = None
        segments_debug = []
        tiles_debug = []
        upscale_models = {}
        progress = _UpscaleProgress(len(bounds))

        for i, (k0, f0, k1, f1) in enumerate(bounds):
            progress.start_chunk(i)
            chunk_v = video[:, :, k0:k1].contiguous()
            a0, a1 = audio_range(f0, f1)
            a1 = min(a1, ta)
            chunk_a = audio[:, :, :, a0:a1].contiguous()

            # 1. upscale this chunk's video (audio untouched). While the 3D upscaler
            #    is on the GPU the diffusion model isn't needed, so offload it first
            #    to avoid H3 + upscaler resident simultaneously; the next sample
            #    reloads H3 automatically.
            upscaled = False
            if latent_upscale_param is not None:
                use_model = "model_name" in latent_upscale_param
                if not keep_model_loaded and use_model and str(latent_upscale_param["device"]) == "cuda" and hasattr(model, "clone_base_uuid"):
                    # the 3D upscaler is on the GPU during upscale; offload the
                    # diffusion model so they don't reside simultaneously
                    comfy.model_management.unload_model_and_clones(model, unload_additional_models=False)
                    comfy.model_management.soft_empty_cache()
                chunk_v, _, _ = upscale_latent(chunk_v, latent_upscale_param,
                                               model_cache=upscale_models)
                upscaled = True

            chunk_mask = None
            locked = max(0, min(k1, protected_tokens) - k0)
            if locked and tuple(previous_video.shape[-2:]) != tuple(chunk_v.shape[-2:]):
                if int(state["index"]) == 1 and state.get("external_context"):
                    # a Clip Bin clip made at another size (another workflow or picture shape): Simple H3 Context
                    # already continues it from its video; here the new scene is refined without its exact frames
                    logging.warning("Simple H3: the previous clip was made at another delivery size (%s, now %s); "
                                    "continuing from its video without copying its refined frames.",
                                    tuple(previous_video.shape[-2:]), tuple(chunk_v.shape[-2:]))
                    previous_video, protected_tokens, locked = None, 0, 0
                else:
                    raise ValueError("The saved refined context uses a different delivery resolution. Start a new project.")
            if locked:
                chunk_v = chunk_v.clone()
                chunk_v[:, :, :locked] = previous_video[:, :, -protected_tokens:][:, :, k0:k0 + locked].to(chunk_v)
                chunk_mask = torch.ones((1, 1, chunk_v.shape[2], *chunk_v.shape[-2:]),
                                        device=chunk_v.device, dtype=torch.float32)
                chunk_mask[:, :, :locked] = 0

            # 2. time re-anchor; keyframe video latents are always resized to the
            #    (possibly upscaled) chunk size - the H3 packed layout requires
            #    keyframes on the sampled target's spatial grid, and in the intended
            #    workflow the conditioning is generated at the upscaled size already
            cond_i = reanchor_conditioning(conditioning, f0, f1, (chunk_v.shape[3], chunk_v.shape[4]))

            # 3. pin frame-0 keyframe to the previous chunk's re-sampled frame
            if i > 0 and acc_v is not None:
                cond_i = anchor_conditioning(cond_i, acc_v, f0, anchor_strength)

            # 4. inner loop: spatial split -> sample -> stitch
            if spatial_split_param is not None:
                _joint = bool(spatial_split_param.get("joint_steps", True))
                _fn = spatial_process_joint if _joint else spatial_process
                chunk_out_v, tile_info = _fn(
                    chunk_v, chunk_a, cond_i, spatial_split_param,
                    model, noise, sampler, sigmas, negative, cfg,
                    video_mask=chunk_mask,
                    progress=progress,
                )
                tile_info = dict(tile_info)
                tile_info["chunk"] = i
                tiles_debug.append(tile_info)
            else:
                piece = {"samples": comfy.nested_tensor.NestedTensor((chunk_v, chunk_a))}
                if chunk_mask is not None:
                    piece["noise_mask"] = comfy.nested_tensor.NestedTensor((
                        chunk_mask, torch.zeros_like(chunk_a)))
                progress.sampling(len(sigmas) - 1)
                out = sample_piece(piece, cond_i, model, noise, sampler, sigmas, negative, cfg, progress)
                chunk_out_v = out.tensors[0]
            if chunk_mask is not None:
                chunk_out_v = torch.where(chunk_mask == 0, chunk_v, chunk_out_v)

            # 5. temporal stitch
            acc_v, acc_a = temporal_append(acc_v, acc_a, chunk_out_v, chunk_a, i, k0, f0)
            if locked:
                acc_v[:, :, k0:k0 + locked] = chunk_v[:, :, :locked]

            segments_debug.append({
                "chunk": i,
                "frame_start": f0,
                "frame_count": f1 - f0,
                "video_tokens": [k0, k1],
                "audio_tokens": list(audio_range(f0, f1)),
                "upscaled": upscaled,
                "spatial_h": chunk_v.shape[3],
                "spatial_w": chunk_v.shape[4],
                "protected_video_tokens": locked,
            })
            progress.finish_chunk()

        # all chunks sampled & stitched: the diffusion model is no longer needed,
        # unload it so the caller (e.g. VAE decode of the large latent) gets the VRAM
        if not keep_model_loaded and hasattr(model, "clone_base_uuid"):
            comfy.model_management.unload_model_and_clones(model, unload_additional_models=False)
            comfy.model_management.soft_empty_cache()

        out = {"samples": comfy.nested_tensor.NestedTensor((acc_v, acc_a))}
        upscale_models.clear()
        context = dict(base_context_latent if base_context_latent is not None else latent)
        if state is not None:
            tail_tokens = min(tokens_for_frames(context_frames), int(acc_v.shape[2]))
            audio_tokens = min(round(context_frames * FRAME_RESCALE), int(acc_a.shape[-1]))
            context["_simple_h3_refined_latent"] = {"samples": comfy.nested_tensor.NestedTensor((
                acc_v[:, :, -tail_tokens:].clone(), acc_a[..., -audio_tokens:].clone()))}
        progress.finish()
        return io.NodeOutput(out, segments_debug, tiles_debug, context)


class SimpleH3UltimateUpscaleAdvanced(SimpleH3UltimateUpscale):
    @classmethod
    def define_schema(cls):
        schema = super().define_schema()
        schema.node_id = "SimpleH3UltimateUpscaleAdvanced"
        schema.display_name = "Simple H3 Ultimate Upscale — Advanced"
        schema.description = (
            "Protected previous-HQ upscale with KSampler Advanced-style controls. "
            "Steps defines the full schedule; start/end select its refinement interval. "
            "Audio stays unchanged. Leftover noise is experimental for HQ continuation: "
            "use disable for a finished decode and clean saved context."
        )
        schema.search_aliases = ["h3 upscale advanced", "protected HQ advanced"]
        schema.inputs = [i for i in schema.inputs if i.id not in ("noise", "sampler", "sigmas", "cfg")]
        schema.inputs[3:3] = [
            io.Combo.Input("add_noise", options=["enable", "disable"], default="enable"),
            io.Int.Input("noise_seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
            io.Int.Input("steps", default=8, min=1, max=10000),
            io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
            io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="lcm"),
            io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="beta"),
            io.Int.Input("start_at_step", default=6, min=0, max=10000,
                         tooltip="Start index in the full schedule. At or beyond end: upscale/protect only, no sampling."),
            io.Int.Input("end_at_step", default=10000, min=0, max=10000),
            io.Combo.Input("return_with_leftover_noise", options=["disable", "enable"], default="disable",
                           tooltip="Disable forces the selected interval to finish at sigma zero. Enable retains its ending sigma."),
        ]
        return schema

    @classmethod
    def execute(cls, latent, conditioning, model, add_noise, noise_seed, steps, cfg,
                sampler_name, scheduler, start_at_step, end_at_step,
                return_with_leftover_noise, negative=None, temporal_split_param=None,
                spatial_split_param=None, latent_upscale_param=None,
                keep_model_loaded=True, state=None, base_context_latent=None, hq_pass=True) -> io.NodeOutput:
        if not hq_pass:
            return io.NodeOutput(*_skip_hq_pass(latent, base_context_latent, state))
        schedule = comfy.samplers.KSampler(
            model, steps, device="cpu", sampler=sampler_name, scheduler=scheduler, denoise=1.0)
        sigmas = schedule.sigmas.clone()
        if end_at_step < len(sigmas) - 1:
            sigmas = sigmas[:end_at_step + 1]
            if return_with_leftover_noise == "disable":
                sigmas[-1] = 0
        sigmas = sigmas[min(start_at_step, len(sigmas) - 1):]
        noise = Noise_RandomNoise(noise_seed) if add_noise == "enable" else _ZeroNoise(noise_seed)
        return super().execute(
            latent=latent, conditioning=conditioning, model=model, noise=noise,
            sampler=comfy.samplers.sampler_object(sampler_name), sigmas=sigmas,
            negative=negative, cfg=cfg, temporal_split_param=temporal_split_param,
            spatial_split_param=spatial_split_param, latent_upscale_param=latent_upscale_param,
            keep_model_loaded=keep_model_loaded, state=state, base_context_latent=base_context_latent)
