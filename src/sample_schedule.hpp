/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

//-------------------------------------------------------------------------------------------------------
// How many samples per pixel the path tracer traces in a frame.
//
// frameSamples():         the frame ends exactly on the next stop -- the samples cap, or a count
//                         --outputSamples saves -- so a stop is never stepped over, whatever the samples
//                         per frame.
// FrameRateControl:       Auto SPP's frame-rate targets: climbs to the target frame time, then holds
//                         the count while the view is still.
// ThroughputSearch:       Auto SPP's Throughput target, the samples per frame with the lowest frame
//                         time per sample.
// frameTraces():          the frame traces at all: something changed, or the accumulation has samples to add.
// frameMaxDepth():        the bounces a frame's paths take: the still's, or the DLSS frames' cap below it.
// dlssFrameSamples():     the samples a DLSS frame traces: the host's count once the view has held still,
//                         as many of them as fit a short frame; 1 from the frame a change lands on.
// frameStartsDepth():     the frame writes the view's depth afresh, at the size it traces.
// accumulationComplete(): the cap is reached: the samples, or the frames of a view that has none; or
//                         the adaptive stop found nearly every pixel done.
// timeIsUp():             a still's time limit has passed.
// stillClampLevel():      the still's firefly clamp with the user's scale on it.
//-------------------------------------------------------------------------------------------------------

#include <algorithm>
#include <span>

namespace sample_schedule {

// Samples per pixel to trace this frame: `perFrame`, or fewer when the accumulation would step over
// `maxSamples` or the next of the sorted `stops` above `accumulated`. Always at least one.
inline int frameSamples(int accumulated, int perFrame, int maxSamples, std::span<const int> stops)
{
  int count = std::min(perFrame, maxSamples - accumulated);
  if(const auto next = std::upper_bound(stops.begin(), stops.end(), accumulated); next != stops.end())
    count = std::min(count, *next - accumulated);
  return std::max(count, 1);
}

// Whether the frame traces. `changed`: the scene or a setting did, and the accumulation starts over;
// `refining`: the accumulation has samples to add (the renderer's frame counter). `variantLeftWork`: a
// shader variant built off the frame was taken in on a frame with neither, and left a build that only a
// frame's own preparation does (PathTracer::takeBuiltVariant). A variant taken in whole is no reason to
// trace: frameSamples() gives at least one sample, so a frame traced for it put a finished still one
// past Max Samples, and the still's denoiser ran again on the new count.
inline bool frameTraces(bool changed, bool refining, bool variantLeftWork)
{
  return changed || refining || variantLeftWork;
}

// The view has reached Max Samples (`maxSamples`): `accumulated` samples per pixel since the last reset,
// `frameCount` frames (-1 right after a reset). A view that accumulates no samples -- the rasterizer,
// a still refined by DLSS frames alone -- counts its frames instead. Not once samples accumulate: a
// still's DLSS hand-off frames are frames that add no sample, and counting them ended it one short.
// `converged`: the adaptive stop found all but a few pixels done (ptAdaptiveDone), which ends a view
// with samples before the cap.
// How much of the noisy image a denoise blends back (Keep detail): a share of `keep` that grows with the
// samples while the image still refines, so early frames aren't noisy, and all of it on the final image,
// however many samples it stopped at. A share of the cap alone, an adaptive stop denoises harder the
// higher Refine samples is.
inline float denoiseBlend(float keep, int samples, int maxSamples, bool finalImage)
{
  if(keep <= 0.f || maxSamples <= 0)
    return 0.f;
  if(finalImage)
    return keep;
  return keep * std::clamp(float(samples) / float(maxSamples), 0.f, 1.f);
}

inline bool accumulationComplete(int frameCount, int accumulated, int maxSamples, bool converged = false)
{
  if(frameCount < 0)
    return false;
  if(accumulated > 0 && converged)
    return true;
  return accumulated > 0 ? accumulated >= maxSamples : frameCount >= maxSamples;
}

// A still's time limit (ptTimeLimit): up once the accumulation has traced for `limit` seconds (0: no
// limit), `seconds` being the time its frames took, not the time since it began: a still left finished
// and given a longer limit goes on for the difference. Never before the still has samples of its own.
inline bool timeIsUp(double seconds, double limit, int accumulated)
{
  return limit > 0.0 && accumulated > 0 && seconds >= limit;
}

// The firefly clamp of an accumulation's frames (PathtracePushConstant::fireflyClampStill) with the
// user's scale on it (ptClampStillScale): `still` the level set for stills (0: the moving view's,
// `moving`). 1 leaves it as set; 0 or less is no clamp, a level no light reaches (not 0, which the
// kernel reads as the moving view's).
inline float stillClampLevel(float still, float moving, float scale)
{
  if(scale == 1.0F)
    return still;
  const float base = still > 0.0F ? still : moving;
  if(base <= 0.0F)  // no clamp set at all
    return still;
  return scale > 0.0F ? base * scale : 1e30F;
}

// The bounces this frame's paths take: `maxDepth`, or on a DLSS frame `maxDepthDlss` when it is lower
// (0: the same as the still's). Never above the still's, so the moving view is never the costlier one.
inline int frameMaxDepth(int maxDepth, int maxDepthDlss, bool dlss)
{
  return dlss && maxDepthDlss > 0 ? std::min(maxDepth, maxDepthDlss) : maxDepth;
}

// The frame writes the view's depth afresh, at the size it traces (processPixel's rule; the frames
// between only bring a still's depth nearer, sample by sample). `firstFrame`: an accumulation's first
// (ePtFirstFrame). `dlssFrame`: DLSS draws it, at its input size, into the corner of the depth image.
// `accumulated`: the still's samples before it, none again on the frame a still takes over from DLSS.
// What reads the depth (the grid, the gizmo) reads it at the size of the last frame that started it.
inline bool frameStartsDepth(bool firstFrame, bool dlssFrame, int accumulated)
{
  return firstFrame || (!dlssFrame && accumulated == 0);
}

// The samples a DLSS frame traces, `asked` the host's (ptSamplesDlss: more than 1 only while a still
// refines with DLSS). 1 until the view has held still `holdMs` (`heldMs` since the last reset): the frame
// a move lands on, and the frames of a drag between its inputs, trace one at once, before the host's own
// 1 arrives a frame or two later. Then as many as fit `budgetMs` of path trace at `sampleMs` a sample
// (0: not measured yet, 1), so a refining frame is never so long that the frame a drag starts on waits
// long behind it.
inline int dlssFrameSamples(int asked, double heldMs, double sampleMs, double holdMs, double budgetMs)
{
  if(asked <= 1 || heldMs < holdMs || !(sampleMs > 0.0))
    return 1;
  return std::clamp(int(budgetMs / sampleMs), 1, asked);
}

// Auto SPP's frame-rate targets, over one accumulation (restart() on every reset). From one sample per
// frame it adds one each frame until the path-trace GPU time reaches the target, steps back down while
// it is over the target, and once it has reached the target it never climbs again until the next reset:
// the view is still, so the cost of a sample does not change, and climbing again on a timing wobble is
// what made the count fluctuate. The GPU time lags the count by a few frames, which a step of one keeps
// small.
class FrameRateControl
{
public:
  static constexpr double kLow  = 0.8;  // Under this fraction of the target the count climbs
  static constexpr double kHigh = 1.1;  // Over this fraction of the target it steps down

  void restart() { *this = {}; }
  bool held() const { return m_held; }

  // The latest path-trace GPU time `gpuMs`, with `samples` the count returned last time. Returns the
  // count to trace next.
  int update(int samples, double gpuMs, double targetMs, int minSamples, int maxSamples)
  {
    if(gpuMs <= 0.0)
      return samples;
    if(gpuMs > targetMs * kHigh)
      return std::max(samples - 1, minSamples);
    if(gpuMs >= targetMs * kLow)
      m_held = true;
    if(!m_held && samples < maxSamples)
      return samples + 1;
    return samples;
  }

private:
  bool m_held{false};  // The target was reached: no more climbing in this accumulation
};

// Auto SPP's Throughput target: the samples per frame with the lowest frame time per sample. Several
// samples per frame amortize the per-frame work, but on some scenes they cost more per sample than one
// (measured on complex scenes), so the count is searched, not derived from a frame time. The frame time
// is the whole frame's (wall time), since the per-frame work is what the samples share. From one, it
// tries counts kStep apart until a frame would pass `maxFrameMs`, then settles on the one with the
// lowest time per sample; a larger count must beat a smaller one by more than the timing noise. All are
// tried: the gain of one step can be small (a few percent) while the larger counts gain more. Each is
// measured over a span of time rather than a number of frames, since short frames are the noisiest.
//
// A search is one view's: once settled it never measures again, and a frame's samples are one dispatch,
// so the count of a light view kept for a dear one (64 a frame at 90 ms a sample) would be a frame of
// seconds, past the time the driver gives one. restart() at each accumulation: the next count is tried
// only while the frame it predicts from this view's own time fits `maxFrameMs`.
class ThroughputSearch
{
public:
  static constexpr int    kStep         = 4;      // Each count tried is kStep times the previous one
  static constexpr int    kMinReadings  = 4;      // Frame times averaged per count, at least...
  static constexpr double kMinMeasureMs = 250.0;  // ...and over this much time
  static constexpr double kMinGain      = 0.01;   // A smaller gain per sample is noise

  void restart() { *this = {}; }

  // The time `frameMs` of a frame of `samples` per pixel (the count returned last time). Returns the
  // count to trace next.
  int update(int samples, double frameMs, double maxFrameMs, int maxSamples)
  {
    if(m_settled)
      return m_best;
    if(samples != m_measuring)  // a new count: start averaging
    {
      m_measuring = samples;
      m_sumMs     = 0.0;
      m_readings  = 0;
    }
    if(frameMs <= 0.0)
      return samples;
    m_sumMs += frameMs;
    if(++m_readings < kMinReadings || m_sumMs < kMinMeasureMs)
      return samples;

    const double perSample = m_sumMs / m_readings / samples;
    if(m_best == 0 || perSample < m_bestPerSample * (1.0 - kMinGain))
    {
      m_best          = samples;
      m_bestPerSample = perSample;
    }
    const int next = samples * kStep;
    if(next > maxSamples || perSample * next > maxFrameMs)  // the next frame would be too long
      return settle();
    return next;
  }

  bool settled() const { return m_settled; }
  int  best() const { return m_best; }

private:
  int settle()
  {
    m_settled = true;
    return m_best;
  }

  int    m_measuring{0};  // Count whose times are being averaged
  double m_sumMs{0.0};
  int    m_readings{0};
  int    m_best{0};  // Count with the lowest time per sample so far
  double m_bestPerSample{0.0};
  bool   m_settled{false};
};

}  // namespace sample_schedule
