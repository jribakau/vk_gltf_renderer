/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

//
// The sky's images while nobody can see the sky, as deep under the ground: they leave the graphics card for system memory and come
// back as they were. A few in each frame, so that nothing is waited for; making them again takes a third of a second.
//

#include <cstdint>
#include <vector>

#include <nvvk/resource_allocator.hpp>

struct Resources;
class SkyBruneton;
class SkyClouds;

class SkyAway
{
public:
  // Whether they are all there: only then may a frame draw a sky, or one be baked
  bool here() const { return m_is == Is::eHere; }

  // Recorded at the start of a frame, before anything reads the sky. At least one image goes or comes, and up to `bytes` of them.
  // True when the frame has other descriptor sets of the sky than the last one (Resources::skyLutDescriptorSet)
  bool step(VkCommandBuffer cmd, Resources& res, SkyBruneton& air, SkyClouds& clouds, bool wanted, uint64_t bytes);
  void deinit(Resources& res);

private:
  enum class Is
  {
    eHere,
    eLeaves,
    eAway,
    eComes,
  } m_is = Is::eHere;

  void makeStandIns(VkCommandBuffer cmd, Resources& res, SkyBruneton& air, SkyClouds& clouds);
  // Copies the next of `images`, from here or back to here. True when that was the last
  bool copy(VkCommandBuffer cmd, Resources& res, const std::vector<nvvk::Image*>& images, uint64_t bytes);

  size_t                    m_next   = 0;  // of the images to go or to come
  uint32_t                  m_frames = 0;  // since they went
  std::vector<nvvk::Buffer> m_kept;        // what each holds, in system memory
  nvvk::Image               m_flat, m_deep;  // a texel each, for the descriptor sets that are bound meanwhile: nothing reads them
};
