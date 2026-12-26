/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <nvvk/profiler_vk.hpp>
#include <nvvk/resources.hpp>

#include "resources.hpp"

//-------------------------------------------------------------------------------------------------------
// LightClusters: the rasterizer's light lists (shaders/light_clusters.h.slang), the host's part: the
// table on the device, and the pass that fills it each frame from the frame's camera and the scene's
// lights (shaders/light_clusters.slang). What draws reads it through its address, which stays the same
// for as long as the rasterizer lives, so recorded commands may bake it.
//-------------------------------------------------------------------------------------------------------
class LightClusters
{
public:
  void init(Resources& resources);
  void deinit(Resources& resources);

  // Fill the lists for the frame in Resources::bFrameInfo, which must be written and visible to compute.
  // They are ready for compute and fragment shaders after it. What they were goes to oldTable() first.
  void cmdBuild(VkCommandBuffer cmd, Resources& resources, nvvk::ProfilerGpuTimer* profiler);

  uint32_t* table() const { return reinterpret_cast<uint32_t*>(m_table.address); }

  // The lists before the last cmdBuild, for what is kept from one frame to the next by a light's place in them
  uint32_t* oldTable() const { return reinterpret_cast<uint32_t*>(m_oldTable.address); }

private:
  nvvk::Buffer     m_table;
  nvvk::Buffer     m_oldTable;
  VkPipelineLayout m_pipelineLayout{};
  VkPipeline       m_pipeline{};
};
