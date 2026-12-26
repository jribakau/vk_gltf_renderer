/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <functional>

#include <glm/glm.hpp>
#include <nvvk/descriptors.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvk/resources.hpp>

#include "gi_schedule.hpp"
#include "resources.hpp"
#include "settings_registry.hpp"

//-------------------------------------------------------------------------------------------------------
// GiProbes: the rasterizer's bounced light (shaders/gi_probes.h.slang), the host's part: the table of
// probes on the device, and the two passes that update some of them each frame (shaders/gi_probes.slang).
//
//   if(probes.active(resources)) probes.cmdUpdate(cmd, resources, eye, profiler);  // before what reads them
//
// The table is made when the setting (rasterGi) first has a frame to serve and kept until the rasterizer
// goes. It keeps its light across frames; clear() forgets it, for a new scene.
//-------------------------------------------------------------------------------------------------------
class GiProbes
{
public:
  GiProbes();

  void init(Resources& resources);
  void deinit(Resources& resources);
  void registerParameters(SettingsRegistry* settings);

  // Whether a frame has probes: the setting is on and the scene has something for rays to meet
  bool active(const Resources& resources) const;

  // One round for some of the probes around `eye`, from the frame in Resources::bFrameInfo, which must be
  // written and visible to compute. The table is ready for compute and fragment shaders after it.
  void cmdUpdate(VkCommandBuffer cmd, Resources& resources, const glm::vec3& eye, nvvk::ProfilerGpuTimer* profiler);

  void clear() { m_fresh = true; }

  // The frames it takes the probes to settle after a change; 0 where a frame has none
  int framesToSettle(const Resources& resources) const;

  // Null until the first update; the same from then on
  uint32_t* table() const { return reinterpret_cast<uint32_t*>(m_table.address); }

private:
  int   m_probesPerFrame = 4096;
  float m_spacing        = 0.5F;

  GiSchedule            m_schedule;
  std::vector<uint32_t> m_places;
  bool                  m_fresh        = true;  // the table holds nothing of use
  float                 m_tableSpacing = 0.0F;  // the spacing it was cleared for
  int                   m_round        = 0;

  nvvk::Buffer             m_table;
  nvvk::Buffer             m_rays;
  nvvk::Buffer             m_updates;
  nvvk::DescriptorBindings m_bindings;
  VkDescriptorSetLayout    m_descLayout{};
  VkPipelineLayout         m_pipelineLayout{};
  VkPipeline               m_tracePipeline{};
  VkPipeline               m_blendPipeline{};
};
