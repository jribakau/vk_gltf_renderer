/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// The rasterizer's bounced light, host side (see gi_probes.hpp).
//

#include "gi_probes.hpp"

#include <array>

#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>

#include "shaders/shaderio.h"
#include "shaders/gi_probes.h.slang"

// Pre-compiled shader
#include "_autogen/gi_probes.slang.h"

static constexpr const char* kMemoryCategory = "Bounced light";
static constexpr int         kMaxUpdates     = 4096;  // probes a frame: the list goes up with vkCmdUpdateBuffer (64 KB)

static constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

GiProbes::GiProbes()
    : m_schedule(shaderio::GI_CASCADES, shaderio::GI_NX, shaderio::GI_NY, shaderio::GI_NZ)
{
}

void GiProbes::registerParameters(SettingsRegistry* settings)
{
  settings->add({.name = "rasterGi",
                 .help = "Rasterizer: probes updated a frame for the bounced light (0: none, and the environment lights "
                         "every surface as if outdoors)"},
                &m_probesPerFrame, Persist::eNo, 0, kMaxUpdates);
  settings->add({.name = "rasterGiSpacing",
                 .help = "Rasterizer: metres between the probes nearest the eye; each of the wider grids doubles it"},
                &m_spacing, Persist::eNo, 0.1F, 8.0F);
}

bool GiProbes::active(const Resources& resources) const
{
  return m_probesPerFrame > 0 && resources.gpuView().hasContent() && resources.gpuView().tlas() != VK_NULL_HANDLE;
}

int GiProbes::framesToSettle(const Resources& resources) const
{
  if(!active(resources))
    return 0;
  // twice the rounds a probe averages over: the later bounces come in a round after the ones they are of
  return int(2.0F * shaderio::GI_MAX_COUNT * float(shaderio::GI_PROBES) / float(m_probesPerFrame)) + 1;
}

void GiProbes::init(Resources& resources)
{
  const VkDevice device = resources.allocator.getDevice();

  // Set 0 is the scene's, for its textures and the environment; set 1 a push descriptor with the TLAS
  m_bindings.addBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  NVVK_CHECK(m_bindings.createDescriptorSetLayout(device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_descLayout));
  NVVK_DBG_NAME(m_descLayout);

  const std::array<VkDescriptorSetLayout, 2> layouts{resources.descriptorSetLayout[0], m_descLayout};
  const VkPushConstantRange pushConstant{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(shaderio::GiProbesPushConstant)};
  const VkPipelineLayoutCreateInfo layoutInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount         = uint32_t(layouts.size()),
      .pSetLayouts            = layouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };
  NVVK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);

  const VkShaderModuleCreateInfo shaderInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = gi_probes_slang_sizeInBytes,
      .pCode    = gi_probes_slang,
  };
  const auto create = [&](const char* entry, VkPipeline* out) {
    const VkComputePipelineCreateInfo pipelineInfo{
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                   .pNext = &shaderInfo,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                   .pName = entry},
        .layout = m_pipelineLayout,
    };
    NVVK_CHECK(vkCreateComputePipelines(device, nullptr, 1, &pipelineInfo, nullptr, out));
  };
  create("traceMain", &m_tracePipeline);
  NVVK_DBG_NAME(m_tracePipeline);
  create("blendMain", &m_blendPipeline);
  NVVK_DBG_NAME(m_blendPipeline);
}

void GiProbes::deinit(Resources& resources)
{
  const VkDevice device = resources.allocator.getDevice();
  for(nvvk::Buffer* buffer : {&m_table, &m_rays, &m_updates})
  {
    if(buffer->buffer == VK_NULL_HANDLE)
      continue;
    resources.appMemoryTracker.untrack(kMemoryCategory, buffer->allocation);
    resources.allocator.destroyBuffer(*buffer);
    *buffer = {};
  }
  vkDestroyPipeline(device, m_tracePipeline, nullptr);
  vkDestroyPipeline(device, m_blendPipeline, nullptr);
  vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
  vkDestroyDescriptorSetLayout(device, m_descLayout, nullptr);
  m_tracePipeline  = {};
  m_blendPipeline  = {};
  m_pipelineLayout = {};
  m_descLayout     = {};
  m_bindings.clear();
  m_fresh = true;
}

void GiProbes::cmdUpdate(VkCommandBuffer cmd, Resources& resources, const glm::vec3& eye, nvvk::ProfilerGpuTimer* profiler)
{
  auto section = profiler->cmdFrameSection(cmd, "Bounced Light");

  if(m_table.buffer == VK_NULL_HANDLE)
  {
    const auto make = [&](nvvk::Buffer& buffer, size_t words) {
      NVVK_CHECK(resources.allocator.createBuffer(buffer, words * sizeof(uint32_t),
                                                  VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT
                                                      | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
      resources.appMemoryTracker.track(kMemoryCategory, buffer.allocation);
    };
    make(m_table, shaderio::GI_HEADER + size_t(shaderio::GI_PROBES) * shaderio::GI_STRIDE);
    NVVK_DBG_NAME(m_table.buffer);
    make(m_rays, size_t(kMaxUpdates) * shaderio::GI_ROUND);
    NVVK_DBG_NAME(m_rays.buffer);
    make(m_updates, size_t(kMaxUpdates));
    NVVK_DBG_NAME(m_updates.buffer);
    m_fresh = true;
  }

  // the previous frame's draws read the table, and its passes the list
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute, kCompute | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);

  if(m_fresh || m_spacing != m_tableSpacing)
  {
    vkCmdFillBuffer(cmd, m_table.buffer, 0, VK_WHOLE_SIZE, 0);  // no probe holds a round
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(cmd, m_table.buffer, 0, sizeof(float), &m_spacing);
    m_schedule.clear();
    m_tableSpacing = m_spacing;
    m_fresh        = false;
  }

  std::vector<GiSchedule::Window> windows;
  for(int c = 0; c < shaderio::GI_CASCADES; c++)
  {
    const float s = shaderio::giSpacing(m_spacing, c);
    windows.push_back({shaderio::giFirst(eye.x, s, shaderio::GI_NX), shaderio::giFirst(eye.y, s, shaderio::GI_NY),
                       shaderio::giFirst(eye.z, s, shaderio::GI_NZ)});
  }
  m_schedule.next(windows, m_probesPerFrame, m_places);
  vkCmdUpdateBuffer(cmd, m_updates.buffer, 0, m_places.size() * sizeof(uint32_t), m_places.data());
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, kCompute, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

  nvvk::WriteSetContainer writes;
  writes.append(m_bindings.getWriteSet(0), resources.gpuView().tlas());
  vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 1, uint32_t(writes.size()), writes.data());
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &resources.descriptorSet, 0, nullptr);
  shaderio::GiProbesPushConstant push{};
  push.frameInfo = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  push.gltfScene = (shaderio::GltfScene*)resources.gpuView().sceneDesc();
  push.probes    = table();
  push.rays      = reinterpret_cast<uint32_t*>(m_rays.address);
  push.updates   = reinterpret_cast<uint32_t*>(m_updates.address);
  push.eye       = eye;
  push.round     = m_round++;
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tracePipeline);
  vkCmdDispatch(cmd, uint32_t(m_places.size()), 1, 1);
  nvvk::cmdMemoryBarrier(cmd, kCompute, kCompute, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_blendPipeline);
  vkCmdDispatch(cmd, uint32_t(m_places.size()), 1, 1);
  nvvk::cmdMemoryBarrier(cmd, kCompute, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute, VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}
