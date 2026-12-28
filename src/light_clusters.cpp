/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// The rasterizer's light lists, host side (see light_clusters.hpp).
//

#include "light_clusters.hpp"

#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>

#include "shaders/shaderio.h"
#include "shaders/light_clusters.h.slang"

// Pre-compiled shader
#include "_autogen/light_clusters.slang.h"

static constexpr const char* kMemoryCategory = "Light clusters";
static constexpr uint32_t    kGroup          = 64;  // light_clusters.slang's workgroup, a thread a cluster

static constexpr VkPipelineStageFlags2 kReaders = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                               | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

static constexpr VkDeviceSize kTableBytes = VkDeviceSize(shaderio::LC_CLUSTERS) * shaderio::LC_STRIDE * sizeof(uint32_t);

void LightClusters::init(Resources& resources)
{
  const VkDevice device = resources.allocator.getDevice();

  for(nvvk::Buffer* table : {&m_table, &m_oldTable})
  {
    NVVK_CHECK(resources.allocator.createBuffer(*table, kTableBytes,
                                                VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT
                                                    | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
    resources.appMemoryTracker.track(kMemoryCategory, table->allocation);
  }
  NVVK_DBG_NAME(m_table.buffer);
  NVVK_DBG_NAME(m_oldTable.buffer);

  // everything is reached by its address: no descriptors
  const VkPushConstantRange pushConstant{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(shaderio::LightClusterPushConstant)};
  const VkPipelineLayoutCreateInfo layoutInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };
  NVVK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);

  const VkShaderModuleCreateInfo shaderInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = light_clusters_slang_sizeInBytes,
      .pCode    = light_clusters_slang,
  };
  const VkComputePipelineCreateInfo pipelineInfo{
      .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .pNext = &shaderInfo,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                 .pName = "main"},
      .layout = m_pipelineLayout,
  };
  NVVK_CHECK(vkCreateComputePipelines(device, nullptr, 1, &pipelineInfo, nullptr, &m_pipeline));
  NVVK_DBG_NAME(m_pipeline);
}

void LightClusters::deinit(Resources& resources)
{
  const VkDevice device = resources.allocator.getDevice();
  for(nvvk::Buffer* table : {&m_table, &m_oldTable})
  {
    if(table->buffer != VK_NULL_HANDLE)
    {
      resources.appMemoryTracker.untrack(kMemoryCategory, table->allocation);
      resources.allocator.destroyBuffer(*table);
    }
    *table = {};
  }
  vkDestroyPipeline(device, m_pipeline, nullptr);
  vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
  m_pipeline       = {};
  m_pipelineLayout = {};
}

void LightClusters::cmdBuild(VkCommandBuffer cmd, Resources& resources, nvvk::ProfilerGpuTimer* profiler)
{
  auto section = profiler->cmdFrameSection(cmd, "Light Clusters");

  // the previous frame's draws read the lists, and its passes the ones before
  nvvk::cmdMemoryBarrier(cmd, kReaders, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
  const VkBufferCopy whole{.size = kTableBytes};
  vkCmdCopyBuffer(cmd, m_table.buffer, m_oldTable.buffer, 1, &whole);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);

  const shaderio::LightClusterPushConstant push{
      .frameInfo     = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address,
      .gltfScene     = (shaderio::GltfScene*)resources.gpuView().sceneDesc(),
      .lightClusters = table(),
  };
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdDispatch(cmd, (uint32_t(shaderio::LC_CLUSTERS) + kGroup - 1) / kGroup, 1, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kReaders, VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}
