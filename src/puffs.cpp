/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// Puffs: smoke, dust, chips and sparks, drawn over the image the tone mapper takes (see puffs.hpp).

#include "puffs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <numeric>

#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>

#include "_autogen/puffs.slang.h"

static_assert(sizeof(shaderio::Puff) == 80 && offsetof(shaderio::PuffsFrame, frameInfo) % 8 == 0, "as the shader has them (scalar)");
static_assert(sizeof(shaderio::PuffsPush) <= 128, "fits any device's push constants");

static constexpr const char* kMemoryCategory = "Puffs";
static constexpr VkFormat    kFormat         = VK_FORMAT_R16G16B16A16_SFLOAT;
// PuffsFrame, then the puffs, in a frame's buffer
static constexpr size_t kPuffsOffset = (sizeof(shaderio::PuffsFrame) + 15) & ~size_t(15);
static constexpr size_t kFrameBytes  = kPuffsOffset + PUFFS_MOST * sizeof(shaderio::Puff);

void Puffs::init(Resources& resources)
{
  m_device           = resources.allocator.getDevice();
  m_alloc            = &resources.allocator;
  m_appMemoryTracker = &resources.appMemoryTracker;
  m_app              = resources.app;
  NVVK_CHECK(m_out.init({.device = m_device, .alloc = m_alloc, .colorFormats = {kFormat}, .debugName = "Puffs out"}));
  createPipelines(resources);
}

void Puffs::show(const std::vector<shaderio::Puff>& puffs)
{
  if(puffs.empty() && m_puffs.empty())
    return;
  m_puffs.assign(puffs.begin(), puffs.begin() + std::min<size_t>(puffs.size(), PUFFS_MOST));
  ++m_version;
}

void Puffs::createPipelines(Resources& resources)
{
  m_bindings.addBinding(shaderio::PuffsBindings::ePuffsIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
  m_bindings.addBinding(shaderio::PuffsBindings::ePuffsOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL);
  m_bindings.addBinding(shaderio::PuffsBindings::ePuffsDepth, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
  m_bindings.addBinding(shaderio::PuffsBindings::ePuffsTlas, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL);
  NVVK_CHECK(m_bindings.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_setLayout));
  NVVK_DBG_NAME(m_setLayout);

  // set 0 the scene's, set 1 the pass's own
  const std::array<VkDescriptorSetLayout, 2> sets{resources.descriptorSetLayout[0], m_setLayout};
  const VkPushConstantRange                  push{.stageFlags = VK_SHADER_STAGE_ALL, .size = sizeof(shaderio::PuffsPush)};
  const VkPipelineLayoutCreateInfo           layoutInfo{
                .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount         = uint32_t(sets.size()),
                .pSetLayouts            = sets.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges    = &push,
  };
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);

  const auto compute = [&](const uint32_t* code, size_t bytes, const char* entry, VkPipeline& pipeline) {
    const VkShaderModuleCreateInfo    shaderInfo{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
    const VkComputePipelineCreateInfo pipelineInfo{
        .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &shaderInfo, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = entry},
        .layout = m_pipelineLayout,
    };
    NVVK_CHECK(vkCreateComputePipelines(m_device, nullptr, 1, &pipelineInfo, nullptr, &pipeline));
    NVVK_DBG_NAME(pipeline);
  };
  compute(puffs_slang, puffs_slang_sizeInBytes, "puffsLight", m_lightPipeline);
  compute(puffs_slang, puffs_slang_sizeInBytes, "puffsCopy", m_copyPipeline);

  VkShaderCreateInfoEXT shaderInfo{
      .sType                  = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage                  = VK_SHADER_STAGE_VERTEX_BIT,
      .nextStage              = VK_SHADER_STAGE_FRAGMENT_BIT,
      .codeType               = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize               = puffs_slang_sizeInBytes,
      .pCode                  = puffs_slang,
      .pName                  = "puffsVertex",
      .setLayoutCount         = uint32_t(sets.size()),
      .pSetLayouts            = sets.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &push,
  };
  NVVK_CHECK(vkCreateShadersEXT(m_device, 1, &shaderInfo, nullptr, &m_vertexShader));
  NVVK_DBG_NAME(m_vertexShader);
  shaderInfo.stage     = VK_SHADER_STAGE_FRAGMENT_BIT;
  shaderInfo.nextStage = 0;
  shaderInfo.pName     = "puffsFragment";
  NVVK_CHECK(vkCreateShadersEXT(m_device, 1, &shaderInfo, nullptr, &m_fragmentShader));
  NVVK_DBG_NAME(m_fragmentShader);

  // over the image, premultiplied: a puff's light over what it covers
  m_drawState.inputAssemblyState.topology                = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  m_drawState.rasterizationState.cullMode                = VK_CULL_MODE_NONE;
  m_drawState.depthStencilState.depthTestEnable          = VK_FALSE;
  m_drawState.depthStencilState.depthWriteEnable         = VK_FALSE;
  m_drawState.colorBlendEnables[0]                       = VK_TRUE;
  m_drawState.colorBlendEquations[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
  m_drawState.colorBlendEquations[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  m_drawState.colorBlendEquations[0].colorBlendOp        = VK_BLEND_OP_ADD;
  m_drawState.colorBlendEquations[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
  m_drawState.colorBlendEquations[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  m_drawState.colorBlendEquations[0].alphaBlendOp        = VK_BLEND_OP_ADD;
}

void Puffs::deinit()
{
  vkDestroyPipeline(m_device, m_lightPipeline, nullptr);
  vkDestroyPipeline(m_device, m_copyPipeline, nullptr);
  vkDestroyShaderEXT(m_device, m_vertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_fragmentShader, nullptr);
  vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
  vkDestroyDescriptorSetLayout(m_device, m_setLayout, nullptr);
  m_bindings.clear();
  m_lightPipeline = m_copyPipeline = VK_NULL_HANDLE;
  m_vertexShader = m_fragmentShader = VK_NULL_HANDLE;
  m_pipelineLayout                  = VK_NULL_HANDLE;
  m_setLayout                       = VK_NULL_HANDLE;
  for(nvvk::Buffer& b : m_frames)
    if(b.buffer != VK_NULL_HANDLE)
      m_alloc->destroyBuffer(b);
  m_frames.clear();
  if(m_lights.buffer != VK_NULL_HANDLE)
    m_alloc->destroyBuffer(m_lights);
  m_lights = {};
  if(m_size.width != 0)
    m_appMemoryTracker->untrack(kMemoryCategory, m_out, 1);
  m_out.deinit();
  m_size = {};
}

void Puffs::onResize(VkCommandBuffer cmd, VkExtent2D size)
{
  if(m_size.width == 0 || (size.width == m_size.width && size.height == m_size.height))
    return;
  m_appMemoryTracker->untrack(kMemoryCategory, m_out, 1);
  NVVK_CHECK(m_out.update(cmd, size));
  m_appMemoryTracker->track(kMemoryCategory, m_out, 1);
  m_size = size;
}

VkDescriptorImageInfo Puffs::cmdApply(VkCommandBuffer cmd, Resources& resources, const VkDescriptorImageInfo& input, VkExtent2D size, const View& view)
{
  const VkAccelerationStructureKHR tlas = resources.gpuView().tlas();
  if(m_puffs.empty() || tlas == VK_NULL_HANDLE || size.width == 0 || size.height == 0 || view.depthExtent.width == 0)
    return input;
  NVVK_DBG_SCOPE(cmd);
  if(m_size.width == 0)
  {
    NVVK_CHECK(m_out.update(cmd, size));
    m_appMemoryTracker->track(kMemoryCategory, m_out, 1);
    m_size = size;
  }
  else
    onResize(cmd, size);

  const size_t ring = std::max<size_t>(1, m_app ? m_app->getFrameCycleSize() : 3);
  if(m_frames.size() < ring)
    m_frames.resize(ring);
  nvvk::Buffer& frame = m_frames[m_app ? size_t(m_app->getFrameCycleIndex()) % m_frames.size() : 0];
  if(frame.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(frame, kFrameBytes, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_TO_GPU,
                                     VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT));
    NVVK_DBG_NAME(frame.buffer);
  }
  if(m_lights.buffer == VK_NULL_HANDLE)
  {
    NVVK_CHECK(m_alloc->createBuffer(m_lights, PUFFS_MOST * sizeof(shaderio::PuffLight), VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT));
    NVVK_DBG_NAME(m_lights.buffer);
  }
  if(frame.mapping == nullptr)
    return input;

  // the farthest first
  const size_t count = m_puffs.size();
  m_far.resize(count);
  m_order.resize(count);
  for(size_t i = 0; i < count; i++)
    m_far[i] = -(view.view * glm::vec4(m_puffs[i].at, 1.0f)).z;
  std::iota(m_order.begin(), m_order.end(), 0u);
  std::sort(m_order.begin(), m_order.end(), [&](uint32_t a, uint32_t b) { return m_far[a] > m_far[b]; });

  const glm::mat4      toWorld = glm::inverse(view.view);
  shaderio::PuffsFrame pf{};
  pf.viewProj  = view.proj * view.view;
  pf.eye       = glm::vec3(toWorld[3]);
  pf.scale     = view.scale;
  pf.right     = glm::normalize(glm::vec3(toWorld[0]));
  pf.up        = glm::normalize(glm::vec3(toWorld[1]));
  pf.focal     = std::abs(view.proj[1][1]) * 0.5f * float(size.height);
  // z = (P22 (-d) + P32) / d
  pf.depthA    = view.proj[2][2];
  pf.depthB    = view.proj[3][2];
  pf.viewport  = {float(size.width), float(size.height)};
  pf.depthSize = {float(view.depthExtent.width), float(view.depthExtent.height)};
  pf.jitter    = view.jitter * pf.depthSize / glm::max(view.jitterExtent, glm::vec2(1.0f));
  pf.count     = int(count);
  pf.frameInfo = reinterpret_cast<shaderio::SceneFrameInfo*>(resources.bFrameInfo.address);
  pf.gltfScene = reinterpret_cast<shaderio::GltfScene*>(resources.gpuView().sceneDesc());
  pf.probes    = view.probes;
  pf.lights    = reinterpret_cast<shaderio::PuffLight*>(m_lights.address);
  pf.puffs     = reinterpret_cast<shaderio::Puff*>(frame.address + kPuffsOffset);
  std::memcpy(frame.mapping, &pf, sizeof(pf));
  shaderio::Puff* const to = reinterpret_cast<shaderio::Puff*>(reinterpret_cast<char*>(frame.mapping) + kPuffsOffset);
  for(size_t i = 0; i < count; i++)
    std::memcpy(to + i, &m_puffs[m_order[i]], sizeof(shaderio::Puff));

  const shaderio::PuffsPush push{.frame     = reinterpret_cast<shaderio::PuffsFrame*>(frame.address),
                                 .frameInfo = pf.frameInfo,
                                 .gltfScene = pf.gltfScene,
                                 .size      = {int(size.width), int(size.height)}};
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                             | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

  VkDescriptorImageInfo in = input;
  in.sampler               = resources.linearSampler;
  const VkDescriptorImageInfo depth{.sampler     = resources.linearSampler,
                                    .imageView   = resources.gBuffers.getDepthImageView(),
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  nvvk::WriteSetContainer writes;
  writes.append(m_bindings.getWriteSet(shaderio::PuffsBindings::ePuffsIn), in);
  writes.append(m_bindings.getWriteSet(shaderio::PuffsBindings::ePuffsOut), m_out.getColorStorageImageInfo(0));
  writes.append(m_bindings.getWriteSet(shaderio::PuffsBindings::ePuffsDepth), depth);
  writes.append(m_bindings.getWriteSet(shaderio::PuffsBindings::ePuffsTlas), tlas);
  const auto bind = [&](VkPipelineBindPoint point) {
    vkCmdBindDescriptorSets(cmd, point, m_pipelineLayout, 0, 1, &resources.descriptorSet, 0, nullptr);
    vkCmdPushDescriptorSetKHR(cmd, point, m_pipelineLayout, 1, uint32_t(writes.size()), writes.data());
  };
  bind(VK_PIPELINE_BIND_POINT_COMPUTE);
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_lightPipeline);
  vkCmdDispatch(cmd, (uint32_t(count) + PUFFS_LIGHT_GROUP - 1) / PUFFS_LIGHT_GROUP, 1, 1);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_copyPipeline);
  const VkExtent2D groups = nvvk::getGroupCounts(size, VkExtent2D{PUFFS_WORKGROUP_SIZE, PUFFS_WORKGROUP_SIZE});
  vkCmdDispatch(cmd, groups.width, groups.height, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

  const VkRenderingAttachmentInfo color{.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                        .imageView   = m_out.getColorAttachmentView(0),
                                        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD,
                                        .storeOp     = VK_ATTACHMENT_STORE_OP_STORE};
  const VkRenderingInfo           rendering{.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                            .renderArea           = {{0, 0}, size},
                                            .layerCount           = 1,
                                            .colorAttachmentCount = 1,
                                            .pColorAttachments    = &color};
  vkCmdBeginRendering(cmd, &rendering);
  const VkViewport viewport{0.0f, 0.0f, float(size.width), float(size.height), 0.0f, 1.0f};
  vkCmdSetViewportWithCount(cmd, 1, &viewport);
  const VkRect2D scissor{{0, 0}, size};
  vkCmdSetScissorWithCount(cmd, 1, &scissor);
  m_drawState.cmdApplyAllStates(cmd);
  m_drawState.cmdApplyDynamicState(cmd, VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE);
  nvvk::GraphicsPipelineState::cmdBindShaders(cmd, {.vertex = m_vertexShader, .fragment = m_fragmentShader});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  bind(VK_PIPELINE_BIND_POINT_GRAPHICS);
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(push), &push);
  vkCmdDraw(cmd, 6, uint32_t(count), 0, 0);
  vkCmdEndRendering(cmd);

  // Read by the lens, bloom, local exposure, the tone mapper and the HDR output
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
  VkDescriptorImageInfo out = m_out.getColorStorageImageInfo(0);
  out.sampler               = resources.linearSampler;
  return out;
}
