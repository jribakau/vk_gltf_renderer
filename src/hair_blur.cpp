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

// HairBlur: the rasterizer's hair softened after DLSS (see hair_blur.hpp).

#include "hair_blur.hpp"

#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>

#include "_autogen/hair_blur.slang.h"

static constexpr const char* kMemoryCategory = "Hair blur";
static constexpr VkFormat    kFormat         = VK_FORMAT_R16G16B16A16_SFLOAT;

void HairBlur::init(Resources& resources)
{
  m_device           = resources.allocator.getDevice();
  m_alloc            = &resources.allocator;
  m_appMemoryTracker = &resources.appMemoryTracker;

  // Set up with nothing allocated: the first frame with hair in it allocates
  NVVK_CHECK(m_out.init({.device = m_device, .alloc = m_alloc, .colorFormats = {kFormat}, .debugName = "Hair blur out"}));

  m_bindings.addBinding(shaderio::HairBlurBindings::eHairBlurIn, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  m_bindings.addBinding(shaderio::HairBlurBindings::eHairBlurMask, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  m_bindings.addBinding(shaderio::HairBlurBindings::eHairBlurOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  NVVK_CHECK(m_bindings.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_descriptorSetLayout));
  NVVK_DBG_NAME(m_descriptorSetLayout);

  const VkPushConstantRange pushConstant{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = sizeof(shaderio::HairBlurPushConstant)};
  const VkPipelineLayoutCreateInfo layoutInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount         = 1,
      .pSetLayouts            = &m_descriptorSetLayout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_pipelineLayout));
  NVVK_DBG_NAME(m_pipelineLayout);

  const VkShaderModuleCreateInfo shaderInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = hair_blur_slang_sizeInBytes,
      .pCode    = hair_blur_slang,
  };
  const VkComputePipelineCreateInfo pipelineInfo{
      .sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage  = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                 .pNext = &shaderInfo,
                 .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                 .pName = "hairBlur"},
      .layout = m_pipelineLayout,
  };
  NVVK_CHECK(vkCreateComputePipelines(m_device, nullptr, 1, &pipelineInfo, nullptr, &m_pipeline));
  NVVK_DBG_NAME(m_pipeline);
}

void HairBlur::deinit(Resources& /*resources*/)
{
  vkDestroyPipeline(m_device, m_pipeline, nullptr);
  vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
  vkDestroyDescriptorSetLayout(m_device, m_descriptorSetLayout, nullptr);
  m_bindings.clear();
  m_pipeline            = {};
  m_pipelineLayout      = {};
  m_descriptorSetLayout = {};

  if(m_appMemoryTracker && m_size.width != 0 && m_size.height != 0)
    m_appMemoryTracker->untrack(kMemoryCategory, m_out, 1);
  m_out.deinit();
  m_size = {};
}

void HairBlur::registerParameters(SettingsRegistry* settings)
{
  settings->add({"rasterHairBlur", "Rasterizer: hair softened by less than a pixel after DLSS (0 = not at all)"}, &m_amount, Persist::eNo, 0.0f, 1.0f);
}

void HairBlur::onResize(VkCommandBuffer cmd, VkExtent2D size)
{
  if(m_size.width != 0 && m_size.height != 0)  // (never allocated: the first frame with hair does)
    ensureTarget(cmd, size);
}

// Allocates the output for `size` (nothing in flight uses it: the first frame with hair, or a resize with the
// device idle)
void HairBlur::ensureTarget(VkCommandBuffer cmd, VkExtent2D size)
{
  if(size.width == m_size.width && size.height == m_size.height)
    return;
  if(m_appMemoryTracker && m_size.width != 0 && m_size.height != 0)
    m_appMemoryTracker->untrack(kMemoryCategory, m_out, 1);
  NVVK_CHECK(m_out.update(cmd, size));
  m_size = size;
  if(m_appMemoryTracker)
    m_appMemoryTracker->track(kMemoryCategory, m_out, 1);
}

VkDescriptorImageInfo HairBlur::cmdApply(VkCommandBuffer cmd, Resources& resources, const VkDescriptorImageInfo& input,
                                         VkExtent2D size, VkImageView mask, VkExtent2D maskSize, float exposure)
{
  if(!active() || mask == VK_NULL_HANDLE || size.width == 0 || size.height == 0)
    return input;
  NVVK_DBG_SCOPE(cmd);
  ensureTarget(cmd, size);

  // DLSS wrote the input, the prepass the mask, and the previous frame's tone mapper may still read the output
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

  VkDescriptorImageInfo image = input;
  image.sampler               = resources.linearSampler;  // (read by the pixel)
  const VkDescriptorImageInfo hair{.imageView = mask, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
  nvvk::WriteSetContainer     writes;
  writes.append(m_bindings.getWriteSet(shaderio::HairBlurBindings::eHairBlurIn), image);
  writes.append(m_bindings.getWriteSet(shaderio::HairBlurBindings::eHairBlurMask), hair);
  writes.append(m_bindings.getWriteSet(shaderio::HairBlurBindings::eHairBlurOut), m_out.getColorStorageImageInfo(0));
  vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, uint32_t(writes.size()), writes.data());
  const shaderio::HairBlurPushConstant push{.outSize  = {int(size.width), int(size.height)},
                                            .maskSize = {int(maskSize.width), int(maskSize.height)},
                                            .amount   = m_amount,
                                            .exposure = exposure};
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
  vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  const VkExtent2D groups = nvvk::getGroupCounts(size, VkExtent2D{HAIR_BLUR_WORKGROUP_SIZE, HAIR_BLUR_WORKGROUP_SIZE});
  vkCmdDispatch(cmd, groups.width, groups.height, 1);
  // Read by the rain, the lens, bloom, local exposure, the tone mapper and the HDR output
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);

  VkDescriptorImageInfo out = m_out.getColorStorageImageInfo(0);
  out.sampler               = resources.linearSampler;  // as the tone mapper reads its input
  return out;
}
