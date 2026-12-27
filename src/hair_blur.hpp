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

#include <nvvk/descriptors.hpp>
#include <nvvk/render_target.hpp>

#include "resources.hpp"
#include "settings_registry.hpp"
#include "shaders/hair_blur_io.h.slang"

//-------------------------------------------------------------------------------------------------------
// HairBlur
//
// The rasterizer's hair softened by less than a pixel, after DLSS (shaders/hair_blur.slang). A strand is
// thinner than a pixel, so DLSS makes it out of what shows of it over many frames
// (SceneFrameInfo::rasterHairWidth), a little harder than hair is. `rasterHairBlur` is how much; 0, the
// image goes on as it is and nothing is allocated.
//
//   blur.cmdApply(cmd, resources, input, size, mask, maskSize, exposure)  // in runTonemapPass, first
//
// `mask` is Rasterizer::hairMask: without one (the path tracer, a frame with no prepass) it isn't called.
//-------------------------------------------------------------------------------------------------------
class HairBlur
{
public:
  void init(Resources& resources);
  void deinit(Resources& resources);
  void registerParameters(SettingsRegistry* settings);
  // The device is idle: an allocated image follows the new size
  void onResize(VkCommandBuffer cmd, VkExtent2D size);

  bool active() const { return m_amount > 0.0f; }

  // `input` with its hair softened; `input` itself when off
  VkDescriptorImageInfo cmdApply(VkCommandBuffer cmd, Resources& resources, const VkDescriptorImageInfo& input,
                                 VkExtent2D size, VkImageView mask, VkExtent2D maskSize, float exposure);

  // GPU memory a pixel of the frame costs while on: the output
  static constexpr uint32_t kBytesPerPixel = 8;

private:
  void ensureTarget(VkCommandBuffer cmd, VkExtent2D size);

  float m_amount = 0.5f;

  VkDevice                    m_device           = VK_NULL_HANDLE;
  nvvk::ResourceAllocator*    m_alloc            = nullptr;
  nvvkgltf::GpuMemoryTracker* m_appMemoryTracker = nullptr;
  VkExtent2D                  m_size{};  // the image's, 0 when nothing is allocated
  nvvk::RenderTarget          m_out;     // the image's size

  nvvk::DescriptorBindings m_bindings;
  VkDescriptorSetLayout    m_descriptorSetLayout{};
  VkPipelineLayout         m_pipelineLayout{};
  VkPipeline               m_pipeline{};
};
