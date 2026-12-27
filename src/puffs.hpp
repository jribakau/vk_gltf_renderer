/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <vector>

#include <glm/glm.hpp>
#include <nvvk/descriptors.hpp>
#include <nvvk/graphics_pipeline.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvvk/render_target.hpp>
#include <nvvk/resource_allocator.hpp>

#include "resources.hpp"
#include "shaders/puffs_io.h.slang"

//-------------------------------------------------------------------------------------------------------
// Puffs
//
// What is small or soft in the air (shaders/puffs.slang): smoke, dust, chips, sparks, snow. The host
// says each frame where all of it is; nothing here moves by itself.
//
//   renderer.puffs().show(list);  // each frame, an empty one when there is none
//
// Drawn after DLSS and the denoisers, as the rain is, so that nothing leaves a trail; before the lens
// and the bloom, so sparks glow. Without any, it costs nothing. The light on each is worked out once,
// with a shadow ray to every lamp that reaches it; what costs is how much of the picture they cover.
//-------------------------------------------------------------------------------------------------------
class Puffs
{
public:
  struct View
  {
    glm::mat4  view{1.0f};
    glm::mat4  proj{1.0f};
    VkExtent2D depthExtent{};      // the part of the depth image that was written
    glm::vec2  jitter{0.0f};       // of what was drawn, in the pixels it was drawn at
    glm::vec2  jitterExtent{1.0f};  // how many of those there are
    float      scale  = 1.0f;      // the image's light over the scene's
    uint32_t*  probes = nullptr;   // GiProbes::table, null without
  };

  void init(Resources& resources);
  void deinit();
  void onResize(VkCommandBuffer cmd, VkExtent2D size);

  void     show(const std::vector<shaderio::Puff>& puffs);  // PUFFS_MOST of them at most
  bool     active() const { return !m_puffs.empty(); }
  uint64_t version() const { return m_version; }

  // The tone mapper's input with the puffs over it; `input` itself without any
  VkDescriptorImageInfo cmdApply(VkCommandBuffer cmd, Resources& resources, const VkDescriptorImageInfo& input, VkExtent2D size, const View& view);

private:
  void createPipelines(Resources& resources);

  std::vector<shaderio::Puff> m_puffs;
  std::vector<float>          m_far;    // how far each is, and their order by that
  std::vector<uint32_t>       m_order;
  uint64_t                    m_version = 0;

  VkDevice                    m_device           = VK_NULL_HANDLE;
  nvvk::ResourceAllocator*    m_alloc            = nullptr;
  nvvkgltf::GpuMemoryTracker* m_appMemoryTracker = nullptr;
  nvapp::Application*         m_app              = nullptr;
  VkExtent2D                  m_size{};  // none until there is something to draw
  nvvk::RenderTarget          m_out;

  std::vector<nvvk::Buffer> m_frames;  // the frame's PuffsFrame and its puffs, one a frame in flight (host-written)
  nvvk::Buffer              m_lights;

  nvvk::DescriptorBindings    m_bindings;
  VkDescriptorSetLayout       m_setLayout{};
  VkPipelineLayout            m_pipelineLayout{};
  VkPipeline                  m_lightPipeline{};
  VkPipeline                  m_copyPipeline{};
  VkShaderEXT                 m_vertexShader   = VK_NULL_HANDLE;
  VkShaderEXT                 m_fragmentShader = VK_NULL_HANDLE;
  nvvk::GraphicsPipelineState m_drawState;
};
