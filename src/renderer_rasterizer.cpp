/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

//////////////////////////////////////////////////////////////////////////
/*
    GLTF Rasterizer Implementation

    This rasterizer provides a traditional forward rendering pipeline for GLTF scenes
    with the following key features:

    - Forward rendering with PBR (Physically Based Rendering) material support
    - Environment mapping with HDR and procedural sky options
    - Support for transparent and double-sided materials
    - Wireframe rendering mode for debugging
    - Dynamic state management for flexible pipeline configuration
    - Efficient vertex and index buffer handling
    - Support for material variants and animations
    - Integration with the main renderer's G-Buffer system

    The implementation uses Vulkan's modern dynamic state features for efficient
    pipeline state management and supports both solid and transparent rendering
    modes with proper depth sorting and blending.
*/
//////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cmath>

#include <nvapp/elem_dbgprintf.hpp>
#include <nvutils/camera_manipulator.hpp>
#include <nvutils/parameter_registry.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/commands.hpp>
#include <nvvk/mipmaps.hpp>
#include <nvvk/descriptors.hpp>

#include <nvshaders_host/pbr_sheen_lut.hpp>

#include "renderer_rasterizer.hpp"
#include "renderer.hpp"  // isBakedEnvironment

#include "scene_shader_macros.hpp"

// Pre-compiled shaders
#include "_autogen/gltf_raster.slang.h"
#include "_autogen/curve_raster.slang.h"
#include <nvvk/compute_pipeline.hpp>

#include "_autogen/sky_background.slang.h"
#include "_autogen/raster_occlusion.slang.h"
#include "_autogen/hdr_charlie_brdf_lut.slang.h"

#include "nvvk/default_structs.hpp"

#if defined(USE_DLSS)
#include "dlss.hpp"
#endif

static constexpr const char* kMemoryShadow    = "Shadow map";
static constexpr const char* kMemoryOcclusion = "Raster rays";
static constexpr const char* kMemoryGlass     = "Behind glass";


//--------------------------------------------------------------------------------------------------
// Constructor: eagerly creates the DLSS-SR helper so that registerParameters() and
// setSettingsHandler() (both called BEFORE onAttach by GltfRenderer) can register the
// DLSS settings. The helper holds no Vulkan resources yet at this point; init() happens
// later in onAttach() once we have a valid device.
Rasterizer::Rasterizer()
{
#if defined(USE_DLSS)
  m_dlss = std::make_unique<Dlss>(Dlss::Kind::SR);
#endif
}

// Destructor in the cpp so the unique_ptr<Dlss> destructor sees the full type (dlss.hpp is
// included above). Keeps dlss.hpp out of the rasterizer header.
Rasterizer::~Rasterizer() = default;


//--------------------------------------------------------------------------------------------------
// Initialize the rasterizer with required resources and profiler
// This sets up the device, allocator, and initializes the sky physical model
void Rasterizer::onAttach(Resources& resources, nvvk::ProfilerGpuTimer* profiler)
{
  ::BaseRenderer::onAttach(resources, profiler);
  m_device      = resources.allocator.getDevice();
  m_commandPool = resources.commandPool;
  initSkyBackground(resources);
  initShadowResources(resources);   // before the shaders: their layouts include its set
  initOcclusion(resources);
  m_lightClusters.init(resources);
  m_pushConst.lightClusters = m_lightClusters.table();
  m_giProbes.init(resources);
  compileShader(resources, false);  // Compile the shader
  createOpaqueColorImage(resources);
  createSheenLut(resources);

#if defined(USE_DLSS)
  m_dlss->init(resources);
#endif
  // Motion-vector G-buffer is allocated on first onResize where we know the actual viewport size.
}

//--------------------------------------------------------------------------------------------------
// Register command line (CLI) parameters for the Rasterizer
void Rasterizer::registerParameters(SettingsRegistry* settings)
{
  // Rasterizer-specific command line parameters.
  //
  // A change to rasterUseRecordedCmd or the DLSS-SR parameters invalidates the recording, so it goes
  // through a callback: we set a dirty flag here
  // and consume it at the top of onRender(), where a valid Resources& is available to schedule
  // the deferred free. Without this, onRender() would replay a stale secondary command buffer
  // (baked viewport / pipelines / draw order) when m_useRecordedCmd is on and twoPass is false.
  //
  // NOTE: ImGui.ini restore does not fire
  // ParameterBase::callbackSuccess -- it writes storage directly (see settings_registry.hpp).
  // Any invalidation that must also cover those needs a shadow-state check in onRender(): see
  // m_lastWireframe, and m_recordedSceneExtent for the DLSS-driven extent change.
  const auto invalidateRecordedCmd = [this]() { m_recordedSceneCmdDirty = true; };
  settings->add({.name            = "rasterShadowRays",
                 .help            = "Rasterizer: rays per light for the traced shadows of the lights the shadow map does not cover (0: none)",
                 .callbackSuccess = [invalidateRecordedCmd](const nvutils::ParameterBase* const) { invalidateRecordedCmd(); }},
                &m_rtShadowRays, Persist::eNo, 0, 16);
  settings->add({.name            = "rasterAoRays",
                 .help            = "Rasterizer: rays per pixel for the traced ambient occlusion of the environment light (0: none)",
                 .callbackSuccess = [invalidateRecordedCmd](const nvutils::ParameterBase* const) { invalidateRecordedCmd(); }},
                &m_aoRays, Persist::eNo, 0, 16);
  settings->add({.name            = "rasterBounceRays",
                 .help            = "Rasterizer: rays per texel that gather the light bounced off the surfaces about (0: none, "
                                    "and what the probes hold lights every pixel)",
                 .callbackSuccess = [invalidateRecordedCmd](const nvutils::ParameterBase* const) { invalidateRecordedCmd(); }},
                &m_bounceRays, Persist::eNo, 0, 16);
  settings->add({.name            = "rasterHistory",
                 .help            = "Rasterizer: the most frames the traced shadows, occlusion and bounced light are averaged over",
                 .callbackSuccess = [invalidateRecordedCmd](const nvutils::ParameterBase* const) { invalidateRecordedCmd(); }},
                &m_occHistoryFrames, Persist::eNo, 1, 255);
  settings->add({.name = "rasterGlow",
                 .help = "Rasterizer: signs, screens and whatever else emits light the scene as lamps do, with shadows (off: "
                         "through the probes alone)"},
                &m_glow, Persist::eNo);
  settings->add({.name = "rasterPeople",
                 .help = "Rasterizer: skin, eyes and hair [Plain:0, By what they are made of:1, With rays for the shadows on "
                         "them, and for the sun's near the eye:2]"},
                &m_people, Persist::eNo, 0, 2);
#ifndef USE_SOFTWARE_VULKAN
  m_groomBudget = -1;  // Software Vulkan keeps the zero-initialized ribbon path.
  settings->add({.name = "rasterGroom", .help = "Follower groom strands (-1 by projected size, 0 ribbons, positive fixed cap)"},
                &m_groomBudget, Persist::eNo, -1, 1000000);
  settings->add({.name = "rasterGroomSteps", .help = "Smooth groom segments per simulated segment"},
                &m_groomSteps, Persist::eNo, 1, 4);
  settings->add({.name = "rasterStrands", .help = "Rasterize a simulated follower groom as curves with four visibility samples"},
                &m_rasterStrands, Persist::eNo);
#endif
  settings->add({.name = "rasterHairWidth",
                 .help = "Rasterizer: the least width a strand of hair is drawn at with DLSS, in pixels: as thin as it is it "
                         "breaks up into dots (0 = as thin as it is)"},
                &m_hairWidth, Persist::eNo, 0.0F, 4.0F);
  settings->add({.name = "rasterStandIns",
                 .help = "Rasterizer: rays and shadows meet a few wide strands in place of all of a head of hair (off: every strand, "
                         "which costs several times as much as it moves)"},
                &m_standIns, Persist::eNo);
  m_giProbes.registerParameters(settings);
  settings->add(
      {.name            = "rasterUseRecordedCmd",
       .help            = "Rasterizer: Use recorded command buffers",
       .callbackSuccess = [invalidateRecordedCmd](const nvutils::ParameterBase* const) { invalidateRecordedCmd(); }},
      &m_useRecordedCmd, Persist::eYes);
#if defined(USE_DLSS)
  m_dlss->registerParameters(settings, invalidateRecordedCmd);
#endif
}


//--------------------------------------------------------------------------------------------------
float Rasterizer::hairWidth() const
{
#if defined(USE_DLSS)
  return m_dlss->isActive() ? m_hairWidth : 0.0F;
#else
  return 0.0F;
#endif
}

//--------------------------------------------------------------------------------------------------
// Clean up rasterizer resources
// Destroys pipeline layout and shaders, and deinitializes the sky physical model
//--------------------------------------------------------------------------------------------------
// Compute pipeline for the authored-sky background.
//
// One storage-image binding plus a push constant holding the frame-info pointer and the
// screen-to-world transform. The sky parameters themselves are read from SceneFrameInfo, which is
// what lets this pass and the path tracer's per-ray background share one evaluator and one set of
// numbers -- see shaders/sky_background.h.slang.
//
void Rasterizer::initSkyBackground(Resources& resources)
{
  VkDevice device = resources.allocator.getDevice();

  const VkPushConstantRange pushConstant{
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(shaderio::SkyBackgroundPushConstant)};

  m_skyBackgroundBindings.addBinding(shaderio::SkyBackgroundBindings::eSkyBackgroundOutImage,
                                     VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  NVVK_CHECK(m_skyBackgroundBindings.createDescriptorSetLayout(device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                                               &m_skyBackgroundDescLayout));
  NVVK_DBG_NAME(m_skyBackgroundDescLayout);

  const VkPipelineLayoutCreateInfo plCreateInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount         = 1,
      .pSetLayouts            = &m_skyBackgroundDescLayout,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstant,
  };
  NVVK_CHECK(vkCreatePipelineLayout(device, &plCreateInfo, nullptr, &m_skyBackgroundLayout));
  NVVK_DBG_NAME(m_skyBackgroundLayout);

  VkShaderModuleCreateInfo    shaderInfo{.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                         .codeSize = uint32_t(sky_background_slang_sizeInBytes),
                                         .pCode    = sky_background_slang};
  VkComputePipelineCreateInfo compInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  compInfo.stage       = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  compInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  compInfo.stage.pName = "main";
  compInfo.stage.pNext = &shaderInfo;
  compInfo.layout      = m_skyBackgroundLayout;
  NVVK_CHECK(vkCreateComputePipelines(device, nullptr, 1, &compInfo, nullptr, &m_skyBackgroundPipeline));
  NVVK_DBG_NAME(m_skyBackgroundPipeline);
}

//--------------------------------------------------------------------------------------------------
//
void Rasterizer::deinitSkyBackground(Resources& resources)
{
  VkDevice device = resources.allocator.getDevice();
  vkDestroyPipeline(device, m_skyBackgroundPipeline, nullptr);
  vkDestroyPipelineLayout(device, m_skyBackgroundLayout, nullptr);
  vkDestroyDescriptorSetLayout(device, m_skyBackgroundDescLayout, nullptr);
  m_skyBackgroundBindings.clear();
  m_skyBackgroundPipeline   = {};
  m_skyBackgroundLayout     = {};
  m_skyBackgroundDescLayout = {};
}

//--------------------------------------------------------------------------------------------------
// Fill the colour target with the visible sky before geometry is drawn, or -- in
// eSkyBackgroundSunDisk mode -- add the solar disk to a backdrop the dome has already written.
//
void Rasterizer::drawSkyBackground(VkCommandBuffer             cmd,
                                   shaderio::SkyBackgroundMode mode,
                                   Resources&                  resources,
                                   const VkExtent2D&           size,
                                   VkImageView                 colorView,
                                   const glm::mat4&            viewMatrix,
                                   const glm::mat4&            projMatrix)
{
  const VkDescriptorImageInfo outImage{.imageView = colorView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};

  nvvk::WriteSetContainer writeContainer;
  writeContainer.append(m_skyBackgroundBindings.getWriteSet(shaderio::SkyBackgroundBindings::eSkyBackgroundOutImage), outImage);
  vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyBackgroundLayout, 0,
                            uint32_t(writeContainer.size()), writeContainer.data());

  // The pass builds its own camera ray from the frame info, with the same function the path
  // tracer uses, so there is no screen-to-world matrix to pass or to get wrong.
  shaderio::SkyBackgroundPushConstant push{};
  push.frameInfo = reinterpret_cast<shaderio::SceneFrameInfo*>(resources.bFrameInfo.address);
  push.mode      = mode;

  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyBackgroundPipeline);
  vkCmdPushConstants(cmd, m_skyBackgroundLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);

  // WORKGROUP_SIZE comes from shaderio.h, the same define the shader uses -- the dispatch and the
  // [numthreads] declaration must not be able to disagree.
  const VkExtent2D groups = nvvk::getGroupCounts(size, WORKGROUP_SIZE);
  vkCmdDispatch(cmd, groups.width, groups.height, 1);
}

void Rasterizer::onDetach(Resources& resources)
{
#if defined(USE_DLSS)
  // Keep m_dlss alive past onDetach: SettingsHandler stored a raw pointer to its qualityMode
  // for .ini persistence at app shutdown. The unique_ptr will release it via Rasterizer's dtor.
  m_dlss->deinit(resources);
#endif
  destroySheenLut(resources);
  destroyOpaqueColorImage(resources);
  vkDestroyPipeline(m_device, m_curveRaster, nullptr);
  vkDestroyPipelineLayout(m_device, m_curveLayout, nullptr);
  vkDestroyDescriptorSetLayout(m_device, m_curveSet, nullptr);
  m_curveBindings.clear();
  if(m_curveSamples.buffer)
  {
    resources.appMemoryTracker.untrack("Hair visibility", m_curveSamples.allocation);
    resources.allocator.destroyBuffer(m_curveSamples);
  }
  vkDestroyPipelineLayout(m_device, m_graphicPipelineLayout, nullptr);
  vkDestroyShaderEXT(m_device, m_vertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_fragmentShader, nullptr);
  vkDestroyShaderEXT(m_device, m_wireframeShader, nullptr);
  vkDestroyShaderEXT(m_device, m_shadowVertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_shadowFragmentShader, nullptr);
  vkDestroyShaderEXT(m_device, m_groundVertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_groundFragmentShader, nullptr);
#if defined(USE_DLSS)
  vkDestroyShaderEXT(m_device, m_farVertexShader, nullptr);
  vkDestroyShaderEXT(m_device, m_farFragmentShader, nullptr);
#endif
  vkDestroyShaderEXT(m_device, m_prepassFragmentShader, nullptr);
  vkDestroyShaderEXT(m_device, m_curveDepth, nullptr);
  vkDestroyShaderEXT(m_device, m_curveColor, nullptr);
  vkDestroyShaderEXT(m_device, m_groomVertex, nullptr);
  vkDestroyShaderEXT(m_device, m_groomFragment, nullptr);

  m_giProbes.deinit(resources);
  m_lightClusters.deinit(resources);
  deinitOcclusion(resources);
  deinitShadowResources(resources);
  deinitSkyBackground(resources);
}

//--------------------------------------------------------------------------------------------------
// Set 2: the shadow map, a comparison sampler for the filter and a point sampler for the blocker
// search. The map starts as a 1x1 placeholder so the set is valid before any light casts.
void Rasterizer::initShadowResources(Resources& resources)
{
  nvvk::DescriptorBindings bindings;
  bindings.addBinding(0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
  bindings.addBinding(1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
  bindings.addBinding(2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
  NVVK_CHECK(m_shadowDescPack.init(bindings, m_device, 1));
  NVVK_DBG_NAME(m_shadowDescPack.getLayout());

  // Set 3: the TLAS, a push descriptor
  m_tlasBindings.addBinding(0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
  // ...and the occlusion pass's filtered image, pushed with it
  m_tlasBindings.addBinding(1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
  NVVK_CHECK(m_tlasBindings.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_tlasLayout));
  NVVK_DBG_NAME(m_tlasLayout);

  const VkSamplerCreateInfo compareInfo{
      .sType         = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter     = VK_FILTER_LINEAR,
      .minFilter     = VK_FILTER_LINEAR,
      .mipmapMode    = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .compareEnable = VK_TRUE,
      .compareOp     = VK_COMPARE_OP_LESS_OR_EQUAL,
      .maxLod        = 0.0F,
  };
  NVVK_CHECK(resources.samplerPool.acquireSampler(m_shadowCompareSampler, compareInfo));
  const VkSamplerCreateInfo pointInfo{
      .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter    = VK_FILTER_NEAREST,
      .minFilter    = VK_FILTER_NEAREST,
      .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .maxLod       = 0.0F,
  };
  NVVK_CHECK(resources.samplerPool.acquireSampler(m_shadowPointSampler, pointInfo));

  VkCommandBuffer cmd{};
  nvvk::beginSingleTimeCommands(cmd, m_device, m_commandPool);
  createShadowMap(cmd, resources, 1);
  nvvk::endSingleTimeCommands(cmd, m_device, m_commandPool, resources.app->getQueue(0).queue);
}

void Rasterizer::deinitShadowResources(Resources& resources)
{
  if(m_shadowMap.image != VK_NULL_HANDLE)
  {
    resources.appMemoryTracker.untrack(kMemoryShadow, m_shadowMap.allocation);
    resources.allocator.destroyImage(m_shadowMap);
  }
  m_shadowMapSize = m_shadowMapAsked = 0;
  if(m_shadowCompareSampler)
    resources.samplerPool.releaseSampler(m_shadowCompareSampler);
  if(m_shadowPointSampler)
    resources.samplerPool.releaseSampler(m_shadowPointSampler);
  m_shadowCompareSampler = {};
  m_shadowPointSampler   = {};
  m_shadowDescPack.deinit();
  vkDestroyDescriptorSetLayout(m_device, m_tlasLayout, nullptr);
  m_tlasLayout   = {};
  m_tlasBindings.clear();
}

void Rasterizer::resizeShadowMap(VkCommandBuffer cmd, Resources& resources, int size)
{
  m_shadowMapAsked = size;
  // The descriptor set is rewritten, which a recording or an in-flight frame may hold.
  NVVK_CHECK(vkQueueWaitIdle(resources.app->getQueue(0).queue));
  freeRecordCommandBuffer(resources);
  createShadowMap(cmd, resources, size);
}

void Rasterizer::createShadowMap(VkCommandBuffer cmd, Resources& resources, int size)
{
  if(m_shadowMap.image != VK_NULL_HANDLE)
  {
    resources.appMemoryTracker.untrack(kMemoryShadow, m_shadowMap.allocation);
    resources.allocator.destroyImage(m_shadowMap);
  }

  const VkImageCreateInfo imageInfo{
      .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType     = VK_IMAGE_TYPE_2D,
      .format        = VK_FORMAT_D32_SFLOAT,
      .extent        = {uint32_t(size), uint32_t(size), 1},
      .mipLevels     = 1,
      .arrayLayers   = 1,
      .samples       = VK_SAMPLE_COUNT_1_BIT,
      .tiling        = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
      .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  const VkImageViewCreateInfo viewInfo{
      .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .viewType         = VK_IMAGE_VIEW_TYPE_2D,
      .format           = imageInfo.format,
      .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
  };
  // a dropdown's value doesn't end the process: what fits, as far down as a shadow is any use
  VkImageCreateInfo sized = imageInfo;
  VkResult          made  = resources.allocator.createImage(m_shadowMap, sized, viewInfo);
  while(made != VK_SUCCESS && size > 1024)
  {
    size /= 2;
    sized.extent = {uint32_t(size), uint32_t(size), 1};
    LOGW("Rasterizer: no memory for the shadow map; trying %d\n", size);
    made = resources.allocator.createImage(m_shadowMap, sized, viewInfo);
  }
  NVVK_CHECK(made);
  resources.appMemoryTracker.track(kMemoryShadow, m_shadowMap.allocation);
  NVVK_DBG_NAME(m_shadowMap.image);
  m_shadowMapSize = size;

  // Cleared to the far plane, so a light that has not drawn yet reads as unoccluded.
  nvvk::cmdImageMemoryBarrier(cmd, {m_shadowMap.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}});
  const VkClearDepthStencilValue farPlane{1.0F, 0};
  const VkImageSubresourceRange  range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
  vkCmdClearDepthStencilImage(cmd, m_shadowMap.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &farPlane, 1, &range);
  nvvk::cmdImageMemoryBarrier(cmd, {m_shadowMap.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}});

  nvvk::WriteSetContainer writes;
  writes.append(m_shadowDescPack.makeWrite(0), m_shadowMap.descriptor.imageView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  writes.append(m_shadowDescPack.makeWrite(1), VkDescriptorImageInfo{.sampler = m_shadowCompareSampler});
  writes.append(m_shadowDescPack.makeWrite(2), VkDescriptorImageInfo{.sampler = m_shadowPointSampler});
  vkUpdateDescriptorSets(m_device, writes.size(), writes.data(), 0, nullptr);
}

//--------------------------------------------------------------------------------------------------
// Handle window resize events
// Updates the renderer's state for the new viewport dimensions
void Rasterizer::onResize(VkCommandBuffer cmd, const VkExtent2D& size, Resources& resources)
{
  freeRecordCommandBuffer(resources);
  resetHdr();  // a new image may have the old one's handle

#if defined(USE_DLSS)
  // Not while the path tracer draws: they are its size over again in memory
  m_innerStale = resources.settings.renderSystem != RenderingMode::eRasterizer;
  if(m_innerStale)
    return;

  // DLSS-SR owns its internal color-input AND motion images
  m_dlss->updateSize(cmd, resources, size);

  // Wire current resources into the DLSS feature
  m_dlss->setOutputImage(resources.gBuffers.getColorImage(Resources::eImgRendered),
                         resources.gBuffers.getColorAttachmentView(Resources::eImgRendered),
                         resources.gBuffers.getColorFormat(Resources::eImgRendered));
#if defined(USE_DLSSNR)
  m_dlss->setNrImage(resources.gBuffers.getColorImage(Resources::eImgTonemapped),
                     resources.gBuffers.getColorAttachmentView(Resources::eImgTonemapped),
                     resources.gBuffers.getColorFormat(Resources::eImgTonemapped));
#endif
  // Depth is owned by the inner GBuffer now -- setResources binds it directly.
  m_dlss->setResources();
#endif
}

namespace {

// Where the rasterizer renders this frame: outer GBuffer (DLSS off / build), or the inner
// GBuffer owned by Dlss (DLSS-SR on).
struct RasterTargets
{
  VkImage     colorImage{};
  VkImageView colorView{};
  VkImage     selectionImage{};
  VkImageView selectionView{};
  VkImage     depthImage{};
  VkImageView depthView{};
  VkExtent2D  extent{};

#if defined(USE_DLSS)
  VkImage     motionImage{VK_NULL_HANDLE};
  VkImageView motionView{VK_NULL_HANDLE};
#endif
};

// Outer GBuffer route (USE_DLSS=OFF, or USE_DLSS=ON without an SR helper).
RasterTargets makeOuterTargets(Resources& resources)
{
  RasterTargets t{};
  t.colorImage     = resources.gBuffers.getColorImage(Resources::eImgRendered);
  t.colorView      = resources.gBuffers.getColorAttachmentView(Resources::eImgRendered);
  t.selectionImage = resources.gBuffers.getColorImage(Resources::eImgSelection);
  t.selectionView  = resources.gBuffers.getColorAttachmentView(Resources::eImgSelection);
  t.depthImage     = resources.gBuffers.getDepthImage();
  t.depthView      = resources.gBuffers.getDepthImageView();
  t.extent         = resources.gBuffers.getSize();
  return t;
}

#if defined(USE_DLSS)
// Inner GBuffer route (DLSS-SR alive). Inner extent shrinks per quality mode.
RasterTargets makeInnerTargets(Dlss& sr)
{
  using SrSlot = Dlss::SrSlot;
  RasterTargets t{};
  t.colorImage     = sr.getSrImage(SrSlot::eColor);
  t.colorView      = sr.getSrImageView(SrSlot::eColor);
  t.selectionImage = sr.getSrImage(SrSlot::eSelection);
  t.selectionView  = sr.getSrImageView(SrSlot::eSelection);
  t.depthImage     = sr.getSrImage(SrSlot::eDepth);
  t.depthView      = sr.getSrImageView(SrSlot::eDepth);
  t.motionImage    = sr.getSrImage(SrSlot::eMotion);
  t.motionView     = sr.getSrImageView(SrSlot::eMotion);
  t.extent         = sr.getRenderSize();
  return t;
}
#endif

}  // namespace


//--------------------------------------------------------------------------------------------------
// Main rendering function for the rasterizer
// Handles:
// 1. Environment rendering (sky or HDR)
// 2. Scene geometry rendering with proper material handling
// 3. Wireframe overlay when enabled
// 4. Proper state management for different material types
void Rasterizer::onRender(VkCommandBuffer cmd, Resources& resources)
{
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  auto timerSection = m_profiler->cmdFrameSection(cmd, "Raster");

  if(m_lastWireframe != resources.settings.wireframe)
  {
    freeRecordCommandBuffer(resources);
    m_lastWireframe = resources.settings.wireframe;
  }

  // Registry-driven changes to rasterUseRecordedCmd / dlssQuality
  // set this flag from registerParameters()'s callbacks. Drain it here, where a valid
  // Resources& lets us submit the deferred free. Otherwise a stale secondary cmd would be
  // replayed further down (see recordedThisFrame branch in the twoPass=false path).
  if(m_recordedSceneCmdDirty)
  {
    freeRecordCommandBuffer(resources);
    m_recordedSceneCmdDirty = false;
  }

  // The traced shadows and occlusion: rays when the scene has a TLAS. All are baked into the
  // recorded commands (the push constants, the pushed TLAS), and a rebuilt TLAS is a new handle.
  const VkAccelerationStructureKHR tlas = resources.gpuView().tlas();
  m_pushConst.rtShadowRays              = tlas != VK_NULL_HANDLE ? m_rtShadowRays : 0;
  m_pushConst.aoRays                    = tlas != VK_NULL_HANDLE ? m_aoRays : 0;
  if(tlas != m_recordedTlas || m_pushConst.rtShadowRays != m_recordedRtShadowRays || m_pushConst.aoRays != m_recordedAoRays)
  {
    freeRecordCommandBuffer(resources);
    m_recordedTlas         = tlas;
    m_recordedRtShadowRays = m_pushConst.rtShadowRays;
    m_recordedAoRays       = m_pushConst.aoRays;
  }

  bool dlssActive = false;
#if defined(USE_DLSS)
  // Drive the DLSS state machine. tick() returns true ONCE on initial NGX-up or a UI-driven
  // recreate; that's the cue to populate the GBuffer and rewire NGX inputs.
  if(m_dlss->tick(resources) || m_innerStale)
  {
    m_innerStale = false;
    freeRecordCommandBuffer(resources);
    resetHdr();
    m_dlss->updateSize(cmd, resources, resources.gBuffers.getSize());
    m_dlss->setOutputImage(resources.gBuffers.getColorImage(Resources::eImgRendered),
                           resources.gBuffers.getColorAttachmentView(Resources::eImgRendered),
                           resources.gBuffers.getColorFormat(Resources::eImgRendered));
#if defined(USE_DLSSNR)
    m_dlss->setNrImage(resources.gBuffers.getColorImage(Resources::eImgTonemapped),
                       resources.gBuffers.getColorAttachmentView(Resources::eImgTonemapped),
                       resources.gBuffers.getColorFormat(Resources::eImgTonemapped));
#endif
    m_dlss->setResources();
  }
  dlssActive = m_dlss->isActive();
#endif

  // Where each vertex was drawn last frame, for the motion vectors DLSS reads. The tables' addresses
  // are baked into the recorded commands; their contents follow every sync on the GPU.
  const auto prevPositions = dlssActive ? (shaderio::float3**)resources.gpuView().prevPositionTable() : nullptr;
  const auto prevWorlds    = dlssActive ? (shaderio::float4x4*)resources.gpuView().prevObjectToWorldTable() : nullptr;
  if(prevPositions != m_pushConst.prevVertexPositions || prevWorlds != m_pushConst.prevRenderNodeObjectToWorld)
  {
    freeRecordCommandBuffer(resources);
    m_pushConst.prevVertexPositions         = prevPositions;
    m_pushConst.prevRenderNodeObjectToWorld = prevWorlds;
  }

  // Depth-sort transparent nodes back-to-front each frame; re-record the secondary
  // command buffer when the order changes (e.g. camera moved through the scene).
  if(updateSortedBlendNodes(cmd, resources))
  {
    freeRecordCommandBuffer(resources);
  }

  // When Dlss (Kind::SR) is present we render into the inner GBuffer; a post-pass either
  // evaluates DLSS (writes eImgRendered) or blits inner.color back. Otherwise direct to outer.
#if defined(USE_DLSS)
  const RasterTargets targets = makeInnerTargets(*m_dlss);
#else
  const RasterTargets targets = makeOuterTargets(resources);
#endif

  // Sky / HDR dome write into the color sink (storage image). Both targets are in GENERAL
  // layout coming in (DLSS color was created in GENERAL; eImgRendered is returned to GENERAL
  // by the previous frame's barrier).
  if(!resources.settings.useSolidBackground)
  {
    glm::mat4 viewMatrix = resources.cameraManip->getViewMatrix();
    glm::mat4 projMatrix = resources.cameraManip->getPerspectiveMatrix();

    // The authored skies have an analytic background field with their sun in it, written in one
    // pass. The physical sky is a composite instead: the dome draws its baked image, which is the
    // whole sky except the disk, and a second additive pass puts the disk back.
    if(hasAuthoredSkyBackground(resources.settings.envSystem))
    {
      auto timerSection = m_profiler->cmdFrameSection(cmd, "Sky Background");
      drawSkyBackground(cmd, shaderio::SkyBackgroundMode::eSkyBackgroundAuthored, resources, targets.extent,
                        targets.colorView, viewMatrix, projMatrix);
    }
    else if(resources.settings.envSystem == shaderio::EnvSystem::eHdr || resources.settings.envSystem == shaderio::EnvSystem::eSky)
    {
      auto timerSection = m_profiler->cmdFrameSection(cmd, "HDR Dome");
      // FIXME nvpro_core2: HdrEnvDome's outImage descriptor pool isn't UPDATE_AFTER_BIND, so any
      // view change (DLSS toggle, HDR IBL reload, resize, quality switch) forces a queueWaitIdle
      // before rebinding. Track lazily on view-handle change.
      if(targets.colorView != m_lastHdrDomeView)
      {
        NVVK_CHECK(vkQueueWaitIdle(resources.app->getQueue(0).queue));
        VkDescriptorImageInfo target{};
        target.imageView   = targets.colorView;
        target.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        resources.hdrDome.setOutImage(target);
        m_lastHdrDomeView = targets.colorView;
      }
      resources.hdrDome.draw(cmd, viewMatrix, projMatrix, targets.extent, glm::vec4(resources.settings.hdrEnvIntensity),
                             resources.settings.envRotationQuat(), resources.settings.hdrBlur);

      if(resources.settings.envSystem == shaderio::EnvSystem::eSky)
      {
        auto diskSection = m_profiler->cmdFrameSection(cmd, "Sun Disk");

        // The disk pass reads back what the dome just wrote into the same image, so those writes
        // have to be visible first. Nothing else orders the two: both are compute, both touch the
        // same storage image, and neither changes its layout.
        const VkMemoryBarrier domeBarrier{.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &domeBarrier, 0, nullptr, 0, nullptr);

        drawSkyBackground(cmd, shaderio::SkyBackgroundMode::eSkyBackgroundSunDisk, resources, targets.extent,
                          targets.colorView, viewMatrix, projMatrix);
      }
    }
  }

  if(resources.shadowPassActive)
    renderShadowMap(cmd, resources);
  else if(resources.skyAway && m_shadowMapSize > 1)
    resizeShadowMap(cmd, resources, 1);  // the sun's shadows go with the sky

  // The ground pass is baked into the recorded scene, so its coming or going re-records.
  if(m_lastGroundOn != resources.settings.useInfinitePlane)
  {
    freeRecordCommandBuffer(resources);
    m_lastGroundOn = resources.settings.useInfinitePlane;
  }

  // 2 attachments in non-DLSS builds (color, selection); 3 when USE_DLSS=ON (+ motion at SV_TARGET2).
#if defined(USE_DLSS)
  static constexpr size_t kColorAttachmentCount = 3;
#else
  static constexpr size_t kColorAttachmentCount = 2;
#endif
  std::array<VkRenderingAttachmentInfo, kColorAttachmentCount> attachments;
  attachments.fill(DEFAULT_VkRenderingAttachmentInfo);

  // The dome (Sky/HDR) writes the backdrop above; keep it with LOAD. Otherwise CLEAR: to the
  // solid color when enabled, or to black when the environment is disabled (eNone).
  const bool drawsEnvDome = !resources.settings.useSolidBackground
                            && (resources.settings.envSystem == shaderio::EnvSystem::eSky
                                || resources.settings.envSystem == shaderio::EnvSystem::eHdr
                                || isBakedEnvironment(resources.settings.envSystem));
  const glm::vec3 clearColor = resources.settings.useSolidBackground ? resources.settings.solidBackgroundColor : glm::vec3(0.f);
  attachments[0].imageView  = targets.colorView;
  attachments[0].clearValue = {{{clearColor.x, clearColor.y, clearColor.z, 0.f}}};
  attachments[0].loadOp     = drawsEnvDome ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;

  attachments[1].imageView = targets.selectionView;

#if defined(USE_DLSS)
  // CLEAR gives DLSS a clean MV for fragments the rasterizer doesn't cover this frame.
  attachments[2].imageView  = targets.motionView;
  attachments[2].loadOp     = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachments[2].clearValue = {{{0.f, 0.f, 0.f, 0.f}}};
#endif

  VkRenderingAttachmentInfo depthAttachment = DEFAULT_VkRenderingAttachmentInfo;
  depthAttachment.imageView                 = targets.depthView;
  depthAttachment.clearValue                = {.depthStencil = DEFAULT_VkClearDepthStencilValue};

  // Barriers: GENERAL -> COLOR_ATTACHMENT_OPTIMAL for all color sinks (+ motion when DLSS),
  // plus depth init. selection / depth route to inner GBuffer when USE_DLSS=ON.
  nvvk::cmdImageMemoryBarrier(cmd, {targets.colorImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
  nvvk::cmdImageMemoryBarrier(cmd, {targets.selectionImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
#if defined(USE_DLSS)
  if(targets.motionImage != VK_NULL_HANDLE)
    nvvk::cmdImageMemoryBarrier(cmd, {targets.motionImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
#endif
  nvvk::cmdImageMemoryBarrier(cmd, {targets.depthImage,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                    {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}});


  // This is for the fragment shader to know if the opaque color is ready.
  m_pushConst.opaqueColorReady = 0;

  // renderer.cpp already wrote the full SceneFrameInfo (imageSize = gBuffer size) and barriered it for compute
  // reads. Override only the fields this path needs: imageSize when it renders at a different extent (DLSS), and
  // jitter when DLSS owns the sub-pixel offset. Both overlap that earlier transfer write, so order them with a
  // barrier to avoid a WRITE_AFTER_WRITE. The common case (matching extent, no DLSS) skips the writes and barrier.
  const VkExtent2D gbufSize       = resources.gBuffers.getSize();
  const bool       patchImageSize = targets.extent.width != gbufSize.width || targets.extent.height != gbufSize.height;
  m_frameJitter                   = {};
  m_frameExtent                   = {float(targets.extent.width), float(targets.extent.height)};

  if(patchImageSize || dlssActive)
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    if(patchImageSize)
    {
      const glm::vec2 imageSizePx{static_cast<float>(targets.extent.width), static_cast<float>(targets.extent.height)};
      vkCmdUpdateBuffer(cmd, resources.bFrameInfo.buffer, offsetof(shaderio::SceneFrameInfo, imageSize),
                        sizeof(glm::vec2), &imageSizePx);
      // the mips of the picture DLSS makes, not of the smaller one drawn for it
      const float mipBias = std::log2(imageSizePx.x / float(gbufSize.width));
      vkCmdUpdateBuffer(cmd, resources.bFrameInfo.buffer, offsetof(shaderio::SceneFrameInfo, rasterMipBias), sizeof(float), &mipBias);
    }
#if defined(USE_DLSS)
    if(dlssActive)  // Dlss owns the Halton jitter + frame-index counter.
    {
      const glm::vec2 jitterPx = m_dlss->beginFrame().jitter;
      m_frameJitter            = jitterPx;
      vkCmdUpdateBuffer(cmd, resources.bFrameInfo.buffer, offsetof(shaderio::SceneFrameInfo, jitter), sizeof(glm::vec2), &jitterPx);
    }
#endif
  }

  // Make the frame-info (and sky) transfer writes visible to the raster draw and the passes before it.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                             | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

  m_lightClusters.cmdBuild(cmd, resources, m_profiler);

  // The bounced light's probes; the table's address is baked into the recorded commands
  const bool probes = m_giProbes.active(resources);
  // A new scene's textures come in over some frames, the stand-in for them bright magenta: the light
  // gathered from it would take the probes seconds to forget, so they start over until the last is in
  if(!m_texturesCame)
  {
    m_giProbes.clear();
    m_texturesCame = !resources.retainedGpu || resources.retainedGpu->residency().queuedDecodes() == 0;
  }
  if(probes)
    m_giProbes.cmdUpdate(cmd, resources, glm::vec3(glm::inverse(resources.cameraManip->getViewMatrix())[3]), m_profiler);
  uint32_t* const probeTable = probes ? m_giProbes.table() : nullptr;
  if(probeTable != m_pushConst.giProbes)
  {
    freeRecordCommandBuffer(resources);
    m_pushConst.giProbes = probeTable;
  }

  // The depth prepass and, when there are rays to trace, the occlusion pass. The G-buffer and the
  // pass's images follow the render extent; a remade filtered image is a new view for set 3.
  const bool prepass   = resources.gpuView().hasContent();
  const bool occlusion = prepass && tlas != VK_NULL_HANDLE && (m_pushConst.aoRays > 0 || m_pushConst.rtShadowRays > 0 || m_bounceRays > 0);
  if(prepass)
    ensureOcclusionImages(cmd, resources, targets.extent);
  m_pushConst.occlusionReady = occlusion ? 1 : 0;
  m_pushConst.bouncedFrames  = occlusion && m_bounceRays > 0 ? m_occHistoryFrames : 0;
  m_pushConst.prepassDepth   = prepass ? 1 : 0;
  const VkImageView occlusionView = occlusion ? m_occWork[0].descriptor.imageView : VK_NULL_HANDLE;
  if(occlusionView != m_recordedOcclusionView)
  {
    freeRecordCommandBuffer(resources);
    m_recordedOcclusionView = occlusionView;
  }

  // Setting up the push constant.
  m_pushConst.frameInfo  = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  m_pushConst.gltfScene  = (shaderio::GltfScene*)resources.gpuView().sceneDesc();
  m_pushConst.mouseCoord = nvapp::ElementDbgPrintf::getMouseCoord();  // Use for debugging: printf in shader
  rasterCurves(cmd, resources, targets.extent);
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(shaderio::RasterPushConstant), &m_pushConst);

  if(prepass)
  {
    renderPrepass(cmd, resources, targets.extent, targets.depthView);
    depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;  // the prepass's depth
  }
  if(occlusion)
    traceOcclusion(cmd, resources);


  // Create the rendering info. We do not use secondary command buffer recording when running
  // the two-pass transmission flow because the recorded buffer cannot span the mip generation
  // step in between. The recorded path is still used for scenes without transmission.
  const bool twoPass           = m_sceneHasTransmission;
  const bool recordedThisFrame = m_useRecordedCmd && !twoPass && !m_curvePush.curvePoints;

  VkRenderingInfo renderingInfo = DEFAULT_VkRenderingInfo;
  renderingInfo.flags           = recordedThisFrame ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : 0;
  // renderArea matches the active extent (inner when DLSS-SR is wired, outer otherwise). The
  // recorded secondary cmd buffer's viewport/scissor are issued from this same extent.
  renderingInfo.renderArea           = DEFAULT_VkRect2D(targets.extent);
  renderingInfo.colorAttachmentCount = uint32_t(attachments.size());
  renderingInfo.pColorAttachments    = attachments.data();
  renderingInfo.pDepthAttachment     = &depthAttachment;

  // The recording bakes viewport/scissor from the extent it was made at, so a change of active
  // extent invalidates it. The callbacks in registerParameters() cover registry-driven edits, but
  // not ImGui.ini restore, which writes setting storage directly and can turn DLSS-SR off under a live recording, moving rendering from the
  // inner extent back to the outer one. Comparing against the recorded extent catches it too.
  if(m_recordedSceneCmd != VK_NULL_HANDLE
     && (m_recordedSceneExtent.width != targets.extent.width || m_recordedSceneExtent.height != targets.extent.height))
  {
    freeRecordCommandBuffer(resources);
  }

  if(recordedThisFrame && m_recordedSceneCmd == VK_NULL_HANDLE)
  {
    recordRasterScene(resources, targets.extent);
  }


  if(twoPass)
  {
    // ** PASS 1: opaque + opaque-double-sided -> color sink **
    {
      auto opaqueSection = m_profiler->cmdFrameSection(cmd, "Render Opaque Only");
      vkCmdBeginRendering(cmd, &renderingInfo);
      renderOpaqueOnly(cmd, resources, targets.extent);
      vkCmdEndRendering(cmd);
    }

    // Capture the opaque framebuffer + generate mip chain. Sources the blit from the active
    // color sink so transmission samples reflect the DLSS input image when DLSS is on (the
    // transmission shader uses the unjittered viewProjMatrix so the lookup is geometrically
    // correct even though the source has sub-pixel jitter baked in).
    captureAndMipOpaqueColor(cmd, resources);

    // ** PASS 2: blend bucket (transmission + transparency) reads m_opaqueColorImage **
    for(auto& att : attachments)
      att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depthAttachment.loadOp          = VK_ATTACHMENT_LOAD_OP_LOAD;
    renderingInfo.pColorAttachments = attachments.data();
    renderingInfo.pDepthAttachment  = &depthAttachment;

    m_pushConst.opaqueColorReady = 1;
    vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0,
                       sizeof(shaderio::RasterPushConstant), &m_pushConst);

    {
      auto blendSection = m_profiler->cmdFrameSection(cmd, "Render Blend Only");
      vkCmdBeginRendering(cmd, &renderingInfo);
      renderBlendOnly(cmd, resources, targets.extent);
      vkCmdEndRendering(cmd);
    }
  }
  else
  {
    auto timerSection = m_profiler->cmdFrameSection(cmd, "Raster Scene");

    vkCmdBeginRendering(cmd, &renderingInfo);

    if(recordedThisFrame && m_recordedSceneCmd != VK_NULL_HANDLE)
      vkCmdExecuteCommands(cmd, 1, &m_recordedSceneCmd);
    else
      renderRasterScene(cmd, resources, targets.extent);

    vkCmdEndRendering(cmd);
  }

  // Restore layouts to GENERAL on the same images we transitioned in.
  nvvk::cmdImageMemoryBarrier(cmd, {targets.colorImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
  nvvk::cmdImageMemoryBarrier(cmd, {targets.selectionImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
#if defined(USE_DLSS)
  if(targets.motionImage != VK_NULL_HANDLE)
    nvvk::cmdImageMemoryBarrier(cmd, {targets.motionImage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL});
#endif
  nvvk::cmdImageMemoryBarrier(cmd, {targets.depthImage,
                                    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                    VK_IMAGE_LAYOUT_GENERAL,
                                    {VK_IMAGE_ASPECT_DEPTH_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}});

#if defined(USE_DLSS)
  // DLSS evaluate: reads inner.color/motion/depth (GENERAL), writes eImgRendered (also GENERAL).
  if(dlssActive)
  {
    auto             dlaaSection = m_profiler->cmdFrameSection(cmd, "DLSS-SR Evaluate");
    const glm::mat4& viewMat     = resources.cameraManip->getViewMatrix();
    const glm::mat4& projMat     = resources.cameraManip->getPerspectiveMatrix();
    m_dlss->evaluate(cmd, viewMat, projMat);
  }

  // Post-raster blits when the rasterizer rendered into the inner GBuffer:
  //   1. inner.selection -> eImgSelection (always; silhouette + picking sample at outer extent).
  //   2. inner.depth     -> outer depth   (always; the grid and gizmo overlays test against it).
  //   3. inner.color     -> eImgRendered  (only when DLSS evaluate did not run; in that case
  //                                        updateSize() sized inner == outer so it's 1:1).
  // In SR fallback mode the rasterizer wrote to outer.{color,selection,depth} directly, so the
  // blits are skipped entirely (the inner GBuffer holds only the motion attachment).
  if(!m_dlss->isFallback())
  {
    using SrSlot             = Dlss::SrSlot;
    const VkExtent2D outerSz = resources.gBuffers.getSize();
    m_dlss->blitInnerToOuter(cmd, m_dlss->getSrImage(SrSlot::eSelection),
                             resources.gBuffers.getColorImage(Resources::eImgSelection), outerSz);
    m_dlss->blitInnerToOuter(cmd, m_dlss->getSrImage(SrSlot::eDepth), resources.gBuffers.getDepthImage(), outerSz,
                             VK_IMAGE_ASPECT_DEPTH_BIT);
    if(!dlssActive)
      m_dlss->blitInnerToOuter(cmd, m_dlss->getSrImage(SrSlot::eColor),
                               resources.gBuffers.getColorImage(Resources::eImgRendered), outerSz);
  }
#endif
}

//--------------------------------------------------------------------------------------------------
// Render a list of GLTF nodes with their associated materials and geometry
// Handles:
// 1. Material and node-specific constant updates
// 2. Vertex and index buffer binding
// 3. Draw calls for each primitive
// Shared with curve_raster.slang. No scene pointers in the compute pass.
struct CurveProjection
{
  glm::mat4 clip;
  glm::vec2 jitter, widths;
  glm::uvec2 extent;
  uint32_t segments, steps;
};
static_assert(sizeof(CurveProjection) == 96);

// One uniform, un-subdivided follower groom. Other meshes
// and all shadow views keep their ordinary draws.
void Rasterizer::rasterCurves(VkCommandBuffer cmd, Resources& resources, VkExtent2D extent)
{
  m_curvePush = {};
  if((!m_rasterStrands && !m_groomBudget) || !extent.width || !extent.height)
    return;

  const SceneGpuView& view = resources.gpuView();
  for(uint32_t node : view.drawList(SceneGpuView::DrawList::eSolidDoubleSided))
  {
    const auto draw = view.drawRecord(node);
    if(!draw.visible || !draw.hairFollowers || !draw.curvePoints || !draw.curveBuffer || !draw.curveWorld || draw.indexCount % 6)
      continue;
    const uint32_t segments = draw.indexCount / 6;
    if(!segments || segments >= draw.curvePointCount || uint64_t(segments) * (1 + draw.hairFollowers) > (1u << 22))
      continue;
    const uint32_t parents = draw.curvePointCount - segments;
    if(segments % parents || parents > 65536)
      continue;

    auto& pc = m_curvePush;
    pc = m_pushConst;
    pc.materialID = draw.materialID;
    pc.renderNodeID = int(node);
    pc.renderPrimID = draw.renderPrimID;
    pc.curvePoints = reinterpret_cast<glm::vec3*>(draw.curvePoints);
    pc.curveSegments = segments;
    pc.curveSteps = segments / parents;
    if(m_groomBudget > 0 || !m_rasterStrands)
    {
      // A stable prefix keeps every parent in play. Add followers gradually
      // as a head (roughly 25 cm in the groom's local space) fills the view.
      const uint32_t available = parents * (1u + draw.hairFollowers);
      uint32_t strands = available;
      uint32_t steps = uint32_t(std::clamp(m_groomSteps, 1, 4));
      if(m_groomBudget > 0)
        strands = std::min(uint32_t(m_groomBudget), available);
      else
      {
        const glm::mat4& world = *draw.curveWorld;
        const glm::mat4& projection = resources.cameraManip->getPerspectiveMatrix();
        const glm::vec4 centre = resources.cameraManip->getViewMatrix() * world[3];
        const float height = 12.5F * glm::length(glm::vec3(world[1])) * glm::abs(projection[1][1])
                             / std::max(0.01F, -centre.z);
        const float detail = glm::smoothstep(0.23F, 0.48F, height);
        strands = parents + uint32_t(float(available - parents) * detail);
        if(height < 0.30F)
          steps = 1;
      }
      pc.curveSamples = nullptr;
      pc.curveExtent = {strands, steps};
      return;
    }

    const VkDeviceSize bytes = VkDeviceSize(extent.width) * extent.height * 4 * sizeof(uint32_t);
    if(m_curveSamples.buffer && m_curveSamples.bufferSize < bytes)
    {
      resources.appMemoryTracker.untrack("Hair visibility", m_curveSamples.allocation);
      resources.app->submitResourceFree([allocator = &resources.allocator, old = m_curveSamples]() mutable {
        allocator->destroyBuffer(old);
      });
      m_curveSamples = {};
    }
    if(!m_curveSamples.buffer)
    {
      NVVK_CHECK(resources.allocator.createBuffer(m_curveSamples, bytes, VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT
        | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
      resources.appMemoryTracker.track("Hair visibility", m_curveSamples.allocation);
      NVVK_DBG_NAME(m_curveSamples.buffer);
    }
    pc.curveSamples = reinterpret_cast<uint32_t*>(m_curveSamples.address);
    pc.curveExtent = {extent.width, extent.height};

    auto section = m_profiler->cmdFrameSection(cmd, "Hair visibility");
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
    vkCmdFillBuffer(cmd, m_curveSamples.buffer, 0, bytes, ~0u);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    const glm::mat4 vp = resources.cameraManip->getPerspectiveMatrix() * resources.cameraManip->getViewMatrix();
    CurveProjection projection{vp * *draw.curveWorld, {}, draw.curveWidths, pc.curveExtent, segments, pc.curveSteps};
#if defined(USE_DLSS)
    if(m_dlss->isActive())
      projection.jitter = m_frameJitter;
#endif
    const VkDescriptorBufferInfo points{draw.curveBuffer, 0, VkDeviceSize(draw.curvePointCount) * sizeof(glm::vec3)};
    const VkDescriptorBufferInfo samples{m_curveSamples.buffer, 0, bytes};
    nvvk::WriteSetContainer write;
    write.append(m_curveBindings.getWriteSet(0), points);
    write.append(m_curveBindings.getWriteSet(1), samples);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_curveRaster);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_curveLayout, 0, uint32_t(write.size()), write.data());
    vkCmdPushConstants(cmd, m_curveLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(projection), &projection);
    vkCmdDispatch(cmd, (segments + 63) / 64, draw.hairFollowers + 1, 1);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
                           VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
    return;
  }
}

void Rasterizer::drawGroom(VkCommandBuffer cmd)
{
  const auto& pc = m_curvePush;
  if(!pc.curvePoints || pc.curveSamples)
    return;

  m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_groomVertex, .fragment = m_groomFragment});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0, 0, 0);
  // Only the authored fibres participate in the solid interior. The
  // second draw adds the softer outer layers in front of this depth.
  const uint32_t stations = 2 * (pc.curveSteps * pc.curveExtent.y + 1);
  const uint32_t parents = std::min(pc.curveExtent.x, pc.curveSegments / pc.curveSteps);
  auto pass = pc;
  pass.blendPass = shaderio::eRasterBlendSolid;
  vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_LESS_OR_EQUAL);
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(pass), &pass);
  vkCmdDraw(cmd, stations, parents, 0, 0);

  pass.blendPass = shaderio::eRasterBlendSheer;
  vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_LESS);
  vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
  auto blend = m_dynamicPipeline.colorBlendEquations[0];
  blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  const VkBool32 on = VK_TRUE, off = VK_FALSE;
  vkCmdSetColorBlendEquationEXT(cmd, 0, 1, &blend);
  vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &on);
#if defined(USE_DLSS)
  vkCmdSetColorBlendEquationEXT(cmd, 2, 1, &blend);
  vkCmdSetColorBlendEnableEXT(cmd, 2, 1, &on);
#endif
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(pass), &pass);
  vkCmdDraw(cmd, stations, pc.curveExtent.x, 0, 0);
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(m_pushConst), &m_pushConst);
  vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &off);
  vkCmdSetColorBlendEquationEXT(cmd, 0, 1, &m_dynamicPipeline.colorBlendEquations[0]);
#if defined(USE_DLSS)
  vkCmdSetColorBlendEnableEXT(cmd, 2, 1, &off);
  vkCmdSetColorBlendEquationEXT(cmd, 2, 1, &m_dynamicPipeline.colorBlendEquations[2]);
#endif
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
  vkCmdSetDepthCompareOp(cmd, m_dynamicPipeline.depthStencilState.depthCompareOp);
  vkCmdSetPrimitiveTopology(cmd, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
}

void Rasterizer::resolveCurves(VkCommandBuffer cmd, bool prepass)
{
  if(!m_curvePush.curveSamples)
    return;
  m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_groundVertexShader, .fragment = prepass ? m_curveDepth : m_curveColor});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0, 0, 0);
  vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_LESS_OR_EQUAL);
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
  const VkBool32 on = VK_TRUE, off = VK_FALSE;
  if(!prepass)
    vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &on);
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(m_curvePush), &m_curvePush);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(m_pushConst), &m_pushConst);
  if(!prepass)
    vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &off);
  vkCmdSetDepthCompareOp(cmd, m_dynamicPipeline.depthStencilState.depthCompareOp);
}

void Rasterizer::renderNodes(VkCommandBuffer cmd, Resources& resources, const std::vector<uint32_t>& nodeIDs, NodeView nodeView)
{
  NVVK_DBG_SCOPE(cmd);

  const SceneGpuView& view = resources.gpuView();

  // Structure to hold only the changing parts
  struct NodeSpecificConstants
  {
    int32_t materialID;
    int32_t renderNodeID;
    int32_t renderPrimID;
  };

  // Get the offset of materialID in the RasterPushConstant struct
  // This assumes materialID is the first field that changes in the struct
  uint32_t offset = static_cast<uint32_t>(offsetof(shaderio::RasterPushConstant, materialID));

  for(const uint32_t& nodeID : nodeIDs)
  {
    const SceneGpuView::DrawRecord draw = view.drawRecord(nodeID);  // the mesh the draw object refers to
    if(!(nodeView == NodeView::eShadow ? draw.castsShadow : draw.visible) || draw.vertexBuffer == VK_NULL_HANDLE)
      continue;

    if(nodeView == NodeView::eCamera && m_curvePush.curvePoints && nodeID == uint32_t(m_curvePush.renderNodeID))
      continue;

    // Update only the changing fields
    NodeSpecificConstants nodeConstants{.materialID   = draw.materialID,
                                        .renderNodeID = static_cast<int>(nodeID),
                                        .renderPrimID = draw.renderPrimID};

    // Push only the changing parts
    vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, offset, sizeof(NodeSpecificConstants), &nodeConstants);

    // Bind vertex and index buffers and draw the mesh
    vkCmdBindVertexBuffers(cmd, 0, 1, &draw.vertexBuffer, &draw.vertexOffset);
    vkCmdBindIndexBuffer(cmd, draw.indexBuffer, draw.indexOffset, VK_INDEX_TYPE_UINT32);
    // The prepass and colour pass replay exactly the same followers. Ray and
    // shadow passes keep using the separate, sparse shadow ribbons.
    uint32_t copies = 1;
#ifndef USE_SOFTWARE_VULKAN
    if(nodeView != NodeView::eShadow)
      copies += draw.hairFollowers;
#endif
    vkCmdDrawIndexed(cmd, draw.indexCount, copies, 0, 0, 0);
  }
}

//--------------------------------------------------------------------------------------------------
// Create the graphics pipeline for the rasterizer
// Sets up:
// 1. Pipeline layout with descriptor sets and push constants
// 2. Dynamic state configuration
// 3. Color blending settings for transparent objects
void Rasterizer::createPipeline(Resources& resources)
{
  SCOPED_TIMER(__FUNCTION__);
  // Set 1 is the physical sky's scattering LUTs, read by aerial perspective. Always in the layout,
  // even for a scene that never selects that sky: a layout is built once and the environment
  // changes at runtime. Set 2 is the sun shadow map, the rasterizer's own; set 3 the TLAS.
  std::vector<VkDescriptorSetLayout> descriptorSetLayouts{resources.descriptorSetLayout[0], resources.skyLutDescriptorSetLayout,
                                                          m_shadowDescPack.getLayout(), m_tlasLayout};

  // Push constant is used to pass data to the shader at each frame
  const VkPushConstantRange pushConstantRange{
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS, .offset = 0, .size = sizeof(shaderio::RasterPushConstant)};

  // The pipeline layout is used to pass data to the pipeline, anything with "layout" in the shader
  const VkPipelineLayoutCreateInfo pipelineLayoutInfo{
      .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount         = uint32_t(descriptorSetLayouts.size()),
      .pSetLayouts            = descriptorSetLayouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstantRange,
  };
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &pipelineLayoutInfo, nullptr, &m_graphicPipelineLayout));
  NVVK_DBG_NAME(m_graphicPipelineLayout);
  // Override default
  //  m_dynamicPipeline.colorBlendEnables[0]                       = VK_TRUE;
  m_dynamicPipeline.colorBlendEquations[0].alphaBlendOp        = VK_BLEND_OP_ADD;
  m_dynamicPipeline.colorBlendEquations[0].colorBlendOp        = VK_BLEND_OP_ADD;
  m_dynamicPipeline.colorBlendEquations[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
  m_dynamicPipeline.colorBlendEquations[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  m_dynamicPipeline.colorBlendEquations[0].srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
  m_dynamicPipeline.colorBlendEquations[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;

  // Add depth bias settings for solid objects
  m_dynamicPipeline.rasterizationState.depthBiasEnable         = VK_TRUE;
  m_dynamicPipeline.rasterizationState.depthBiasConstantFactor = -1.0f;
  m_dynamicPipeline.rasterizationState.depthBiasSlopeFactor    = 1.0f;

  // Attachment #1 - Selection
  m_dynamicPipeline.colorBlendEnables.push_back(false);  // No blending for attachment #1
  m_dynamicPipeline.colorWriteMasks.push_back(
      {VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT});
  m_dynamicPipeline.colorBlendEquations.push_back(VkColorBlendEquationEXT{});

  // Attachment #2 - Motion vectors (R16G16_SFLOAT).
  m_dynamicPipeline.colorBlendEnables.push_back(false);
  m_dynamicPipeline.colorWriteMasks.push_back({VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT});
  m_dynamicPipeline.colorBlendEquations.push_back(VkColorBlendEquationEXT{});
}

//--------------------------------------------------------------------------------------------------
// Compile the rasterizer's shaders
// Creates vertex, fragment, and wireframe shaders from the gltf_raster.slang source
bool Rasterizer::compileShader(Resources& resources, bool fromFile)
{
  SCOPED_TIMER(__FUNCTION__);

  // The cached secondary command buffer baked the previous shader's draws and bound the
  // previous VkShaderEXT handles. After we replace the shader handles below, those bindings
  // would dangle. Free the recorded buffer here so the next frame re-records cleanly.
  freeRecordCommandBuffer(resources);

  // Push constant is used to pass data to the shader at each frame
  const VkPushConstantRange pushConstantRange{
      .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .offset     = 0,
      .size       = sizeof(shaderio::RasterPushConstant),
  };

  // Set 1 is the physical sky's scattering LUTs, read by aerial perspective. Always in the layout,
  // even for a scene that never selects that sky: a layout is built once and the environment
  // changes at runtime. Set 2 is the sun shadow map, the rasterizer's own; set 3 the TLAS.
  std::vector<VkDescriptorSetLayout> descriptorSetLayouts{resources.descriptorSetLayout[0], resources.skyLutDescriptorSetLayout,
                                                          m_shadowDescPack.getLayout(), m_tlasLayout};

  VkShaderCreateInfoEXT shaderInfo{
      .sType                  = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
      .stage                  = VK_SHADER_STAGE_VERTEX_BIT,
      .nextStage              = VK_SHADER_STAGE_FRAGMENT_BIT,
      .codeType               = VK_SHADER_CODE_TYPE_SPIRV_EXT,
      .codeSize               = gltf_raster_slang_sizeInBytes,
      .pCode                  = gltf_raster_slang,
      .pName                  = "vertexMain",
      .setLayoutCount         = uint32_t(descriptorSetLayouts.size()),
      .pSetLayouts            = descriptorSetLayouts.data(),
      .pushConstantRangeCount = 1,
      .pPushConstantRanges    = &pushConstantRange,
  };

  if(fromFile)
    createOcclusionPipelines(resources, true);

  // On a compile error we fall through to the embedded SPIR-V below -- the shader handles are
  // destroyed and recreated either way, so the previous shader does not survive the failure.
  bool compiledFromFile = false;
  if(fromFile)
  {
    resources.slangCompiler.clearMacros();
    nvvkgltf::applyRasterShaderMacros(resources.slangCompiler);

    if(resources.slangCompiler.compileFile("gltf_raster.slang"))
    {
      shaderInfo.codeSize = resources.slangCompiler.getSpirvSize();
      shaderInfo.pCode    = resources.slangCompiler.getSpirv();
      compiledFromFile    = true;
    }
    else
    {
      LOGW("Error compiling gltf_raster.slang\n");
    }
  }

  VkDevice device = resources.allocator.getDevice();
  vkDestroyShaderEXT(device, m_vertexShader, nullptr);
  vkDestroyShaderEXT(device, m_fragmentShader, nullptr);
  vkDestroyShaderEXT(device, m_wireframeShader, nullptr);
  vkDestroyShaderEXT(device, m_shadowVertexShader, nullptr);
  vkDestroyShaderEXT(device, m_shadowFragmentShader, nullptr);
  vkDestroyShaderEXT(device, m_groundVertexShader, nullptr);
  vkDestroyShaderEXT(device, m_groundFragmentShader, nullptr);
#if defined(USE_DLSS)
  vkDestroyShaderEXT(device, m_farVertexShader, nullptr);
  vkDestroyShaderEXT(device, m_farFragmentShader, nullptr);
#endif
  vkDestroyShaderEXT(device, m_prepassFragmentShader, nullptr);
  vkDestroyShaderEXT(device, m_curveDepth, nullptr);
  vkDestroyShaderEXT(device, m_curveColor, nullptr);
  vkDestroyShaderEXT(device, m_groomVertex, nullptr);
  vkDestroyShaderEXT(device, m_groomFragment, nullptr);

  const auto create = [&](const char* entry, VkShaderStageFlagBits stage, VkShaderEXT* out) {
    shaderInfo.pName     = entry;
    shaderInfo.stage     = stage;
    shaderInfo.nextStage = (stage == VK_SHADER_STAGE_VERTEX_BIT) ? VkShaderStageFlags(VK_SHADER_STAGE_FRAGMENT_BIT) : 0;
    NVVK_CHECK(vkCreateShadersEXT(device, 1U, &shaderInfo, nullptr, out));
  };
  create("vertexMain", VK_SHADER_STAGE_VERTEX_BIT, &m_vertexShader);
  NVVK_DBG_NAME(m_vertexShader);
  create("fragmentMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_fragmentShader);
  NVVK_DBG_NAME(m_fragmentShader);
  create("fragmentWireframeMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_wireframeShader);
  NVVK_DBG_NAME(m_wireframeShader);
  create("vertexShadowMain", VK_SHADER_STAGE_VERTEX_BIT, &m_shadowVertexShader);
  NVVK_DBG_NAME(m_shadowVertexShader);
  create("fragmentShadowMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_shadowFragmentShader);
  NVVK_DBG_NAME(m_shadowFragmentShader);
  create("vertexGroundMain", VK_SHADER_STAGE_VERTEX_BIT, &m_groundVertexShader);
  NVVK_DBG_NAME(m_groundVertexShader);
  create("fragmentGroundMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_groundFragmentShader);
  NVVK_DBG_NAME(m_groundFragmentShader);
#if defined(USE_DLSS)
  create("vertexFarMain", VK_SHADER_STAGE_VERTEX_BIT, &m_farVertexShader);
  NVVK_DBG_NAME(m_farVertexShader);
  create("fragmentFarMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_farFragmentShader);
  NVVK_DBG_NAME(m_farFragmentShader);
#endif
  create("fragmentPrepassMain", VK_SHADER_STAGE_FRAGMENT_BIT, &m_prepassFragmentShader);
  NVVK_DBG_NAME(m_prepassFragmentShader);
#ifndef USE_SOFTWARE_VULKAN
  create("fragmentCurveDepth", VK_SHADER_STAGE_FRAGMENT_BIT, &m_curveDepth);
  create("vertexGroom", VK_SHADER_STAGE_VERTEX_BIT, &m_groomVertex);
  create("fragmentGroom", VK_SHADER_STAGE_FRAGMENT_BIT, &m_groomFragment);
  create("fragmentCurveColor", VK_SHADER_STAGE_FRAGMENT_BIT, &m_curveColor);
  vkDestroyPipeline(device, m_curveRaster, nullptr);
  if(!m_curveLayout)
  {
    m_curveBindings.addBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    m_curveBindings.addBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    NVVK_CHECK(m_curveBindings.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_curveSet));
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CurveProjection)};
    const VkPipelineLayoutCreateInfo info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                                           .setLayoutCount = 1, .pSetLayouts = &m_curveSet,
                                           .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
    NVVK_CHECK(vkCreatePipelineLayout(m_device, &info, nullptr, &m_curveLayout));
  }
  VkShaderModuleCreateInfo module{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = curve_raster_slang_sizeInBytes, .pCode = curve_raster_slang};
  VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipeline.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline.stage.pName = "main";
  pipeline.stage.pNext = &module;
  pipeline.layout = m_curveLayout;
  NVVK_CHECK(vkCreateComputePipelines(device, nullptr, 1, &pipeline, nullptr, &m_curveRaster));
#endif

  return !fromFile || compiledFromFile;
}

//--------------------------------------------------------------------------------------------------
// Recording in a secondary command buffer, the raster rendering of the scene.
//
void Rasterizer::recordRasterScene(Resources& resources, VkExtent2D renderExtent)
{
  SCOPED_TIMER(__FUNCTION__);

  createRecordCommandBuffer();

  // Two or three color attachment formats. USE_DLSS=ON builds always include the DLSS motion image format.
  std::vector<VkFormat> colorFormat = {resources.gBuffers.getColorFormat(Resources::eImgRendered),
                                       resources.gBuffers.getColorFormat(Resources::eImgSelection)};
#if defined(USE_DLSS)
  colorFormat.push_back(m_dlss->getSrFormat(Dlss::SrSlot::eMotion));
#endif

  VkCommandBufferInheritanceRenderingInfo inheritanceRenderingInfo{
      .sType                   = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount    = uint32_t(colorFormat.size()),
      .pColorAttachmentFormats = colorFormat.data(),
      .depthAttachmentFormat   = resources.gBuffers.getDepthFormat(),
      .rasterizationSamples    = VK_SAMPLE_COUNT_1_BIT,
  };

  VkCommandBufferInheritanceInfo inheritInfo{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &inheritanceRenderingInfo,
  };

  VkCommandBufferBeginInfo beginInfo{
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &inheritInfo,
  };

  NVVK_CHECK(vkBeginCommandBuffer(m_recordedSceneCmd, &beginInfo));
  renderRasterScene(m_recordedSceneCmd, resources, renderExtent);
  NVVK_CHECK(vkEndCommandBuffer(m_recordedSceneCmd));
  m_recordedSceneExtent = renderExtent;
}

//--------------------------------------------------------------------------------------------------
// Render the entire scene for raster. Splitting the solid and blend-able element and rendering
// on top, the wireframe if active.
// This is done in a recoded command buffer to be replay
// Common dynamic state and bindings used by both single-pass and split-pass paths.
static void cmdSetCommonRasterState(VkCommandBuffer              cmd,
                                    nvvk::GraphicsPipelineState& dyn,
                                    Resources&                   resources,
                                    VkExtent2D                   renderExtent,
                                    VkPipelineLayout             layout,
                                    VkShaderEXT                  vs,
                                    VkShaderEXT                  fs,
                                    VkDescriptorSet              shadowSet,
                                    const nvvk::DescriptorBindings& tlasBindings,
                                    VkImageView                  occlusionView)
{
  dyn.cmdApplyAllStates(cmd);
  dyn.cmdSetViewportAndScissor(cmd, renderExtent);
  dyn.cmdBindShaders(cmd, {.vertex = vs, .fragment = fs});
  vkCmdSetDepthTestEnable(cmd, VK_TRUE);
  // Set 2: the sun shadow map, read by the light loop when the frame names a shadow light.
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 2, 1, &shadowSet, 0, nullptr);
  // Set 3: the TLAS for the traced shadows, when the scene has one (the shader reads it only then)
  if(VkAccelerationStructureKHR tlas = resources.gpuView().tlas())
  {
    nvvk::WriteSetContainer write;
    write.append(tlasBindings.getWriteSet(0), tlas);
    // the occlusion pass's result, for the passes that read it (pushConst.occlusionReady)
    const VkDescriptorImageInfo occlusion{.imageView = occlusionView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    if(occlusionView != VK_NULL_HANDLE)
      write.append(tlasBindings.getWriteSet(1), occlusion);
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 3, uint32_t(write.size()), write.data());
  }

  const auto& bindingDescription    = std::to_array<VkVertexInputBindingDescription2EXT>({
      {.sType     = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT,
          .binding   = 0,
          .stride    = sizeof(glm::vec3),
          .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
          .divisor   = 1},
  });
  const auto& attributeDescriptions = std::to_array<VkVertexInputAttributeDescription2EXT>(
      {{.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT, .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 0}});
  vkCmdSetVertexInputEXT(cmd, uint32_t(bindingDescription.size()), bindingDescription.data(),
                         uint32_t(attributeDescriptions.size()), attributeDescriptions.data());

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &resources.descriptorSet, 0, nullptr);
  // Set 1: the sky LUTs, for aerial perspective. Bound whatever the environment is; the shader
  // reads them only when the frame says the sky is the physical one.
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 1, 1, &resources.skyLutDescriptorSet, 0, nullptr);
}

//--------------------------------------------------------------------------------------------------
// The occlusion pass's three compute pipelines (raster_occlusion.slang): set 0 is the scene's, for the
// textures the opacity test reads; set 1 a push descriptor with the TLAS and the pass's images.
void Rasterizer::initOcclusion(Resources& resources)
{
  m_occBindings.addBinding(shaderio::eRasterOccTlas, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  for(int image = shaderio::eRasterOccGbuffer; image <= shaderio::eRasterOccTo; image++)
    m_occBindings.addBinding(uint32_t(image), VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
  NVVK_CHECK(m_occBindings.createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, &m_occDescLayout));
  NVVK_DBG_NAME(m_occDescLayout);

  const std::array<VkDescriptorSetLayout, 2> layouts{resources.descriptorSetLayout[0], m_occDescLayout};
  const VkPushConstantRange                  pushConstant{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                                                          .offset     = 0,
                                                          .size       = sizeof(shaderio::RasterOcclusionPushConstant)};
  const VkPipelineLayoutCreateInfo           plCreateInfo{
                .sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                .setLayoutCount         = uint32_t(layouts.size()),
                .pSetLayouts            = layouts.data(),
                .pushConstantRangeCount = 1,
                .pPushConstantRanges    = &pushConstant,
  };
  NVVK_CHECK(vkCreatePipelineLayout(m_device, &plCreateInfo, nullptr, &m_occLayout));
  NVVK_DBG_NAME(m_occLayout);
  createOcclusionPipelines(resources, false);
}

// ... with the shader built in, or (`fromFile`) as its source is now, where that compiles
void Rasterizer::createOcclusionPipelines(Resources& resources, bool fromFile)
{
  VkShaderModuleCreateInfo shaderInfo{.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                      .codeSize = uint32_t(raster_occlusion_slang_sizeInBytes),
                                      .pCode    = raster_occlusion_slang};
  if(fromFile)
  {
    resources.slangCompiler.clearMacros();
    nvvkgltf::applyRasterShaderMacros(resources.slangCompiler);
    if(resources.slangCompiler.compileFile("raster_occlusion.slang"))
    {
      shaderInfo.codeSize = resources.slangCompiler.getSpirvSize();
      shaderInfo.pCode    = resources.slangCompiler.getSpirv();
    }
    else
    {
      LOGW("Error compiling raster_occlusion.slang\n");
    }
  }
  const auto create = [&](const char* entry, VkPipeline* out) {
    vkDestroyPipeline(m_device, *out, nullptr);
    VkComputePipelineCreateInfo compInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    compInfo.stage       = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    compInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    compInfo.stage.pName = entry;
    compInfo.stage.pNext = &shaderInfo;
    compInfo.layout      = m_occLayout;
    NVVK_CHECK(vkCreateComputePipelines(m_device, nullptr, 1, &compInfo, nullptr, out));
  };
  create("traceMain", &m_occTracePipeline);
  NVVK_DBG_NAME(m_occTracePipeline);
  create("accumulateMain", &m_occAccumulatePipeline);
  NVVK_DBG_NAME(m_occAccumulatePipeline);
  create("filterMain", &m_occFilterPipeline);
  NVVK_DBG_NAME(m_occFilterPipeline);
}

std::vector<nvvk::Image*> Rasterizer::occlusionImages()
{
  return {&m_occGbuffer, &m_occMotion, &m_occSum[0], &m_occSum[1], &m_occNormal[0], &m_occNormal[1], &m_occWork[0], &m_occWork[1]};
}

void Rasterizer::deinitOcclusion(Resources& resources)
{
  for(nvvk::Image* image : occlusionImages())
    if(image->image != VK_NULL_HANDLE)
    {
      resources.appMemoryTracker.untrack(kMemoryOcclusion, image->allocation);
      resources.allocator.destroyImage(*image);
    }
  m_occExtent = {};
  m_occFrame  = 0;
  for(VkPipeline* pipeline : {&m_occTracePipeline, &m_occAccumulatePipeline, &m_occFilterPipeline})
  {
    vkDestroyPipeline(m_device, *pipeline, nullptr);
    *pipeline = {};
  }
  vkDestroyPipelineLayout(m_device, m_occLayout, nullptr);
  vkDestroyDescriptorSetLayout(m_device, m_occDescLayout, nullptr);
  m_occLayout     = {};
  m_occDescLayout = {};
  m_occBindings.clear();
}

// The G-buffer at the render extent and the pass's half-size images, (re)made when the extent
// changes. The old ones go once the frames in flight that use them are done.
void Rasterizer::ensureOcclusionImages(VkCommandBuffer cmd, Resources& resources, VkExtent2D extent)
{
  if(extent.width == m_occExtent.width && extent.height == m_occExtent.height && m_occGbuffer.image != VK_NULL_HANDLE)
    return;
  for(nvvk::Image* image : occlusionImages())
  {
    if(image->image == VK_NULL_HANDLE)
      continue;
    nvvk::ResourceAllocator* allocator = &resources.allocator;
    resources.appMemoryTracker.untrack(kMemoryOcclusion, image->allocation);
    resources.app->submitResourceFree([allocator, old = *image]() mutable { allocator->destroyImage(old); });
    *image = {};
  }
  freeRecordCommandBuffer(resources);  // it bakes the filtered image's view (set 3)

  const auto make = [&](nvvk::Image& image, VkFormat format, VkExtent2D size, uint32_t layers, VkImageUsageFlags usage) {
    const VkImageCreateInfo imageInfo{
        .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType     = VK_IMAGE_TYPE_2D,
        .format        = format,
        .extent        = {size.width, size.height, 1},
        .mipLevels     = 1,
        .arrayLayers   = layers,
        .samples       = VK_SAMPLE_COUNT_1_BIT,
        .tiling        = VK_IMAGE_TILING_OPTIMAL,
        .usage         = usage,
        .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    const VkImageViewCreateInfo viewInfo{
        .sType            = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .viewType         = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format           = format,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers},
    };
    NVVK_CHECK(resources.allocator.createImage(image, imageInfo, viewInfo));
    resources.appMemoryTracker.track(kMemoryOcclusion, image.allocation);
    nvvk::cmdImageMemoryBarrier(cmd, {image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers}});
  };
  const VkExtent2D half{(extent.width + 1) / 2, (extent.height + 1) / 2};
  make(m_occGbuffer, VK_FORMAT_R32G32B32A32_UINT, extent, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
  NVVK_DBG_NAME(m_occGbuffer.image);
  make(m_occMotion, VK_FORMAT_R16G16B16A16_SFLOAT, extent, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
  NVVK_DBG_NAME(m_occMotion.image);
  for(int i = 0; i < 2; i++)
  {
    make(m_occSum[i], VK_FORMAT_R16G16B16A16_SFLOAT, half, RASTER_OCCLUSION_LAYERS, VK_IMAGE_USAGE_STORAGE_BIT);
    NVVK_DBG_NAME(m_occSum[i].image);
    make(m_occNormal[i], VK_FORMAT_R32_UINT, half, 1, VK_IMAGE_USAGE_STORAGE_BIT);
    NVVK_DBG_NAME(m_occNormal[i].image);
    make(m_occWork[i], VK_FORMAT_R16G16B16A16_SFLOAT, half, RASTER_OCCLUSION_LAYERS, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    NVVK_DBG_NAME(m_occWork[i].image);
  }
  m_occFrame  = 0;  // nothing has added up in these
  m_occExtent = extent;
}

//--------------------------------------------------------------------------------------------------
// The opaque buckets' depth, and the G-buffer the occlusion pass traces from, with the same vertex
// shader, culling and depth bias as renderOpaqueOnly, so the main pass's fragments meet the depth
// they wrote (LESS_OR_EQUAL) and the hidden ones are rejected before they shade.
void Rasterizer::renderPrepass(VkCommandBuffer cmd, Resources& resources, VkExtent2D extent, VkImageView depthView)
{
  m_hairMaskFrame = resources.drawnFrameCount;
  auto section = m_profiler->cmdFrameSection(cmd, "Raster Prepass");

  // the previous frame's occlusion pass read the G-buffer
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

  std::array<VkRenderingAttachmentInfo, 2> gbuffer;
  gbuffer.fill(DEFAULT_VkRenderingAttachmentInfo);
  for(VkRenderingAttachmentInfo& attachment : gbuffer)
  {
    attachment.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    attachment.loadOp      = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.clearValue  = {};
  }
  gbuffer[0].imageView                  = m_occGbuffer.descriptor.imageView;
  gbuffer[0].clearValue.color.uint32[3] = 0xFFFFFFFFu;  // RASTER_GBUFFER_EMPTY
  gbuffer[1].imageView                  = m_occMotion.descriptor.imageView;

  VkRenderingAttachmentInfo depth = DEFAULT_VkRenderingAttachmentInfo;
  depth.imageView                 = depthView;
  depth.loadOp                    = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depth.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
  depth.clearValue                = {.depthStencil = DEFAULT_VkClearDepthStencilValue};

  VkRenderingInfo renderingInfo      = DEFAULT_VkRenderingInfo;
  renderingInfo.renderArea           = DEFAULT_VkRect2D(extent);
  renderingInfo.colorAttachmentCount = uint32_t(gbuffer.size());
  renderingInfo.pColorAttachments    = gbuffer.data();
  renderingInfo.pDepthAttachment     = &depth;
  vkCmdBeginRendering(cmd, &renderingInfo);

  cmdSetCommonRasterState(cmd, m_dynamicPipeline, resources, extent, m_graphicPipelineLayout, m_vertexShader,
                          m_prepassFragmentShader, m_shadowDescPack.getSet(0), m_tlasBindings, VK_NULL_HANDLE);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
  vkCmdSetDepthBias(cmd, -1.0f, 0.0f, 1.0f);
  renderNodes(cmd, resources, resources.gpuView().drawList(SceneGpuView::DrawList::eSolid));
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
  renderNodes(cmd, resources, resources.gpuView().drawList(SceneGpuView::DrawList::eSolidDoubleSided));
  resolveCurves(cmd, true);
  vkCmdEndRendering(cmd);

  // the depth for the main pass's tests, the G-buffer for the occlusion pass
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

//--------------------------------------------------------------------------------------------------
// Trace the shadows, the bounced light and the occlusion, a few rays a half-size texel; add them to the
// frames before; and filter the sum for the main pass, first between neighbours, then over a wider ring.
void Rasterizer::traceOcclusion(VkCommandBuffer cmd, Resources& resources)
{
  auto section = m_profiler->cmdFrameSection(cmd, "Raster Occlusion");

  // the previous frame's main pass read the filtered image, and its passes the rest
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_occLayout, 0, 1, &resources.descriptorSet, 0, nullptr);

  shaderio::RasterOcclusionPushConstant push{};
  push.frameInfo     = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  push.gltfScene     = (shaderio::GltfScene*)resources.gpuView().sceneDesc();
  push.lightClusters = m_lightClusters.table();
  push.oldClusters   = m_lightClusters.oldTable();
  push.probes        = m_pushConst.giProbes;
  push.eye           = glm::vec3(glm::inverse(resources.cameraManip->getViewMatrix())[3]);
  push.aoRays        = m_pushConst.aoRays;
  push.shadowRays    = m_pushConst.rtShadowRays;
  push.giRays        = m_bounceRays;
  push.groundOn      = resources.settings.useInfinitePlane ? 1 : 0;
  // (the motion is to the frame drawn before this one: with another path's in between there is none)
  push.historyOn = m_occFrame != 0 && m_occFrame + 1 == resources.drawnFrameCount ? 1 : 0;
  push.oldJitter = m_occJitter;
  push.oldLight  = resources.rasterLightScale() / m_occLight;
  push.history   = m_occHistoryFrames;

  const VkExtent2D half{(m_occExtent.width + 1) / 2, (m_occExtent.height + 1) / 2};
  const VkExtent2D groups = nvvk::getGroupCounts(half, WORKGROUP_SIZE);
  const auto       step   = [&](const char* name, VkPipeline pipeline, const nvvk::Image& from, const nvvk::Image& to, int stride) {
    auto                                         stepSection = m_profiler->cmdFrameSection(cmd, name);
    const std::array<const nvvk::Image*, 8>      images{&m_occGbuffer, &m_occMotion, &m_occSum[1 - m_occTurn], &m_occNormal[1 - m_occTurn],
                                                   &m_occSum[m_occTurn], &m_occNormal[m_occTurn], &from, &to};
    std::array<VkDescriptorImageInfo, images.size()> infos;
    nvvk::WriteSetContainer                      writes;
    writes.append(m_occBindings.getWriteSet(shaderio::eRasterOccTlas), resources.gpuView().tlas());
    for(size_t i = 0; i < images.size(); i++)  // (in the order of RasterOcclusionBindings)
    {
      infos[i] = {.imageView = images[i]->descriptor.imageView, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
      writes.append(m_occBindings.getWriteSet(uint32_t(shaderio::eRasterOccGbuffer + i)), infos[i]);
    }
    vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_occLayout, 1, uint32_t(writes.size()), writes.data());
    push.stride = stride;
    vkCmdPushConstants(cmd, m_occLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdDispatch(cmd, groups.width, groups.height, 1);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
  };
  const nvvk::Image& sum = m_occSum[m_occTurn];
  step("Trace", m_occTracePipeline, m_occWork[1], m_occWork[0], 1);
  step("Accumulate", m_occAccumulatePipeline, m_occWork[0], m_occWork[1], 1);
  step("Filter", m_occFilterPipeline, sum, m_occWork[1], 1);
  step("Filter wide", m_occFilterPipeline, m_occWork[1], m_occWork[0], 3);

  m_occTurn   = 1 - m_occTurn;
  m_occFrame  = resources.drawnFrameCount;
  m_occJitter = m_frameJitter;
  m_occLight  = resources.rasterLightScale();
}

void Rasterizer::renderOpaqueOnly(VkCommandBuffer cmd, Resources& resources, VkExtent2D renderExtent)
{
  // No profiler section here: this function is also recorded into a secondary command buffer
  // by recordRasterScene(). Profiler sections use host-side vkResetQueryPool + a one-time
  // timeline allocation, so baking them into a replayed secondary triggers
  // VUID-vkCmdWriteTimestamp-None-00830 ("query not reset") on every frame after the first.
  // The two-pass primary path opens its own section at the call site in onRender().
  m_pushConst.frameInfo  = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  m_pushConst.gltfScene  = (shaderio::GltfScene*)resources.gpuView().sceneDesc();
  m_pushConst.mouseCoord = nvapp::ElementDbgPrintf::getMouseCoord();
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(shaderio::RasterPushConstant), &m_pushConst);

  cmdSetCommonRasterState(cmd, m_dynamicPipeline, resources, renderExtent, m_graphicPipelineLayout, m_vertexShader,
                          m_fragmentShader, m_shadowDescPack.getSet(0), m_tlasBindings, m_pushConst.occlusionReady != 0 ? m_occWork[0].descriptor.imageView : VK_NULL_HANDLE);

  // The prepass's depth is final for these buckets (cutouts tested there): EQUAL, unwritten, so the
  // early depth test rejects every hidden fragment before it shades
  if(m_pushConst.prepassDepth != 0)
  {
    vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_EQUAL);
    vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
  }
  vkCmdSetCullMode(cmd, VK_CULL_MODE_BACK_BIT);
  vkCmdSetDepthBias(cmd, -1.0f, 0.0f, 1.0f);
  renderNodes(cmd, resources, resources.gpuView().drawList(SceneGpuView::DrawList::eSolid));

  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
  renderNodes(cmd, resources, resources.gpuView().drawList(SceneGpuView::DrawList::eSolidDoubleSided));
  vkCmdSetDepthCompareOp(cmd, m_dynamicPipeline.depthStencilState.depthCompareOp);
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);

  // After the opaque buckets, so the figure has written its depth, and before the blend nodes,
  // which then sort over a floor already in the image.
  if(resources.settings.useInfinitePlane)
    renderGround(cmd, resources);
#if defined(USE_DLSS)
  renderFarMotion(cmd);
#endif
  resolveCurves(cmd, false);
  drawGroom(cmd);
}

#if defined(USE_DLSS)
//--------------------------------------------------------------------------------------------------
// The motion of the backdrop, for DLSS: a fullscreen triangle at the far end of the depth, which passes only
// where no surface is, and writes the motion image alone. The backdrop itself is drawn before the scene, and
// by a compute shader or a clear, which have no motion to give.
void Rasterizer::renderFarMotion(VkCommandBuffer cmd)
{
  m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_farVertexShader, .fragment = m_farFragmentShader});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
  vkCmdSetDepthCompareOp(cmd, VK_COMPARE_OP_EQUAL);
  vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
  std::vector<VkColorComponentFlags> motionAlone(m_dynamicPipeline.colorWriteMasks.size(), 0);
  motionAlone.back() = m_dynamicPipeline.colorWriteMasks.back();
  vkCmdSetColorWriteMaskEXT(cmd, 0, uint32_t(motionAlone.size()), motionAlone.data());
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdSetColorWriteMaskEXT(cmd, 0, uint32_t(m_dynamicPipeline.colorWriteMasks.size()), m_dynamicPipeline.colorWriteMasks.data());
  vkCmdSetDepthCompareOp(cmd, m_dynamicPipeline.depthStencilState.depthCompareOp);
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
}
#endif

//--------------------------------------------------------------------------------------------------
// One fullscreen triangle; the fragment shader intersects the pixel's ray with the plane and writes
// its depth. Blended: a floor by its fade, a catcher by how much shadow it caught.
void Rasterizer::renderGround(VkCommandBuffer cmd, Resources& /*resources*/)
{
  m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_groundVertexShader, .fragment = m_groundFragmentShader});
  vkCmdSetVertexInputEXT(cmd, 0, nullptr, 0, nullptr);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
  const VkBool32 blendOn  = VK_TRUE;
  const VkBool32 blendOff = VK_FALSE;
  // Coverage composites "over" what is there, so a catcher never thins an opaque backdrop's alpha.
  VkColorBlendEquationEXT groundBlend = m_dynamicPipeline.colorBlendEquations[0];
  groundBlend.srcAlphaBlendFactor     = VK_BLEND_FACTOR_ONE;
  groundBlend.dstAlphaBlendFactor     = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &blendOn);
  vkCmdSetColorBlendEquationEXT(cmd, 0, 1, &groundBlend);
  vkCmdDraw(cmd, 3, 1, 0, 0);
  vkCmdSetColorBlendEquationEXT(cmd, 0, 1, &m_dynamicPipeline.colorBlendEquations[0]);
  vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &blendOff);
}

//--------------------------------------------------------------------------------------------------
// Depth along the shadow light, from every visible node: opaque, double-sided and blended, the last
// two alpha-tested in the fragment shader. No culling, so a thin sheet casts whichever way it faces.
void Rasterizer::renderShadowMap(VkCommandBuffer cmd, Resources& resources)
{
  if(!resources.gpuView().hasContent())
    return;
  if(const int size = std::clamp(resources.settings.shadowMapSize, 1024, 8192); size != m_shadowMapAsked)
  {
    resizeShadowMap(cmd, resources, size);
    // with less memory than that takes, what there was: the next frame's fit goes by it too
    m_shadowMapAsked = resources.settings.shadowMapSize = m_shadowMapSize;
  }

  auto section = m_profiler->cmdFrameSection(cmd, "Shadow Map");

  const VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
  nvvk::cmdImageMemoryBarrier(cmd, {m_shadowMap.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, depthRange});

  VkRenderingAttachmentInfo depth = DEFAULT_VkRenderingAttachmentInfo;
  depth.imageView                 = m_shadowMap.descriptor.imageView;
  depth.imageLayout               = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  depth.loadOp                    = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depth.storeOp                   = VK_ATTACHMENT_STORE_OP_STORE;
  depth.clearValue                = {.depthStencil = {1.0F, 0}};

  const VkExtent2D extent{uint32_t(m_shadowMapSize), uint32_t(m_shadowMapSize)};
  VkRenderingInfo  renderingInfo      = DEFAULT_VkRenderingInfo;
  renderingInfo.renderArea            = DEFAULT_VkRect2D(extent);
  renderingInfo.colorAttachmentCount  = 0;
  renderingInfo.pColorAttachments     = nullptr;
  renderingInfo.pDepthAttachment      = &depth;
  vkCmdBeginRendering(cmd, &renderingInfo);

  m_pushConst.frameInfo  = (shaderio::SceneFrameInfo*)resources.bFrameInfo.address;
  m_pushConst.gltfScene  = (shaderio::GltfScene*)resources.gpuView().sceneDesc();
  m_pushConst.mouseCoord = nvapp::ElementDbgPrintf::getMouseCoord();
  vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, 0, sizeof(shaderio::RasterPushConstant), &m_pushConst);
  cmdSetCommonRasterState(cmd, m_dynamicPipeline, resources, extent, m_graphicPipelineLayout, m_shadowVertexShader,
                          m_shadowFragmentShader, m_shadowDescPack.getSet(0), m_tlasBindings, VK_NULL_HANDLE);
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  // Slope-scaled: grazing surfaces need more than the shader's constant bias to stay out of their
  // own shadow. Positive is away from the light.
  vkCmdSetDepthBias(cmd, 1.0f, 0.0f, 2.0f);

  const SceneGpuView& view = resources.gpuView();
  renderNodes(cmd, resources, view.drawList(SceneGpuView::DrawList::eSolid), NodeView::eShadow);
  renderNodes(cmd, resources, view.drawList(SceneGpuView::DrawList::eSolidDoubleSided), NodeView::eShadow);
  renderNodes(cmd, resources, view.drawList(SceneGpuView::DrawList::eBlend), NodeView::eShadow);
  vkCmdEndRendering(cmd);

  nvvk::cmdImageMemoryBarrier(cmd, {m_shadowMap.image, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depthRange});
}

void Rasterizer::renderBlendOnly(VkCommandBuffer cmd, Resources& resources, VkExtent2D renderExtent)
{
  // No profiler section here: see comment in renderOpaqueOnly() -- this is also called from
  // a secondary command buffer recorded once and replayed every frame.
  cmdSetCommonRasterState(cmd, m_dynamicPipeline, resources, renderExtent, m_graphicPipelineLayout, m_vertexShader,
                          m_fragmentShader, m_shadowDescPack.getSet(0), m_tlasBindings, m_pushConst.occlusionReady != 0 ? m_occWork[0].descriptor.imageView : VK_NULL_HANDLE);

  VkBool32 blendEnable  = VK_TRUE;
  VkBool32 blendDisable = VK_FALSE;
  vkCmdSetCullMode(cmd, VK_CULL_MODE_NONE);
  vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
  vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &blendEnable);
  // Twice (RasterBlendPass): the near-solid texels writing depth, then the sheer ones sorted over
  // them without, so a card's clear texels do not hide the cards behind it
  const uint32_t passOffset = uint32_t(offsetof(shaderio::RasterPushConstant, blendPass));
  const auto     setPass    = [&](int pass) {
    vkCmdPushConstants(cmd, m_graphicPipelineLayout, VK_SHADER_STAGE_ALL_GRAPHICS, passOffset, sizeof(int), &pass);
  };
  setPass(shaderio::eRasterBlendSolid);
  renderNodes(cmd, resources, m_sortedBlendNodes);
  setPass(shaderio::eRasterBlendSheer);
  vkCmdSetDepthWriteEnable(cmd, VK_FALSE);
  renderNodes(cmd, resources, m_sortedBlendNodes);
  vkCmdSetDepthWriteEnable(cmd, VK_TRUE);
  setPass(shaderio::eRasterBlendAll);

  if(resources.settings.wireframe)
  {
    m_dynamicPipeline.cmdBindShaders(cmd, {.vertex = m_vertexShader, .fragment = m_wireframeShader});
    vkCmdSetColorBlendEnableEXT(cmd, 0, 1, &blendDisable);
    vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 0.0f);
    vkCmdSetPolygonModeEXT(cmd, VK_POLYGON_MODE_LINE);
    renderNodes(cmd, resources, resources.gpuView().drawList(SceneGpuView::DrawList::eAll));
  }
}

void Rasterizer::renderRasterScene(VkCommandBuffer cmd, Resources& resources, VkExtent2D renderExtent)
{
  // Single-pass path used for scenes without transmission and for the recorded command
  // buffer route. Equivalent to renderOpaqueOnly() + renderBlendOnly() but reuses one push.
  renderOpaqueOnly(cmd, resources, renderExtent);
  renderBlendOnly(cmd, resources, renderExtent);
}

//--------------------------------------------------------------------------------------------------
// Allocate the opaque-pass color capture used by KHR_materials_transmission. We fix the size at
// OPAQUE_COLOR_SIZE x OPAQUE_COLOR_SIZE to match the Khronos reference; mip count is the full
// chain from that base. R16G16B16A16_SFLOAT keeps HDR fidelity for refracted radiance without
// the storage cost of R32_SFLOAT.
void Rasterizer::createOpaqueColorImage(Resources& resources)
{
  if(m_opaqueColorImage.image != VK_NULL_HANDLE)
    return;

  const VkExtent2D extent2D = {OPAQUE_COLOR_SIZE, OPAQUE_COLOR_SIZE};
  const uint32_t   mips     = nvvk::mipLevels(extent2D);

  VkImageCreateInfo imageInfo{
      .sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType     = VK_IMAGE_TYPE_2D,
      .format        = VK_FORMAT_R16G16B16A16_SFLOAT,
      .extent        = {extent2D.width, extent2D.height, 1},
      .mipLevels     = mips,
      .arrayLayers   = 1,
      .samples       = VK_SAMPLE_COUNT_1_BIT,
      .tiling        = VK_IMAGE_TILING_OPTIMAL,
      .usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      .sharingMode   = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };

  VkImageViewCreateInfo viewInfo{
      .sType    = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format   = imageInfo.format,
      .subresourceRange =
          {
              .aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT,
              .baseMipLevel   = 0,
              .levelCount     = mips,
              .baseArrayLayer = 0,
              .layerCount     = 1,
          },
  };

  NVVK_CHECK(resources.allocator.createImage(m_opaqueColorImage, imageInfo, viewInfo));
  resources.appMemoryTracker.track(kMemoryGlass, m_opaqueColorImage.allocation);
  NVVK_DBG_NAME(m_opaqueColorImage.image);

  // Mip-aware linear sampler: getTransmissionSample() in gltf_raster.slang selects a mip level
  // from the material roughness, and the pool's default create info leaves maxLod at 0 -- which
  // would clamp every fetch to mip 0 and silently make rough transmission mirror-sharp.
  VkSampler                 linearSampler{};
  const VkSamplerCreateInfo linearInfo{
      .sType      = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter  = VK_FILTER_LINEAR,
      .minFilter  = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .maxLod     = VK_LOD_CLAMP_NONE,
  };
  NVVK_CHECK(resources.samplerPool.acquireSampler(linearSampler, linearInfo));
  m_opaqueColorImage.descriptor.sampler = linearSampler;

  // Initial transition: UNDEFINED -> SHADER_READ_ONLY so it's safe to sample even before the
  // first capture (the shader uses opaqueColorReady = 0 to skip the sample anyway).
  VkCommandBuffer cmd{};
  nvvk::beginSingleTimeCommands(cmd, m_device, m_commandPool);
  nvvk::cmdImageMemoryBarrier(cmd, {m_opaqueColorImage.image,
                                    VK_IMAGE_LAYOUT_UNDEFINED,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}});
  nvvk::endSingleTimeCommands(cmd, m_device, m_commandPool, resources.app->getQueue(0).queue);

  m_opaqueColorImage.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

  // Write into the eTexturesHdr array at HDR_OPAQUE_INDEX. PARTIALLY_BOUND lets us touch only
  // this one slot without affecting the HDR image / BRDF LUT / sheen LUT slots.
  nvvk::WriteSetContainer write{};
  VkWriteDescriptorSet    ws = resources.descriptorBinding[0].getWriteSet(shaderio::BindingPoints::eTexturesHdr,
                                                                          resources.descriptorSet, HDR_OPAQUE_INDEX, 1U);
  write.append(ws, m_opaqueColorImage);
  vkUpdateDescriptorSets(m_device, write.size(), write.data(), 0, nullptr);
}

void Rasterizer::destroyOpaqueColorImage(Resources& resources)
{
  if(m_opaqueColorImage.image == VK_NULL_HANDLE)
    return;
  resources.samplerPool.releaseSampler(m_opaqueColorImage.descriptor.sampler);
  m_opaqueColorImage.descriptor.sampler = VK_NULL_HANDLE;
  resources.appMemoryTracker.untrack(kMemoryGlass, m_opaqueColorImage.allocation);
  resources.allocator.destroyImage(m_opaqueColorImage);
}

//--------------------------------------------------------------------------------------------------
// Bake the Charlie sheen directional-albedo LUT and wire it into the global descriptor set.
// The actual baking (allocate image + dispatch compute shader) lives in
// `nvshaders::bakeCharlieSheenLut` so any sample can share it; we just hand it the embedded
// SPIR-V and attach the resulting image to `texturesHdr[HDR_SHEEN_INDEX]`.
void Rasterizer::createSheenLut(Resources& resources)
{
  if(m_sheenLut.image != VK_NULL_HANDLE)
    return;

  // SPIR-V from the compiled `nvshaders/hdr_charlie_brdf_lut.slang` (embedded via autogen header).
  const std::span<const uint32_t> spirv(hdr_charlie_brdf_lut_slang, hdr_charlie_brdf_lut_slang_sizeInBytes / sizeof(uint32_t));

  m_sheenLut = nvshaders::bakeCharlieSheenLut(resources.allocator, resources.samplerPool, resources.app->getQueue(0), spirv);
  NVVK_DBG_NAME(m_sheenLut.image);

  // Wire the LUT into the eTexturesHdr array at HDR_SHEEN_INDEX.
  nvvk::WriteSetContainer write{};
  VkWriteDescriptorSet    ws = resources.descriptorBinding[0].getWriteSet(shaderio::BindingPoints::eTexturesHdr,
                                                                          resources.descriptorSet, HDR_SHEEN_INDEX, 1U);
  write.append(ws, m_sheenLut);
  vkUpdateDescriptorSets(m_device, write.size(), write.data(), 0, nullptr);
}

void Rasterizer::destroySheenLut(Resources& resources)
{
  if(m_sheenLut.image == VK_NULL_HANDLE)
    return;
  // Release the sampler refcount (see destroyOpaqueColorImage for why).
  resources.samplerPool.releaseSampler(m_sheenLut.descriptor.sampler);
  m_sheenLut.descriptor.sampler = VK_NULL_HANDLE;
  resources.allocator.destroyImage(m_sheenLut);
}

//--------------------------------------------------------------------------------------------------
// Resolve eImgRendered (full render-target resolution) into m_opaqueColorImage mip 0 (1024x1024)
// with linear filtering, then generate the mip chain. After this call the image is left in
// SHADER_READ_ONLY_OPTIMAL layout, ready to be sampled by the transmission pass.
void Rasterizer::captureAndMipOpaqueColor(VkCommandBuffer cmd, Resources& resources)
{
  NVVK_DBG_SCOPE(cmd);
  const uint32_t mips = m_opaqueColorImage.mipLevels;

  // Source image is whichever color sink was active during the opaque pass: the inner
  // GBuffer color (Dlss-owned, Kind::SR) when USE_DLSS=ON, else eImgRendered. Both are
  // R32G32B32A32_SFLOAT and get the same TRANSFER_SRC_OPTIMAL transition.
  VkImage    src     = resources.gBuffers.getColorImage(Resources::eImgRendered);
  VkExtent2D srcSize = resources.gBuffers.getSize();
#if defined(USE_DLSS)
  src     = m_dlss->getSrImage(Dlss::SrSlot::eColor);
  srcSize = m_dlss->getRenderSize();  // inner extent in upscale modes; equals outer in DLAA / Off.
#endif

  // Source image was last written by the opaque rendering pass; expect COLOR_ATTACHMENT_OPTIMAL
  // when the secondary rendering pass ends. Transition source to TRANSFER_SRC_OPTIMAL.
  nvvk::cmdImageMemoryBarrier(cmd, {src, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});

  // Destination: transition the entire mip chain to TRANSFER_DST_OPTIMAL.
  nvvk::cmdImageMemoryBarrier(cmd, {m_opaqueColorImage.image,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}});

  // Blit the rendered framebuffer to mip 0 of the opaque-color capture (downscale to 1024x1024).
  VkImageBlit2 region{
      .sType          = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .srcOffsets     = {{0, 0, 0}, {int32_t(srcSize.width), int32_t(srcSize.height), 1}},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .dstOffsets     = {{0, 0, 0}, {int32_t(OPAQUE_COLOR_SIZE), int32_t(OPAQUE_COLOR_SIZE), 1}},
  };
  VkBlitImageInfo2 blitInfo{
      .sType          = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
      .srcImage       = src,
      .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .dstImage       = m_opaqueColorImage.image,
      .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .regionCount    = 1,
      .pRegions       = &region,
      .filter         = VK_FILTER_LINEAR,
  };
  vkCmdBlitImage2(cmd, &blitInfo);

  // Mip 0 is now populated; nvvk::cmdGenerateMipmaps fills levels 1..mips-1. Its `currentLayout`
  // parameter is both the required input layout of mip 0 AND the layout all levels are left in on
  // exit, so passing TRANSFER_DST_OPTIMAL here means a subsequent barrier is required to reach
  // SHADER_READ_ONLY_OPTIMAL for sampling.
  if(mips > 1)
  {
    nvvk::cmdGenerateMipmaps(cmd, m_opaqueColorImage.image, {OPAQUE_COLOR_SIZE, OPAQUE_COLOR_SIZE}, mips, 1,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  }
  nvvk::cmdImageMemoryBarrier(cmd, {m_opaqueColorImage.image,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}});
  m_opaqueColorImage.descriptor.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

  // Restore the source framebuffer to COLOR_ATTACHMENT_OPTIMAL for the second rendering pass.
  nvvk::cmdImageMemoryBarrier(cmd, {src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});
}

//--------------------------------------------------------------------------------------------------
// Sort the blend (transparent) nodes back-to-front against the current view matrix.
// Sorting is done on the AABB centroid taken from the POSITION accessor's min/max attributes,
// which the scene caches once per primitive so we don't re-parse tinygltf accessors here.
// Returns true when the order changed compared to the previous frame so callers can invalidate
// any cached secondary command buffer.
//
bool Rasterizer::updateSortedBlendNodes(VkCommandBuffer cmd, Resources& resources)
{
  auto timerSection = m_profiler->cmdFrameSection(cmd, "Sorting blend nodes");

  const SceneGpuView& view = resources.gpuView();
  if(!view.hasContent())
  {
    m_sceneHasTransmission = false;
    const bool changed     = !m_sortedBlendNodes.empty();
    m_sortedBlendNodes.clear();
    return changed;
  }

  // Scene-wide query: only materials with non-zero KHR_materials_transmission need the
  // screen-space-refraction capture pass. Plain alpha-blend scenes skip the extra pass.
  m_sceneHasTransmission = view.hasTransmission();

  const std::vector<uint32_t>& blendNodes          = view.drawList(SceneGpuView::DrawList::eBlend);
  const uint64_t               shadedNodesRevision = view.drawListsRevision();
  const uint64_t               sceneGraphRevision  = view.transformsRevision();

  if(blendNodes.empty())
  {
    const bool changed = !m_sortedBlendNodes.empty();
    m_sortedBlendNodes.clear();
    // Keep the memos fresh so the next non-empty frame reseeds correctly.
    m_lastShadedNodesRevision = shadedNodesRevision;
    m_lastSceneGraphRevision  = sceneGraphRevision;
    return changed;
  }

  const glm::mat4& viewMatrix = resources.cameraManip->getViewMatrix();

  // Short-circuit: camera is stationary, blend-bucket membership is unchanged, and nothing
  // that would move a world matrix (animation step / transform edit / scene reload) happened.
  // This is the common desktop-viewer case. Cross-scene safety (new Scene instances reusing an
  // old one's starting revisions) is handled by GltfRenderer::cleanupScene() calling
  // onSceneInvalidated() before the previous Scene is destroyed.
  if(!m_sortedBlendNodes.empty() && viewMatrix == m_lastViewMatrix && shadedNodesRevision == m_lastShadedNodesRevision
     && sceneGraphRevision == m_lastSceneGraphRevision && m_sortedBlendNodes.size() == blendNodes.size())
  {
    return false;
  }

  // Reseed the persistent order whenever blend-bucket membership may have changed. Triggers:
  //  - Scene reload / setCurrentScene / mergeScene  → sceneGraphRevision bumps (traverseSceneWithVisibility).
  //  - KHR_materials_variants switch that flipped materialIDs  → sceneGraphRevision bumps.
  //  - SceneEditor::setPrimitiveMaterial                       → sceneGraphRevision bumps.
  //  - Any cache-level rebuild (e.g. material bucket key flip) → shadedNodesRevision bumps.
  //  - A size mismatch (defensive).
  if(shadedNodesRevision != m_lastShadedNodesRevision || sceneGraphRevision != m_lastSceneGraphRevision
     || m_sortedBlendNodes.size() != blendNodes.size())
  {
    m_sortedBlendNodes.assign(blendNodes.begin(), blendNodes.end());
  }

  // Row 2 of viewMatrix pulls the view-space Z coordinate out of a vec4 via a single dot product.
  // In glm's column-major layout row r, column c lives at viewMatrix[c][r].
  const glm::vec4 viewRow2{viewMatrix[0][2], viewMatrix[1][2], viewMatrix[2][2], viewMatrix[3][2]};

  std::vector<float> depths(m_sortedBlendNodes.size());
  for(size_t i = 0; i < m_sortedBlendNodes.size(); ++i)
  {
    const std::optional<glm::vec3> centre = view.worldCentre(m_sortedBlendNodes[i]);
    if(!centre)
    {
      depths[i] = 0.f;
      continue;
    }
    const glm::vec4 centerWS(*centre, 1.f);
    // Right-handed view: -Z is forward, so more-negative VS-Z = further. Negate so larger depth
    // = further and the back-to-front order is "descending by depth".
    depths[i] = -glm::dot(viewRow2, centerWS);
  }

  // Insertion sort (descending). Skips all work when the input is already sorted; records a
  // local `changed` flag as soon as any element actually moves, so we avoid the old full-vector
  // comparison against a separate "last frame" copy.
  bool changed = false;
  for(size_t i = 1; i < m_sortedBlendNodes.size(); ++i)
  {
    const float    keyDepth = depths[i];
    const uint32_t keyNode  = m_sortedBlendNodes[i];
    size_t         j        = i;
    while(j > 0 && depths[j - 1] < keyDepth)
    {
      depths[j]             = depths[j - 1];
      m_sortedBlendNodes[j] = m_sortedBlendNodes[j - 1];
      --j;
    }
    if(j != i)
    {
      depths[j]             = keyDepth;
      m_sortedBlendNodes[j] = keyNode;
      changed               = true;
    }
  }

  m_lastViewMatrix          = viewMatrix;
  m_lastShadedNodesRevision = shadedNodesRevision;
  m_lastSceneGraphRevision  = sceneGraphRevision;
  return changed;
}

//--------------------------------------------------------------------------------------------------
// Raster commands are recorded to be replayed, this allocates that command buffer
//
void Rasterizer::createRecordCommandBuffer()
{
  VkCommandBufferAllocateInfo alloc_info{
      .sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool        = m_commandPool,
      .level              = VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      .commandBufferCount = 1,
  };
  vkAllocateCommandBuffers(m_device, &alloc_info, &m_recordedSceneCmd);
}

//--------------------------------------------------------------------------------------------------
// Free the raster recorded command buffer without stalling the queue.
//
// The secondary command buffer may still be referenced by an in-flight primary. Instead of
// draining the queue with vkQueueWaitIdle (which used to fire every time the transparent draw
// order flipped, the wireframe toggle changed, or a shader recompile landed), we hand the free
// to Application::submitResourceFree() -- it runs the closure after the current frame-in-flight
// slot comes back around, which is guaranteed to be past any work that referenced this buffer.
//
void Rasterizer::freeRecordCommandBuffer(Resources& resources)
{
  if(m_recordedSceneCmd == VK_NULL_HANDLE)
    return;

  VkDevice        device   = m_device;
  VkCommandPool   pool     = m_commandPool;
  VkCommandBuffer freedCmd = m_recordedSceneCmd;
  resources.app->submitResourceFree([device, pool, freedCmd]() { vkFreeCommandBuffers(device, pool, 1, &freedCmd); });
  m_recordedSceneCmd = VK_NULL_HANDLE;
}

//--------------------------------------------------------------------------------------------------
// Drop all Scene-tied state. Called from GltfRenderer::cleanupScene() before the current
// scene is destroyed so the next rendered frame doesn't accidentally reuse
// stale render-node indices or short-circuit memos from the previous Scene. Also frees the
// recorded secondary command buffer since it baked draws from the outgoing Scene.
//
void Rasterizer::onSceneInvalidated(Resources& resources)
{
  freeRecordCommandBuffer(resources);
  m_giProbes.clear();  // they hold the outgoing scene's light
  m_occFrame                = 0;
  m_texturesCame            = false;
  m_sortedBlendNodes.clear();
  m_lastViewMatrix          = glm::mat4(0.f);
  m_lastShadedNodesRevision = 0;
  m_lastSceneGraphRevision  = 0;
#if defined(USE_DLSS)
  // Mirror PathTracer::onSceneInvalidated(): drop DLSS-SR/DLAA temporal history so the new
  // scene's first frames don't ghost in pixels from the outgoing scene.
  m_dlss->notifyReset();
#endif
}

void Rasterizer::notifyDlssContentReset(Resources& /*resources*/)
{
#if defined(USE_DLSS)
  // Material/light appearance change (e.g. KHR_interactivity texture-transform pointer/set) isn't
  // describable by motion vectors - discard DLSS-SR/DLAA temporal history so the new content
  // doesn't blend with stale history at the same screen location. See docs/denoising.md.
  m_dlss->notifyReset();
#endif
}
