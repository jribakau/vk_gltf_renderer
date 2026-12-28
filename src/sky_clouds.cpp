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

//
// SkyClouds -- see sky_clouds.hpp for what this class is for, and shaders/sky_clouds.h.slang for
// what the clouds are.
//
// Memory: the noise is 2.4 MB (shape 128^3 and detail 32^3 of R8, the weather 512^2 and turbulence
// 128^2 of RGBA8), the cloud image 43 MB with its mips (kCloudImageSize of RGBA16F), the raw image
// the filter reads 32 MB, the view image 32 MB (CLOUD_VIEW_CAPACITY square), the preview 2 MB, the two
// follow images 32 MB each, the march's depth 8 MB (the depth images are 128 KB each) and the shadow
// image half a megabyte. All of it is
// allocated at init, clouds or none, because the images are bound to the path tracer and the bake
// either way.
//

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

#include <nvutils/logger.hpp>
#include <nvutils/timers.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/commands.hpp>
#include <nvvk/compute_pipeline.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/mipmaps.hpp>

#include "resources.hpp"
#include "sky_clouds.hpp"

// The cloud model's arithmetic, compiled here too for the parameter block it builds. It includes
// nothing and declares no namespace of its own, so it takes shaderio's, where the Slang-named vector
// types, lerp and SkyCloudsParameters live.
namespace shaderio {
#include "shaders/sky_clouds.h.slang"
}  // namespace shaderio

namespace {

constexpr const char* kMemoryCategory = "Sky clouds";

nvvk::Image createImage(Resources&           res,
                        VkExtent3D           extent,
                        VkFormat             format,
                        uint32_t             mipLevels,
                        VkSamplerAddressMode addressV,
                        const char*          debugName,
                        VkSamplerAddressMode addressU = VK_SAMPLER_ADDRESS_MODE_REPEAT)
{
  const bool is3D = extent.depth > 1;

  VkImageCreateInfo imageInfo = DEFAULT_VkImageCreateInfo;
  imageInfo.imageType         = is3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
  imageInfo.extent            = extent;
  imageInfo.format            = format;
  imageInfo.mipLevels         = mipLevels;
  imageInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

  VkImageViewCreateInfo viewInfo       = DEFAULT_VkImageViewCreateInfo;
  viewInfo.viewType                    = is3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
  viewInfo.subresourceRange.levelCount = mipLevels;

  nvvk::Image image;
  NVVK_CHECK(res.allocator.createImage(image, imageInfo, viewInfo));
  res.appMemoryTracker.track(kMemoryCategory, image.allocation);
  nvvk::DebugUtil::getInstance().setObjectName(image.image, debugName);

  // The noise tiles on every axis; the cloud images wrap round the horizon and stop at the zenith
  // and the horizon rows, which is what `addressV` says for them. The view image stops on both.
  const VkSamplerCreateInfo samplerInfo{
      .sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter    = VK_FILTER_LINEAR,
      .minFilter    = VK_FILTER_LINEAR,
      .mipmapMode   = VK_SAMPLER_MIPMAP_MODE_LINEAR,
      .addressModeU = addressU,
      .addressModeV = addressV,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .maxLod       = VK_LOD_CLAMP_NONE,
  };
  NVVK_CHECK(res.samplerPool.acquireSampler(image.descriptor.sampler, samplerInfo));

  // GENERAL for life: written as storage, sampled after, the one layout legal for both.
  image.descriptor.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
  return image;
}

VkImageView createLevelView(VkDevice device, const nvvk::Image& image, VkFormat format, bool is3D = false)
{
  VkImageViewCreateInfo viewInfo = DEFAULT_VkImageViewCreateInfo;
  viewInfo.viewType              = is3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
  viewInfo.image                 = image.image;
  viewInfo.format                = format;
  viewInfo.subresourceRange      = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  VkImageView view               = VK_NULL_HANDLE;
  NVVK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &view));
  return view;
}

void destroyImage(Resources& res, nvvk::Image& image)
{
  if(image.descriptor.sampler != VK_NULL_HANDLE)
    res.samplerPool.releaseSampler(image.descriptor.sampler);
  res.appMemoryTracker.untrack(kMemoryCategory, image.allocation);
  res.allocator.destroyImage(image);
  image = {};
}

VkPipeline createComputePipeline(VkDevice device, VkPipelineLayout layout, std::span<const uint32_t> spirv, const char* entryPoint)
{
  VkShaderModuleCreateInfo moduleInfo{
      .sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = spirv.size_bytes(),
      .pCode    = spirv.data(),
  };
  VkPipelineShaderStageCreateInfo stageInfo{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stageInfo.pName = entryPoint;
  stageInfo.pNext = &moduleInfo;

  VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipelineInfo.layout = layout;
  pipelineInfo.stage  = stageInfo;
  VkPipeline pipeline = VK_NULL_HANDLE;
  NVVK_CHECK(vkCreateComputePipelines(device, {}, 1, &pipelineInfo, nullptr, &pipeline));
  return pipeline;
}

uint32_t groups(uint32_t size, uint32_t workgroup)
{
  return (size + workgroup - 1) / workgroup;
}

// A volume's mip chain, each level blitted from the one above: nvvk's helper is for 2D images. The
// volume stays in GENERAL, which a blit may read and write.
void generateMipmaps3D(VkCommandBuffer cmd, VkImage image, uint32_t size, uint32_t levels)
{
  for(uint32_t level = 1; level < levels; ++level)
  {
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
    const int32_t     src = int32_t(std::max(size >> (level - 1), 1U));
    const int32_t     dst = int32_t(std::max(size >> level, 1U));
    const VkImageBlit blit{
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1},
        .srcOffsets     = {{0, 0, 0}, {src, src, src}},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1},
        .dstOffsets     = {{0, 0, 0}, {dst, dst, dst}},
    };
    vkCmdBlitImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, image, VK_IMAGE_LAYOUT_GENERAL, 1, &blit, VK_FILTER_LINEAR);
  }
}

void clearImage(VkCommandBuffer cmd, const nvvk::Image& image, const VkClearColorValue& clear = {.float32 = {0.0F, 0.0F, 0.0F, 1.0F}})
{
  const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1};
  vkCmdClearColorImage(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &range);
}

}  // namespace

// Marches a texel of the view image. Its texels are a pixel each, where the sky image's are several,
// so fewer do: the noise they leave is a pixel's grain, which the filter averages as it does the sky
// image's.
constexpr int kViewSamples = 4;
// ... and of the sky image that follows the camera: it is what a camera in motion sees, its frames
// drawn from fewer pixels than they show, and a quarter of the sky bake's eight is a quarter of its time.
constexpr int kFollowSamples = 2;
// A depth image where no bake has written: no cloud anywhere, so nothing a camera's place shifts.
const VkClearColorValue kNoDepth{.float32 = {shaderio::CLOUD_NO_DEPTH, 0.0F, 0.0F, 0.0F}};
// The shadow image under a clear sky: the sun everywhere.
const VkClearColorValue kNoShadow{.float32 = {1.0F, 0.0F, 0.0F, 0.0F}};

// The bake's sets: the full image's, the preview's and the view image's, then the follow images'.
constexpr uint32_t kFollowSet = 3;
constexpr uint32_t kBakeSets  = 5;

glm::vec2 cloudSeedOffsetKm(uint32_t seed)
{
  // The golden ratio's and the silver ratio's fractions, so successive seeds land far apart and
  // never on a multiple of the noise's periods. Within 5000 km, where a float still resolves the
  // detail noise's texels.
  const double a = std::fmod(double(seed) * 0.6180339887498949, 1.0);
  const double b = std::fmod(double(seed) * 0.4142135623730950, 1.0);
  return {float(a * 5000.0), float(b * 5000.0)};
}

float cloudSunlitGround(const SkyCloudsSettings& settings)
{
  return shaderio::cloudSunlitAirOfTiers(settings.coverage, settings.midCoverage, settings.highCoverage);
}

shaderio::SkyCloudsParameters cloudBakeParameters(const SkyCloudsSettings& settings, bool preview)
{
  shaderio::SkyCloudsParameters p =
      shaderio::cloudWithQuality(shaderio::cloudSkyParameters(settings.coverage, settings.thicknessKm, settings.type,
                                                              settings.midCoverage, settings.highCoverage),
                                 preview);
  // The arrangement moves the weather map under the observer, and the billows within it.
  const glm::vec2 offset = cloudSeedOffsetKm(settings.seed);
  p.weatherOffset        = offset;
  p.shapeOffset          = glm::fract(glm::vec3(offset.x, 0.0F, offset.y) / shaderio::CLOUD_SHAPE_PERIOD);
  // a planet's are a model's, and lie round it
  if(settings.worldRadiusKm > 0.0F)
  {
    p            = shaderio::cloudScaled(p, settings.scale);
    p.worldScale = settings.scale;
  }
  return p;
}

namespace {

// What a bake from `anchor` pushes of its place: its height, the land it stands on (a level land's),
// the march's frame (a planet's), and the sun in that frame
struct Placed
{
  float     altitude;
  glm::vec2 land;
  glm::vec4 frame;
  glm::vec3 sun;
};

Placed placed(const SkyCloudAnchor& anchor, const SkyCloudsSettings& settings, const glm::vec3& sun, const glm::quat& turn)
{
  if(settings.worldRadiusKm <= 0.0F)
    return {anchor.altitude, anchor.land, glm::vec4(0.0F, 0.0F, 0.0F, 1.0F), sun};
  // the anchor is a point among the clouds, and the sun stands where it does among them as turned
  const glm::quat frame = cloudAnchorFrame(anchor, settings.worldRadiusKm);
  return {cloudAnchorHeight(anchor, settings.worldRadiusKm), glm::vec2(0.0F), glm::vec4(frame.x, frame.y, frame.z, frame.w),
          glm::conjugate(frame) * (glm::conjugate(turn) * sun)};
}

// The scene's origin, `altitudeKm` above the surface, under the clouds as the wind has carried them
// (`driftKm` over a level land, `turn` round a planet).
SkyCloudAnchor originUnder(const SkyCloudsSettings& settings, const glm::vec2& driftKm, const glm::quat& turn, float altitudeKm)
{
  if(settings.worldRadiusKm <= 0.0F)
    return {.land = -driftKm, .altitude = altitudeKm};
  return cloudAnchorAt(glm::conjugate(turn) * glm::vec3(0.0F, settings.worldRadiusKm + altitudeKm, 0.0F), settings.worldRadiusKm);
}

}  // namespace

void SkyClouds::init(Resources& res, const Shaders& shaders, VkDescriptorSetLayout brunetonSetLayout, VkDescriptorSet brunetonSet)
{
  assert(!m_initialized && "init called twice");
  m_device      = res.allocator.getDevice();
  m_brunetonSet = brunetonSet;

  const VkCommandPoolCreateInfo poolInfo{
      .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
      .queueFamilyIndex = res.app->getQueue(0).familyIndex,
  };
  NVVK_CHECK(vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_transientCmdPool));
  NVVK_DBG_NAME(m_transientCmdPool);

  // Device-local and written by record() through the command buffer: a preview is recorded while
  // earlier frames may still be running an earlier bake that reads it.
  static_assert(sizeof(shaderio::SkyCloudsParameters) % 4 == 0 && sizeof(shaderio::SkyCloudsParameters) <= 65536, "vkCmdUpdateBuffer limits");
  // every device takes 128 bytes of push constants; the bake's shaftsLand sits 8-aligned
  static_assert(sizeof(shaderio::SkyCloudsPushConstant) <= 128, "the bake's push constants");
  static_assert(offsetof(shaderio::SkyCloudsPushConstant, shaftsLand) % 8 == 0, "a float2 a shader reads 8-aligned");
  NVVK_CHECK(res.allocator.createBuffer(m_paramsBuf, sizeof(shaderio::SkyCloudsParameters),
                                        VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT));
  NVVK_DBG_NAME(m_paramsBuf.buffer);
  // Written and read by the bakes alone: airMain measures, the bake's march and the environment
  // bake (through its address) read, each behind a barrier.
  NVVK_CHECK(res.allocator.createBuffer(m_airBuf, 2 * sizeof(float),
                                        VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT));
  NVVK_DBG_NAME(m_airBuf.buffer);

  createImages(res);
  createPipelines(shaders, brunetonSetLayout);
  writeDescriptors();
  generateNoise(res);
  m_initialized = true;
}

void SkyClouds::deinit(Resources& res)
{
  if(!m_initialized)
    return;
  vkDestroyImageView(m_device, m_shapeStorageView, nullptr);
  vkDestroyImageView(m_device, m_detailStorageView, nullptr);
  vkDestroyImageView(m_device, m_weatherStorageView, nullptr);
  vkDestroyImageView(m_device, m_cloudStorageView, nullptr);
  for(nvvk::Image* image : images())
    if(image->image != VK_NULL_HANDLE)  // (not away)
      destroyImage(res, *image);
  res.allocator.destroyBuffer(m_paramsBuf);
  res.allocator.destroyBuffer(m_airBuf);
  for(VkPipeline pipeline :
      {m_shapePipeline, m_detailPipeline, m_weatherPipeline, m_turbulencePipeline, m_bakePipeline, m_filterPipeline, m_airPipeline,
       m_airShadePipeline, m_depthPipeline, m_shadowPipeline, m_shaftsPipeline})
    vkDestroyPipeline(m_device, pipeline, nullptr);
  vkDestroyPipelineLayout(m_device, m_noiseLayout, nullptr);
  vkDestroyPipelineLayout(m_device, m_bakeLayout, nullptr);
  m_noisePack.deinit();
  m_bakePack.deinit();
  m_runtimePack.deinit();
  vkDestroyCommandPool(m_device, m_transientCmdPool, nullptr);
  m_initialized = false;
}

void SkyClouds::createImages(Resources& res)
{
  constexpr VkSamplerAddressMode kRepeat = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  constexpr VkSamplerAddressMode kClamp  = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  m_weatherMips = nvvk::mipLevels(VkExtent2D{CLOUD_WEATHER_SIZE, CLOUD_WEATHER_SIZE});
  m_imageMips   = nvvk::mipLevels(kCloudImageSize);
  m_shapeMips   = nvvk::mipLevels(uint32_t(CLOUD_SHAPE_NOISE_SIZE));
  m_detailMips  = nvvk::mipLevels(uint32_t(CLOUD_DETAIL_NOISE_SIZE));

  m_shapeNoise  = createImage(res, {CLOUD_SHAPE_NOISE_SIZE, CLOUD_SHAPE_NOISE_SIZE, CLOUD_SHAPE_NOISE_SIZE}, VK_FORMAT_R8_UNORM,
                              m_shapeMips, kRepeat, "SkyClouds::shapeNoise");
  m_detailNoise = createImage(res, {CLOUD_DETAIL_NOISE_SIZE, CLOUD_DETAIL_NOISE_SIZE, CLOUD_DETAIL_NOISE_SIZE}, VK_FORMAT_R8_UNORM,
                              m_detailMips, kRepeat, "SkyClouds::detailNoise");
  m_weatherNoise = createImage(res, {CLOUD_WEATHER_SIZE, CLOUD_WEATHER_SIZE, 1}, VK_FORMAT_R8G8B8A8_UNORM, m_weatherMips, kRepeat,
                               "SkyClouds::weatherNoise");
  m_turbulenceNoise = createImage(res, {CLOUD_TURBULENCE_SIZE, CLOUD_TURBULENCE_SIZE, 1}, VK_FORMAT_R8G8B8A8_UNORM, 1, kRepeat,
                                  "SkyClouds::turbulenceNoise");
  m_cloudImage = createImage(res, {kCloudImageSize.width, kCloudImageSize.height, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, m_imageMips,
                             kClamp, "SkyClouds::image");
  m_previewImage = createImage(res, {kCloudPreviewSize.width, kCloudPreviewSize.height, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, 1, kClamp,
                               "SkyClouds::preview");
  m_rawImage = createImage(res, {kCloudImageSize.width, kCloudImageSize.height, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, 1, kClamp,
                           "SkyClouds::raw");
  m_viewImage = createImage(res, {CLOUD_VIEW_CAPACITY, CLOUD_VIEW_CAPACITY, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, 1, kClamp,
                            "SkyClouds::view", kClamp);
  for(nvvk::Image& image : m_followImages)
    image = createImage(res, {kCloudImageSize.width, kCloudImageSize.height, 1}, VK_FORMAT_R16G16B16A16_SFLOAT, 1, kClamp, "SkyClouds::follow");
  m_rawDepth = createImage(res, {kCloudImageSize.width, kCloudImageSize.height, 1}, VK_FORMAT_R16_SFLOAT, 1, kClamp, "SkyClouds::rawDepth");
  for(nvvk::Image& image : m_depthImages)
    image = createImage(res, {CLOUD_DEPTH_WIDTH, CLOUD_DEPTH_HEIGHT, 1}, VK_FORMAT_R16_SFLOAT, 1, kClamp, "SkyClouds::depth");
  m_shadowImage = createImage(res, {CLOUD_SHADOW_SIZE, CLOUD_SHADOW_SIZE, 1}, VK_FORMAT_R16_SFLOAT, 1, kClamp, "SkyClouds::shadow", kClamp);
  m_shaftsImage = createImage(res, {CLOUD_SHAFTS_SIZE, CLOUD_SHAFTS_SIZE, 1}, VK_FORMAT_R16_SFLOAT, 1, kClamp, "SkyClouds::shafts", kClamp);

  m_shapeStorageView   = createLevelView(m_device, m_shapeNoise, VK_FORMAT_R8_UNORM, true);
  m_detailStorageView  = createLevelView(m_device, m_detailNoise, VK_FORMAT_R8_UNORM, true);
  m_weatherStorageView = createLevelView(m_device, m_weatherNoise, VK_FORMAT_R8G8B8A8_UNORM);
  m_cloudStorageView   = createLevelView(m_device, m_cloudImage, VK_FORMAT_R16G16B16A16_SFLOAT);
}

void SkyClouds::createPipelines(const Shaders& shaders, VkDescriptorSetLayout brunetonSetLayout)
{
  // Noise: four storage textures, written once.
  {
    using B = shaderio::SkyCloudsNoiseBindings;
    nvvk::DescriptorBindings bindings;
    for(uint32_t b : {uint32_t(B::eCloudNoiseShape), uint32_t(B::eCloudNoiseDetail), uint32_t(B::eCloudNoiseWeather),
                      uint32_t(B::eCloudNoiseTurbulence)})
      bindings.addBinding(b, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    NVVK_CHECK(m_noisePack.init(bindings, m_device, 1));
    NVVK_DBG_NAME(m_noisePack.getLayout());
    NVVK_CHECK(nvvk::createPipelineLayout(m_device, &m_noiseLayout, {m_noisePack.getLayout()}, {}));
    NVVK_DBG_NAME(m_noiseLayout);
    m_shapePipeline      = createComputePipeline(m_device, m_noiseLayout, shaders.noise, "shapeMain");
    m_detailPipeline     = createComputePipeline(m_device, m_noiseLayout, shaders.noise, "detailMain");
    m_weatherPipeline    = createComputePipeline(m_device, m_noiseLayout, shaders.noise, "weatherMain");
    m_turbulencePipeline = createComputePipeline(m_device, m_noiseLayout, shaders.noise, "turbulenceMain");
  }

  // Bake: the image out, the noise and the parameters in; set 1 is SkyBruneton's. Five sets of the
  // one layout, the full image's, the preview's, the view image's and the two follow images', which
  // differ only in the images written: the settled march writes the raw image, which the filter (the
  // same layout) reads into the cloud image's first level, the view image or a follow image; a
  // drag's preview is written as it is. A march of the sky image or a follow image also writes how
  // far its clouds are, which depthMain makes that image's depth image of.
  {
    using B = shaderio::SkyCloudsBakeBindings;
    nvvk::DescriptorBindings bindings;
    bindings.addBinding(B::eCloudBakeOut, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    for(uint32_t b : {uint32_t(B::eCloudBakeShape), uint32_t(B::eCloudBakeDetail), uint32_t(B::eCloudBakeWeather),
                      uint32_t(B::eCloudBakeTurbulence)})
      bindings.addBinding(b, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeParams, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeFiltered, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeAir, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeDepthRaw, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeShadow, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(B::eCloudBakeShafts, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    NVVK_CHECK(m_bakePack.init(bindings, m_device, kBakeSets));
    NVVK_DBG_NAME(m_bakePack.getLayout());

    const VkPushConstantRange pushRange{.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(shaderio::SkyCloudsPushConstant)};
    NVVK_CHECK(nvvk::createPipelineLayout(m_device, &m_bakeLayout, {m_bakePack.getLayout(), brunetonSetLayout}, {pushRange}));
    NVVK_DBG_NAME(m_bakeLayout);
    m_bakePipeline   = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "main");
    m_filterPipeline = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "filterMain");
    m_airPipeline      = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "airMain");
    m_airShadePipeline = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "airShadeMain");
    m_depthPipeline    = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "depthMain");
    m_shadowPipeline   = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "shadowMain");
    m_shaftsPipeline   = createComputePipeline(m_device, m_bakeLayout, shaders.bake, "shaftsMain");
  }

  // Runtime: the images, for the environment bake and the path tracer.
  {
    nvvk::DescriptorBindings bindings;
    bindings.addBinding(CLOUD_IMAGE_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_PREVIEW_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_VIEW_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_FOLLOW_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_DEPTH_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_SHADOW_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
    bindings.addBinding(CLOUD_SHAFTS_BINDING, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_ALL);
    NVVK_CHECK(m_runtimePack.init(bindings, m_device, 2));  // (the second: setStandIn)
    NVVK_DBG_NAME(m_runtimePack.getLayout());
  }
}

// All the sets name the images, which are others once they have been away
void SkyClouds::writeDescriptors()
{
  {
    using B = shaderio::SkyCloudsNoiseBindings;
    nvvk::WriteSetContainer writes;
    writes.append(m_noisePack.makeWrite(B::eCloudNoiseShape), m_shapeStorageView, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_noisePack.makeWrite(B::eCloudNoiseDetail), m_detailStorageView, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_noisePack.makeWrite(B::eCloudNoiseWeather), m_weatherStorageView, VK_IMAGE_LAYOUT_GENERAL);
    writes.append(m_noisePack.makeWrite(B::eCloudNoiseTurbulence), m_turbulenceNoise);
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
  }
  {
    using B = shaderio::SkyCloudsBakeBindings;
    nvvk::WriteSetContainer writes;
    writes.append(m_bakePack.makeWrite(B::eCloudBakeOut, 0), m_rawImage);
    writes.append(m_bakePack.makeWrite(B::eCloudBakeOut, 1), m_previewImage);
    writes.append(m_bakePack.makeWrite(B::eCloudBakeOut, 2), m_rawImage);
    writes.append(m_bakePack.makeWrite(B::eCloudBakeFiltered, 2), m_viewImage);
    for(uint32_t i = 0; i < 2; ++i)
    {
      writes.append(m_bakePack.makeWrite(B::eCloudBakeOut, kFollowSet + i), m_rawImage);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeFiltered, kFollowSet + i), m_followImages[i]);
    }
    for(uint32_t set = 0; set < kBakeSets; ++set)
    {
      // the depth image a set's bake makes: the sky image's, or a follow image's (the preview and
      // the view image make none, and are bound the sky image's for the layout's sake)
      writes.append(m_bakePack.makeWrite(B::eCloudBakeDepthRaw, set), m_rawDepth);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeShadow, set), m_shadowImage);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeShafts, set), m_shaftsImage);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeDepth, set), m_depthImages[set >= kFollowSet ? 1 + set - kFollowSet : 0]);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeShape, set), m_shapeNoise);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeDetail, set), m_detailNoise);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeWeather, set), m_weatherNoise);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeTurbulence, set), m_turbulenceNoise);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeParams, set), m_paramsBuf);
      writes.append(m_bakePack.makeWrite(B::eCloudBakeAir, set), m_airBuf);
      if(set < 2)
        writes.append(m_bakePack.makeWrite(B::eCloudBakeFiltered, set), m_cloudStorageView, VK_IMAGE_LAYOUT_GENERAL);
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
  }
  {
    nvvk::WriteSetContainer writes;
    writes.append(m_runtimePack.makeWrite(CLOUD_IMAGE_BINDING), m_cloudImage);
    writes.append(m_runtimePack.makeWrite(CLOUD_PREVIEW_BINDING), m_previewImage);
    writes.append(m_runtimePack.makeWrite(CLOUD_VIEW_BINDING), m_viewImage);
    for(uint32_t i = 0; i < 2; ++i)
      writes.append(m_runtimePack.makeWrite(CLOUD_FOLLOW_BINDING, 0, i), m_followImages[i]);
    for(uint32_t i = 0; i < 3; ++i)
      writes.append(m_runtimePack.makeWrite(CLOUD_DEPTH_BINDING, 0, i), m_depthImages[i]);
    writes.append(m_runtimePack.makeWrite(CLOUD_SHADOW_BINDING), m_shadowImage);
    writes.append(m_runtimePack.makeWrite(CLOUD_SHAFTS_BINDING), m_shaftsImage);
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
  }
}

std::vector<nvvk::Image*> SkyClouds::images()
{
  return {&m_shapeNoise, &m_detailNoise, &m_weatherNoise, &m_turbulenceNoise, &m_cloudImage, &m_previewImage, &m_rawImage, &m_viewImage, &m_followImages[0],
          &m_followImages[1], &m_rawDepth, &m_depthImages[0], &m_depthImages[1], &m_depthImages[2], &m_shadowImage, &m_shaftsImage};
}

void SkyClouds::letGo(Resources& res)
{
  for(VkImageView* view : {&m_shapeStorageView, &m_detailStorageView, &m_weatherStorageView, &m_cloudStorageView})
    res.app->submitResourceFree([device = m_device, old = std::exchange(*view, VK_NULL_HANDLE)] { vkDestroyImageView(device, old, nullptr); });
  for(nvvk::Image* image : images())
  {
    res.appMemoryTracker.untrack(kMemoryCategory, image->allocation);
    res.app->submitResourceFree([&res, old = std::exchange(*image, {})]() mutable {
      res.samplerPool.releaseSampler(old.descriptor.sampler);
      res.allocator.destroyImage(old);
    });
  }
}

void SkyClouds::makeAgain(VkCommandBuffer cmd, Resources& res)
{
  createImages(res);
  writeDescriptors();
  for(const nvvk::Image* image : images())
    nvvk::cmdImageMemoryBarrier(cmd, {image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL});
}

void SkyClouds::setStandIn(const nvvk::Image& flat)
{
  nvvk::WriteSetContainer writes;
  for(const uint32_t binding : {CLOUD_IMAGE_BINDING, CLOUD_PREVIEW_BINDING, CLOUD_VIEW_BINDING, CLOUD_SHADOW_BINDING, CLOUD_SHAFTS_BINDING})
    writes.append(m_runtimePack.makeWrite(binding, 1), flat);
  for(uint32_t i = 0; i < 2; ++i)
    writes.append(m_runtimePack.makeWrite(CLOUD_FOLLOW_BINDING, 1, i), flat);
  for(uint32_t i = 0; i < 3; ++i)
    writes.append(m_runtimePack.makeWrite(CLOUD_DEPTH_BINDING, 1, i), flat);
  vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void SkyClouds::generateNoise(Resources& res)
{
  nvutils::ScopedTimer st("SkyClouds::generateNoise");
  VkCommandBuffer      cmd = VK_NULL_HANDLE;
  NVVK_CHECK(nvvk::beginSingleTimeCommands(cmd, m_device, m_transientCmdPool));

  for(const nvvk::Image* image : images())
    nvvk::cmdImageMemoryBarrier(cmd, {image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL});

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_noiseLayout, 0, 1, m_noisePack.getSetPtr(), 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_shapePipeline);
  vkCmdDispatch(cmd, groups(CLOUD_SHAPE_NOISE_SIZE, 4), groups(CLOUD_SHAPE_NOISE_SIZE, 4), groups(CLOUD_SHAPE_NOISE_SIZE, 4));
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_detailPipeline);
  vkCmdDispatch(cmd, groups(CLOUD_DETAIL_NOISE_SIZE, 4), groups(CLOUD_DETAIL_NOISE_SIZE, 4), groups(CLOUD_DETAIL_NOISE_SIZE, 4));
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_weatherPipeline);
  vkCmdDispatch(cmd, groups(CLOUD_WEATHER_SIZE, CLOUD_WORKGROUP_SIZE), groups(CLOUD_WEATHER_SIZE, CLOUD_WORKGROUP_SIZE), 1);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_turbulencePipeline);
  vkCmdDispatch(cmd, groups(CLOUD_TURBULENCE_SIZE, CLOUD_WORKGROUP_SIZE), groups(CLOUD_TURBULENCE_SIZE, CLOUD_WORKGROUP_SIZE), 1);

  // takram samples the weather map at a level by distance, and the bake the volumes (noiseLod in
  // sky_clouds_bake.slang): their chains, from the levels just written.
  nvvk::cmdGenerateMipmaps(cmd, m_weatherNoise.image, {CLOUD_WEATHER_SIZE, CLOUD_WEATHER_SIZE}, m_weatherMips, 1, VK_IMAGE_LAYOUT_GENERAL);
  generateMipmaps3D(cmd, m_shapeNoise.image, CLOUD_SHAPE_NOISE_SIZE, m_shapeMips);
  generateMipmaps3D(cmd, m_detailNoise.image, CLOUD_DETAIL_NOISE_SIZE, m_detailMips);

  // The images start clear, so a sky with no clouds is the sky before any bake runs. The view image's
  // texels past a bake's part are read by the filtering at its edges, and must hold a number.
  clearImage(cmd, m_cloudImage);
  clearImage(cmd, m_previewImage);
  clearImage(cmd, m_viewImage);
  for(const nvvk::Image& image : m_followImages)
    clearImage(cmd, image);
  for(const nvvk::Image& image : m_depthImages)
    clearImage(cmd, image, kNoDepth);
  clearImage(cmd, m_shadowImage, kNoShadow);
  m_imageClear     = true;
  m_showingPreview = false;

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
  NVVK_CHECK(nvvk::endSingleTimeCommands(cmd, m_device, m_transientCmdPool, res.app->getQueue(0).queue));
}

void SkyClouds::withAirLights(shaderio::SkyCloudsParameters& params, bool current) const
{
  const auto& toward = current ? m_airToward : m_bakedAirToward;
  const auto& light  = current ? m_airLight : m_bakedAirLight;
  const int   count  = current ? m_airCount : m_bakedAirCount;
  // the bodies stand where they do among the clouds as turned (placed() turns the sun so)
  const bool world = m_settings.worldRadiusKm > 0.0F;
  params.airCount  = world ? count : 0;
  for(size_t i = 0; i < WORLD_AIR_MAX; i++)
  {
    params.airToward[i] = glm::vec4(world ? glm::conjugate(m_turn) * toward[i] : toward[i], 0.0F);
    params.airLight[i]  = glm::vec4(light[i], 0.0F);
  }
}

void SkyClouds::record(VkCommandBuffer cmd, const glm::vec3& sunDirection, float observerAltitudeKm, bool preview)
{
  assert(m_initialized && "init must be called first");
  if(!hasClouds() && m_imageClear && !m_showingPreview)
    return;  // nothing to bake, and the image the readers look at already says so

  // Frames still in flight may be reading the last bake, and its parameters; overwriting them needs
  // those frames done, which an execution dependency alone gives.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);

  // What a view bake repeats: a full bake's clouds, sun and observer. Any bake leaves the view image
  // behind, until a view bake catches it up.
  ++m_generation;
  if(!preview)
  {
    m_bakedSettings = m_settings;
    m_bakedSun      = sunDirection;
    m_bakedAirToward = m_airToward;
    m_bakedAirLight  = m_airLight;
    m_bakedAirCount  = m_airCount;
    m_bakedAltitude = observerAltitudeKm;
    m_bakedClouds   = hasClouds();
    m_bakedBaseKm   = m_bakedClouds ? cloudBakeParameters(m_settings, false).minHeight : 0.0F;
    // the readers take the sky image again, from the scene's origin, whatever followed the camera:
    // where the origin is under the clouds as they have drifted
    m_follow.reset(originUnder(m_settings, m_drift, m_turn, observerAltitudeKm));
  }
  m_shadowDrift = m_drift;
  m_shadowTurn  = m_turn;
  if(!hasClouds())
  {
    clearImage(cmd, m_cloudImage);
    clearImage(cmd, m_depthImages[0], kNoDepth);
    clearImage(cmd, m_shadowImage, kNoShadow);
    clearImage(cmd, m_shaftsImage, kNoShadow);
    m_imageClear     = true;
    m_showingPreview = false;
    m_bakedClouds    = false;
  }
  else
  {
    shaderio::SkyCloudsParameters params = cloudBakeParameters(m_settings, preview);
    withAirLights(params, /*current=*/true);
    vkCmdUpdateBuffer(cmd, m_paramsBuf.buffer, 0, sizeof(params), &params);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);

    const VkExtent2D                      size = preview ? kCloudPreviewSize : kCloudImageSize;
    // (the scene's origin: on a planet its frame is the planet's own)
    const Placed at = placed(originUnder(m_settings, m_drift, m_turn, observerAltitudeKm), m_settings, sunDirection, m_turn);
    const shaderio::SkyCloudsPushConstant push{
        .imageSize        = {size.width, size.height},
        .observerAltitude = at.altitude,
        .sunlitAir        = cloudSunlitGround(m_settings),
        .sunDirection     = at.sun,
        .texelAngle       = 6.2831853F / float(size.width),
        .land             = at.land,
        .writeDepth       = preview ? 0 : 1,
        .shaftsAltitude   = observerAltitudeKm,
        .shaftsLand       = -m_drift,
        .frame            = at.frame,
    };
    const std::array<VkDescriptorSet, 2> sets{m_bakePack.getSet(preview ? 1 : 0), m_brunetonSet};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakeLayout, 0, uint32_t(sets.size()), sets.data(), 0, nullptr);
    vkCmdPushConstants(cmd, m_bakeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    // First what the clouds leave of the sun's and the sky's light on the air, which the march reads
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_airPipeline);
    vkCmdDispatch(cmd, 1, 1, 1);
    // ... and their shadow on the land round the scene, a drag's preview too: the light on the scene
    // follows the clouds as they are dragged
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_shadowPipeline);
    vkCmdDispatch(cmd, groups(CLOUD_SHADOW_SIZE, CLOUD_WORKGROUP_SIZE), groups(CLOUD_SHADOW_SIZE, CLOUD_WORKGROUP_SIZE), 1);
    // ... and over the wider square, which the march below reads for the light shafts
    recordShafts(cmd);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakePipeline);
    vkCmdDispatch(cmd, groups(size.width, CLOUD_WORKGROUP_SIZE), groups(size.height, CLOUD_WORKGROUP_SIZE), 1);
    recordAirShade(cmd, size.width, size.height);

    if(!preview)
    {
      // The raw march through the filter into the cloud image (filterMain): its neighbours' marches
      // average out the noise of eight a texel. The preview's frames move on before it would show.
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_filterPipeline);
      vkCmdDispatch(cmd, groups(size.width, CLOUD_WORKGROUP_SIZE), groups(size.height, CLOUD_WORKGROUP_SIZE), 1);
      recordDepth(cmd);
      // The environment bake reads the full image two levels down, at its own size.
      nvvk::cmdGenerateMipmaps(cmd, m_cloudImage.image, kCloudImageSize, m_imageMips, 1, VK_IMAGE_LAYOUT_GENERAL);
    }
    m_imageClear     = m_imageClear && preview;
    m_showingPreview = preview;
  }

  // For the environment bake next in this command buffer, which also reads the air's shares, and the
  // frames that draw the sky.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

// The shafts image (shaftsMain), under the push constants of the bake that sets the clouds and the sun.
void SkyClouds::recordShafts(VkCommandBuffer cmd)
{
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_shaftsPipeline);
  vkCmdDispatch(cmd, groups(CLOUD_SHAFTS_SIZE, CLOUD_WORKGROUP_SIZE), groups(CLOUD_SHAFTS_SIZE, CLOUD_WORKGROUP_SIZE), 1);
}

void SkyClouds::recordAirShade(VkCommandBuffer cmd, uint32_t width, uint32_t height)
{
  // The march's texels, in place: the shade of the air seen through them (airShadeMain)
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_airShadePipeline);
  vkCmdDispatch(cmd, groups(width, CLOUD_WORKGROUP_SIZE), groups(height, CLOUD_WORKGROUP_SIZE), 1);
}

// The depth image of the sky image or the follow image the bound set bakes, from the march's texels
// (depthMain), under the push constants of that bake.
void SkyClouds::recordDepth(VkCommandBuffer cmd)
{
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_depthPipeline);
  vkCmdDispatch(cmd, groups(CLOUD_DEPTH_WIDTH, CLOUD_WORKGROUP_SIZE), groups(CLOUD_DEPTH_HEIGHT, CLOUD_WORKGROUP_SIZE), 1);
}

bool SkyClouds::followBakes(const SkyCloudAnchor& eye) const
{
  SkyCloudFollow probe = m_follow;
  return cloudFollowStep(probe, eye, kCloudImageSize.height, CLOUD_WORKGROUP_SIZE, amongClouds(eye), m_bakedSettings.worldRadiusKm > 0.0F).bake;
}

float SkyClouds::shadowDriftKm() const
{
  if(m_bakedSettings.worldRadiusKm <= 0.0F)
    return glm::length(shadowShift());
  const glm::quat since = m_turn * glm::conjugate(m_shadowTurn);
  return 2.0F * std::acos(std::min(std::abs(since.w), 1.0F)) * m_bakedSettings.worldRadiusKm;
}

bool SkyClouds::homeIsOrigin() const
{
  if(m_bakedSettings.worldRadiusKm <= 0.0F)
    return m_drift == -m_follow.home.land;
  const float R = m_bakedSettings.worldRadiusKm;
  return glm::distance(cloudAnchorPoint(originUnder(m_bakedSettings, m_drift, m_turn, m_bakedAltitude), R), cloudAnchorPoint(m_follow.home, R)) < 1e-4F;
}

glm::vec2 SkyClouds::shadowSpanKm() const
{
  if(!m_bakedClouds)
    return glm::vec2(0.0F);
  const shaderio::SkyCloudsParameters p = cloudBakeParameters(m_bakedSettings, false);
  return {p.minHeight, p.shadowTopHeight};
}

// Image 0 is never a whole one: it is the sky bake's, which the environment bake reads as well.
float SkyClouds::followedWholeBaseKm() const
{
  if(m_follow.front == 0 || !m_bakedClouds)
    return 0.0F;
  return shaderio::cloudImageWhole(cloudAnchorHeight(m_follow.anchor, m_bakedSettings.worldRadiusKm), m_bakedBaseKm) ? m_bakedBaseKm : 0.0F;
}

// Above the baked clouds' bases: where an image baked from there would be a whole one.
bool SkyClouds::amongClouds(const SkyCloudAnchor& eye) const
{
  return m_bakedClouds && shaderio::cloudImageWhole(cloudAnchorHeight(eye, m_bakedSettings.worldRadiusKm), m_bakedBaseKm);
}

bool SkyClouds::follow(VkCommandBuffer cmd, const SkyCloudAnchor& eye, bool atOnce)
{
  assert(m_initialized && "init must be called first");
  assert(viewable() && "a follow image repeats a full bake's clouds");
  const SkyCloudFollowStep step =
      cloudFollowStep(m_follow, eye, kCloudImageSize.height, CLOUD_WORKGROUP_SIZE, amongClouds(eye), m_bakedSettings.worldRadiusKm > 0.0F, atOnce);
  if(step.bake)
    recordFollow(cmd, step);
  return step.frontChanged;
}

// A band of a follow image's rows, or the last of them and the image whole: the sky bake's march,
// lighter, from where the camera was when the bake began. The march goes through the raw image, as
// the sky bake's and the view image's do: a view bake between two bands spoils what was marched, and
// starts the follow's bake over (recordView).
void SkyClouds::recordFollow(VkCommandBuffer cmd, const SkyCloudFollowStep& step)
{
  shaderio::SkyCloudsParameters params = cloudBakeParameters(m_bakedSettings, false);
  params.samples                       = kFollowSamples;
  withAirLights(params, /*current=*/false);
  vkCmdUpdateBuffer(cmd, m_paramsBuf.buffer, 0, sizeof(params), &params);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

  const Placed                          at = placed(step.from, m_bakedSettings, m_bakedSun, m_turn);
  const shaderio::SkyCloudsPushConstant push{
      .imageSize        = {kCloudImageSize.width, kCloudImageSize.height},
      .observerAltitude = at.altitude,
      .sunlitAir        = cloudSunlitGround(m_bakedSettings),
      .sunDirection     = at.sun,
      .texelAngle       = 6.2831853F / float(kCloudImageSize.width),
      .land             = at.land,
      .firstRow         = step.firstRow,
      .writeDepth       = 1,
      .whole            = shaderio::cloudImageWhole(at.altitude, params.minHeight) ? 1 : 0,
      .shaftsAltitude   = m_bakedAltitude,
      .shaftsLand       = -m_shadowDrift,
      .frame            = at.frame,
  };
  const std::array<VkDescriptorSet, 2> sets{m_bakePack.getSet(kFollowSet + uint32_t(step.target - 1)), m_brunetonSet};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakeLayout, 0, uint32_t(sets.size()), sets.data(), 0, nullptr);
  vkCmdPushConstants(cmd, m_bakeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakePipeline);
  vkCmdDispatch(cmd, groups(kCloudImageSize.width, CLOUD_WORKGROUP_SIZE), groups(step.rows, CLOUD_WORKGROUP_SIZE), 1);
  recordAirShade(cmd, kCloudImageSize.width, step.rows);
  if(!step.completes)
    return;

  // The image whole: the march through the filter into it, and its depth image.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_filterPipeline);
  vkCmdDispatch(cmd, groups(kCloudImageSize.width, CLOUD_WORKGROUP_SIZE), groups(kCloudImageSize.height, CLOUD_WORKGROUP_SIZE), 1);
  recordDepth(cmd);
  // For the frames that draw the sky from it.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

// The shadow image again, of the clouds where they have drifted: the last full bake's clouds and sun,
// the march shadowMain makes in record. About a millisecond.
void SkyClouds::recordShadow(VkCommandBuffer cmd)
{
  assert(m_initialized && "init must be called first");
  assert(viewable() && "a shadow bake repeats a full bake's clouds");
  shaderio::SkyCloudsParameters params = cloudBakeParameters(m_bakedSettings, false);
  withAirLights(params, /*current=*/false);
  vkCmdUpdateBuffer(cmd, m_paramsBuf.buffer, 0, sizeof(params), &params);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);
  const Placed at = placed(originUnder(m_bakedSettings, m_drift, m_turn, m_bakedAltitude), m_bakedSettings, m_bakedSun, m_turn);
  const shaderio::SkyCloudsPushConstant push{
      .imageSize        = {kCloudImageSize.width, kCloudImageSize.height},
      .observerAltitude = at.altitude,
      .sunlitAir        = cloudSunlitGround(m_bakedSettings),
      .sunDirection     = at.sun,
      .texelAngle       = 6.2831853F / float(kCloudImageSize.width),
      .land             = at.land,
      .frame            = at.frame,
  };
  const std::array<VkDescriptorSet, 2> sets{m_bakePack.getSet(0), m_brunetonSet};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakeLayout, 0, uint32_t(sets.size()), sets.data(), 0, nullptr);
  vkCmdPushConstants(cmd, m_bakeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_shadowPipeline);
  vkCmdDispatch(cmd, groups(CLOUD_SHADOW_SIZE, CLOUD_WORKGROUP_SIZE), groups(CLOUD_SHADOW_SIZE, CLOUD_WORKGROUP_SIZE), 1);
  recordShafts(cmd);
  m_shadowDrift = m_drift;
  m_shadowTurn  = m_turn;
  // For the frames that read it, and a follow's or a view's bake after it in this frame, which writes
  // the parameters again.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT
                             | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void SkyClouds::recordWait(VkCommandBuffer cmd)
{
  // Frames in flight may be reading the view image or the follow image a bake is about to write, and
  // an earlier bake the raw image and the parameters.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_NONE, VK_ACCESS_2_NONE);
}

void SkyClouds::recordView(VkCommandBuffer cmd, const SkyCloudView& view)
{
  assert(m_initialized && "init must be called first");
  assert(viewable() && "a view bake repeats a full bake's clouds");
  assert(view.size.x <= CLOUD_VIEW_CAPACITY && view.size.y <= CLOUD_VIEW_CAPACITY);

  shaderio::SkyCloudsParameters params = cloudBakeParameters(m_bakedSettings, false);
  params.samples                       = kViewSamples;
  withAirLights(params, /*current=*/false);
  vkCmdUpdateBuffer(cmd, m_paramsBuf.buffer, 0, sizeof(params), &params);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);

  // The noise's level follows a texel's angle (noiseLod): the view's are a pixel, so the eddies the
  // sky image averages away are marched here. The observer is the camera, where it stands on the
  // land and how high (SkyCloudView::eye), not the sky bake's.
  const shaderio::SkyCloudsPushConstant push{
      .imageSize        = view.size,
      .observerAltitude = view.eye.altitude,
      .sunlitAir        = cloudSunlitGround(m_bakedSettings),
      .sunDirection     = m_bakedSun,
      .texelAngle       = 2.0F * view.right.w / float(view.size.x),
      .viewRight        = view.right,
      .viewUp           = view.up,
      .viewForward      = glm::vec4(view.forward, 1.0F),
      .land             = view.eye.land,
      .shaftsAltitude   = m_bakedAltitude,
      .shaftsLand       = -m_shadowDrift,
      .frame            = glm::vec4(0.0F, 0.0F, 0.0F, 1.0F),  // (no view image on a planet yet: updateCloudView)
  };
  const std::array<VkDescriptorSet, 2> sets{m_bakePack.getSet(2), m_brunetonSet};
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakeLayout, 0, uint32_t(sets.size()), sets.data(), 0, nullptr);
  vkCmdPushConstants(cmd, m_bakeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bakePipeline);
  vkCmdDispatch(cmd, groups(view.size.x, CLOUD_WORKGROUP_SIZE), groups(view.size.y, CLOUD_WORKGROUP_SIZE), 1);
  recordAirShade(cmd, view.size.x, view.size.y);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_filterPipeline);
  vkCmdDispatch(cmd, groups(view.size.x, CLOUD_WORKGROUP_SIZE), groups(view.size.y, CLOUD_WORKGROUP_SIZE), 1);

  // For the frames that draw the sky.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
  m_view           = view;
  m_viewGeneration = m_generation;
  // the follow's bake under way went through the raw image this one just wrote: it starts over
  m_follow.baking = false;
}
