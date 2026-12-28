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

// GltfRenderer: the application element, its attach and detach, and the frame.
//
// The rest of the class: renderer_settings.cpp, renderer_environment.cpp, renderer_scene.cpp and
// renderer_selection.cpp.

#define VMA_IMPLEMENTATION
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
  {                                                                                                                    \
    printf((format), __VA_ARGS__);                                                                                     \
    printf("\n");                                                                                                      \
  }

#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtx/quaternion.hpp>  // glm::rotation
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <optional>
#include <span>

#include "moon.hpp"
#include <sstream>
#include <utility>
#include <vulkan/vulkan_core.h>

#include "GLFW/glfw3.h"
#undef APIENTRY

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// Shader Input/Output
#include "shaders/shaderio.h"  // Shared between host and device

// Pre-compiled shaders
#include "_autogen/tonemapper.slang.h"
#include "_autogen/env_write_pdf.slang.h"
#include "_autogen/sky_bruneton_precompute.slang.h"
#include "_autogen/sky_clouds_bake.slang.h"
#include "_autogen/sky_clouds_noise.slang.h"

//
#include <nvaftermath/aftermath.hpp>
#include <nvutils/profiler.hpp>
#include <nvutils/timers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/commands.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>
#include <nvvk/formats.hpp>
#include <nvvk/mipmaps.hpp>

#include <glm/gtc/quaternion.hpp>

#include "renderer.hpp"
#include "gizmo_pivot.hpp"
#include "gpu_crash_trail.hpp"

#ifdef NVP_SUPPORTS_BASISU
// the EXR writer of basis_universal's tinyexr, which env_image_loader.cpp reads environments with
#include <3rdparty/tinyexr.h>
#endif
#include <nvvk/helpers.hpp>

#include <figure/io/timing.hpp>
#include "staging_config.hpp"
#include "tinygltf_utils.hpp"
#include "utils.hpp"
#include "animation_control.hpp"
#include "white_balance.hpp"

extern nvutils::ProfilerManager g_profilerManager;  // #PROFILER

namespace {
// Background clear color used when no scene is loaded or to show DLSS render resolution borders
constexpr VkClearColorValue kBackgroundClearColor = {{0.17f, 0.21f, 0.25f, 1.f}};
// The hover's outline (setHover), a display colour: pale, so the selection's own colour stays the selection's
constexpr glm::vec3 kHoverColor{0.92f, 0.95f, 1.0f};


}  // namespace



//--------------------------------------------------------------------------------------------------
// The onAttach method is called when the application is attached to the renderer
void GltfRenderer::onAttach(nvapp::Application* app)
{
  SCOPED_TIMER("GltfRenderer::onAttach");

  m_app                = app;
  m_device             = app->getDevice();
  m_resources.instance = app->getInstance();
  m_resources.app      = app;

  // VK_EXT_memory_budget is asked for as an optional extension (renderer_run.cpp), so a device that has it
  // has it enabled: deviceMemoryBudget() may chain its query then
  {
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(app->getPhysicalDevice(), nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    vkEnumerateDeviceExtensionProperties(app->getPhysicalDevice(), nullptr, &count, extensions.data());
    m_memoryBudgetExtension = std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties& e) {
      return std::strcmp(e.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
    });
    m_memoryBefore = deviceMemoryBudget().usage;
  }

  // ===== Settings Handler (ImGui persistent) =====
  // The list lives with the declarations in the constructor; this replays the persisted ones now
  // that the handler exists. Nothing to keep in sync by hand.
  m_settingsHandler.setHandlerName("GltfRenderer");
  m_settings.applyPersistence(m_settingsHandler);
  m_settingsHandler.setLoadFilter([this](const std::string& key) {
    // Skip loading settings that were explicitly set via the command line
    return !(m_parameterParser && m_parameterParser->wasParsed(key));
  });
  m_settingsHandler.addImGuiHandler();

  // ===== Memory Allocation & Buffer Management =====
  m_resources.allocator.init({
      .flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
      .physicalDevice   = app->getPhysicalDevice(),
      .device           = app->getDevice(),
      .preferredLargeHeapBlockSize = VkDeviceSize(64) << 20,  // not 256: a block goes back only once it is empty, and what comes and goes left 700 MB of holes
      .instance         = app->getInstance(),
      .vulkanApiVersion = VK_API_VERSION_1_4,
  });  // Allocator

  // If there is a leak (nvvkAllocID -> ID)
  // m_resources.allocator.setLeakID(155);


  m_transientCmdPool = nvvk::createTransientCommandPool(m_device, app->getQueue(0).familyIndex);
  NVVK_DBG_NAME(m_transientCmdPool);

  m_loadPipeline.init(m_device, app->getQueue(0).queue, m_transientCmdPool);

  // FrameUploader records copies into the caller's command buffer and retires staging
  // once the frame timeline semaphore (or a load-pipeline wait) has signaled.
  // blockSize is the max size of a single append (circular allocator constraint) and
  // is larger than the library default so scene-create can stage large meshes/textures.
  NVVK_CHECK(m_resources.staging.init({
      .allocator      = &m_resources.allocator,
      .blockSize      = kFrameUploaderBlockSize,  // shared with createSampledImage's row-strip chunking
      .debugName      = "frameUploads",
      .keepBlockCount = kFrameUploaderKeepBlocks,
      .maxBlocks      = kFrameUploaderMaxBlocks,
  }));

  m_resources.commandPool = app->getCommandPool();


  // ===== Texture & Image Resources =====
  m_resources.samplerPool.init(m_device);
  VkSampler linearSampler{};
  NVVK_CHECK(m_resources.samplerPool.acquireSampler(linearSampler));
  NVVK_DBG_NAME(linearSampler);

  // IBL environment map
  m_resources.hdrIbl.init(&m_resources.allocator, &m_resources.samplerPool);
  // Required before HdrIbl::updateFromGpuImage: the file-load path writes the per-texel PDF into
  // the image alpha on the CPU, but a GPU-baked environment is never read back, so the PDF write
  // is a compute pass that has to be created up front. Without it EnvBaker::commit dispatches a
  // null pipeline -- caught only by an assert, so a release build simply crashes.
  m_resources.hdrIbl.initGpuWriter(std::span(env_write_pdf_slang));
  m_resources.hdrDome.init(&m_resources.allocator, &m_resources.samplerPool, m_app->getQueue(0));

  // Application-level memory tracker (frame targets, DLSS images)
  m_resources.appMemoryTracker.init(&m_resources.allocator);

  // G-Buffer
  NVVK_CHECK(m_resources.gBuffers.init({.device = m_device,
                                        .alloc  = &m_resources.allocator,
                                        .colorFormats =
                                            {
                                                VK_FORMAT_R8G8B8A8_UNORM,       // Tonemapped (eImgTonemapped)
                                                VK_FORMAT_R32G32B32A32_SFLOAT,  // Rendered image (eImgRendered)
                                                VK_FORMAT_R32_SFLOAT,  // ObjectID for selection/silhouette (eImgSelection), .r = render node ID+1
                                            },
                                        .depthFormat = nvvk::findDepthFormat(app->getPhysicalDevice()),
                                        .debugName   = "GBuffers"}));
  m_resources.linearSampler = linearSampler;
  {
    VkCommandBuffer cmd{};
    nvvk::beginSingleTimeCommands(cmd, m_device, m_transientCmdPool);
    NVVK_CHECK(m_resources.gBuffers.update(cmd, {100, 100}));
    m_resources.gBuffers.cmdClear(cmd);
    nvvk::endSingleTimeCommands(cmd, m_device, m_transientCmdPool, m_app->getQueue(0).queue);
    m_resources.appMemoryTracker.track("GBuffers", m_resources.gBuffers, Resources::eImgCount);
  }
  m_resources.tonemappedUi.init(m_resources.gBuffers.getUiImageView(Resources::eImgTonemapped));

  // ===== Rendering Utilities =====

  // Ray picker
  m_rayPicker.init(&m_resources.allocator);

  // Tonemapper
  m_resources.tonemapper.init(&m_resources.allocator, tonemapper_slang);

  // Silhouette renderer
  m_silhouette.init(m_resources);
  // The frame an HDR display is shown
  m_hdrOutput.init(m_resources);
  m_hairBlur.init(m_resources);
  m_lens.init(m_resources);
  m_bloom.init(m_resources);
  m_localExposure.init(m_resources);
  m_sampleMap.init(m_resources);


  // Producer for analytic skies. Its lat-long image feeds the same HdrIbl / HdrEnvDome pair the
  // HDR file path uses, so both render paths consume one environment regardless of sky type.
  // Allocated here but only dispatched once a baked sky type is selected.

  // Bruneton atmosphere LUTs. Built once here from the Earth defaults; they depend only on the
  // atmosphere, never on the sun or the camera, so moving the sun later costs nothing.
  m_skyBruneton.init(m_resources, SkyBruneton::Shaders{.precompute = std::span(sky_bruneton_precompute_slang)});
  // Seed from the settings, not from the Earth defaults init() installs. Otherwise the first
  // refreshBakedEnvironment() finds the parameters changed and rebuilds the whole set immediately
  // -- two full precomputes, every startup, even when nothing was customised.
  m_skyBruneton.setParameters(buildAtmosphereParameters());
  m_skyBruneton.precompute(m_resources);

  // The clouds light themselves through the atmosphere's tables, so after SkyBruneton; their noise
  // is generated here, once.
  m_skyClouds.init(m_resources,
                   SkyClouds::Shaders{.noise = std::span(sky_clouds_noise_slang), .bake = std::span(sky_clouds_bake_slang)},
                   m_skyBruneton.getDescriptorSetLayout(), m_skyBruneton.getDescriptorSet());

  // After SkyBruneton and SkyClouds: EnvBaker takes their descriptor-set layouts to build a pipeline
  // layout that covers every producer.
  m_envBaker.init(m_resources, m_skyBruneton.getDescriptorSetLayout(), m_skyBruneton.getDescriptorSet(), m_skyClouds);
  createNightStars();
  m_envBaker.setResolution(m_resources, kEnvBakeSize);

  // Publish the same set to the two renderers, which read the tables directly for aerial
  // perspective. Here rather than in each of them: they build their pipeline layouts from
  // Resources, and neither needs to know which class owns the LUTs.
  m_resources.skyLutDescriptorSetLayout   = m_skyBruneton.getDescriptorSetLayout();
  m_resources.skyLutDescriptorSet         = m_skyBruneton.getDescriptorSet();
  m_resources.skyCloudDescriptorSetLayout = m_skyClouds.getDescriptorSetLayout();
  m_resources.skyCloudDescriptorSet       = m_skyClouds.getDescriptorSet();

  // ===== Profiling & Performance =====
  {
    SCOPED_TIMER("Profiler");
    m_profilerTimeline = g_profilerManager.createTimeline({.name = "Primary Timeline"});
    m_profilerGpuTimer.init(m_profilerTimeline, m_app->getDevice(), m_app->getPhysicalDevice(),
                            int32_t(m_app->getQueue(0).familyIndex), false);
  }


  // ===== Shader Compilation =====
  {
    SCOPED_TIMER("Shader Slang");
    using namespace slang;
    m_resources.slangCompiler.addSearchPaths(nvsamples::getShaderDirs());
    m_resources.slangCompiler.defaultTarget();
    m_resources.slangCompiler.defaultOptions();

    // Specific options for this sample. Standard debug info (NonSemantic.Shader.DebugInfo, for
    // Nsight) only on NVIDIA: AMD's Vulkan driver crashes compiling SPIR-V that carries it, while
    // minimal debug info (OpLine) is accepted everywhere. Embedded shaders follow
    // SHADER_DEBUG_LEVEL in CMake instead.
    VkPhysicalDeviceProperties gpuProps{};
    vkGetPhysicalDeviceProperties(m_app->getPhysicalDevice(), &gpuProps);
    constexpr uint32_t kNvidiaVendorId = 0x10DE;
    int debugInfoLevel = (gpuProps.vendorID == kNvidiaVendorId) ? SLANG_DEBUG_INFO_LEVEL_STANDARD : SLANG_DEBUG_INFO_LEVEL_MINIMAL;
    int optimization   = SLANG_OPTIMIZATION_LEVEL_NONE;
    // FV_SLANG_DEBUG / FV_SLANG_OPT (0-3): other levels, to time the driver's build against them
    if(const char* v = std::getenv("FV_SLANG_DEBUG"); v != nullptr && v[0] >= '0' && v[0] <= '3')
      debugInfoLevel = v[0] - '0';
    if(const char* v = std::getenv("FV_SLANG_OPT"); v != nullptr && v[0] >= '0' && v[0] <= '3')
      optimization = v[0] - '0';
    LOGI("Slang run-time compile: debug info level %d, optimization level %d\n", debugInfoLevel, optimization);
    m_resources.slangCompiler.addOption({CompilerOptionName::DebugInformation, {CompilerOptionValueKind::Int, debugInfoLevel}});
    m_resources.slangCompiler.addOption({CompilerOptionName::Optimization, {CompilerOptionValueKind::Int, optimization}});

    // Enable specific capabilities for better performance and features.
    m_resources.slangCompiler.addCapability("spvShaderInvocationReorderEXT");  // SER via VK_EXT_ray_tracing_invocation_reorder
    m_resources.slangCompiler.addCapability("spvInt64Atomics");                // # 64-bit atomic operations
    m_resources.slangCompiler.addCapability("spvShaderClockKHR");              // # Shader clock for profiling
    m_resources.slangCompiler.addCapability("spvRayTracingMotionBlurNV");  // # Motion blur for ray tracing
    m_resources.slangCompiler.addCapability("spvRayQueryKHR");             // # Ray query operations
    m_resources.slangCompiler.addCapability("spvGroupNonUniformBallot");  // # Ballot operations for subgroup functionality
    m_resources.slangCompiler.addCapability("spvGroupNonUniformArithmetic");  // # Arithmetic operations across subgroups
    m_resources.slangCompiler.addCapability("nonuniformqualifier");  // # NonUniformResourceIndex on the bindless arrays (also in CMake)

#if defined(AFTERMATH_AVAILABLE)
    // This aftermath callback is used to report the shader hash (Spirv) to the Aftermath library.
    m_resources.slangCompiler.setCompileCallback([&](const std::filesystem::path& sourceFile, const uint32_t* spirvCode, size_t spirvSize) {
      std::span<const uint32_t> data(spirvCode, spirvSize / sizeof(uint32_t));
      AftermathCrashTracker::getInstance().addShaderBinary(data);
    });
#endif
  }

  // ===== Renderer Initialization =====

  // Create resources
  createDescriptorSets();
  m_rain.init(m_resources);  // its pipeline layout has the scene's set 0
  m_puffs.init(m_resources);  // ... and so has theirs
  createHDR("");  // Dummy HDR
  createResourceBuffers();

  // Initialize the renderers
  m_pathTracer.setCacheDir(m_cacheDir);
  m_pathTracer.onAttach(m_resources, &m_profilerGpuTimer);
  m_pathTracer.setProfilerTimeline(m_profilerTimeline);
  m_rasterizer.onAttach(m_resources, &m_profilerGpuTimer);

  m_pathTracer.createPipeline(m_resources);
  m_rasterizer.createPipeline(m_resources);
  // the RTX pipeline the first path-traced frame needs, built on a thread while the app starts. Not where the
  // rasterizer draws: closing waits for that thread, minutes after a renderer update, for what was never
  // drawn (a run stopped meanwhile keeps none of it, so the next one waited too)
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer)
    m_pathTracer.startPipelineWarm(m_resources);

  // ===== Visual Helpers (Grid + Transform Gizmo) =====
  {
    VkFormat depthFormat = m_resources.gBuffers.getDepthFormat();
    VkFormat colorFormat = VK_FORMAT_R8G8B8A8_UNORM;  // Matches eImgTonemapped

    VisualHelpers::Resources helperRes{
        .app           = m_app,
        .alloc         = &m_resources.allocator,
        .uploader      = &m_resources.staging,
        .device        = m_device,
        .sampler       = linearSampler,
        .slangCompiler = &m_resources.slangCompiler,
        .colorFormat   = colorFormat,
        .depthFormat   = depthFormat,
    };
    m_visualHelpers.init(helperRes);

    // the gizmo drags its pivot; the host gets the entity's own transform
    const auto sendGizmo = [this](bool done) {
      if(m_gizmoEntity.isNone() || !m_gizmoHooks.edit)
        return;
      const glm::quat r = glm::quat(glm::radians(m_gizmoRotation));
      m_gizmoHooks.edit(m_gizmoEntity, translationFromPivot(m_gizmoPosition, r, m_gizmoScale, m_gizmoPivot), r, m_gizmoScale, done);
    };
    m_visualHelpers.transform.setOnTransformChange([sendGizmo]() { sendGizmo(false); });
    m_visualHelpers.transform.setOnTransformEnd([sendGizmo]() { sendGizmo(true); });
  }

}


//--------------------------------------------------------------------------------------------------
// Detach the renderers and destroy the resources
void GltfRenderer::onDetach()
{
  // SYNC NOTE: Full device wait during shutdown is the standard Vulkan teardown pattern.
  vkDeviceWaitIdle(m_device);
  m_visualHelpers.deinit();
  m_pathTracer.onDetach(m_resources);
  m_rasterizer.onDetach(m_resources);
  destroyResources();
}

//--------------------------------------------------------------------------------------------------
// Resize the G-Buffer and the renderers
void GltfRenderer::onResize(VkCommandBuffer cmd, const VkExtent2D& size)
{
  m_resources.appMemoryTracker.untrack("GBuffers", m_resources.gBuffers, Resources::eImgCount);
  NVVK_CHECK(m_resources.gBuffers.update(cmd, size));
  m_resources.gBuffers.cmdClear(cmd);
  m_resources.appMemoryTracker.track("GBuffers", m_resources.gBuffers, Resources::eImgCount);
  m_pathTracer.onResize(cmd, size, m_resources);
  m_hdrOutput.onResize(cmd, size);
  m_rain.onResize(cmd, size);
  m_hairBlur.onResize(cmd, size);
  m_puffs.onResize(cmd, size);
  m_lens.onResize(cmd, size);
  m_bloom.onResize(cmd, size);
  m_localExposure.onResize(cmd, size);
  m_rasterizer.onResize(cmd, size, m_resources);
  m_resources.hdrDome.setOutImage(m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgRendered));
  m_resources.tonemappedUi.update(m_resources.gBuffers.getUiImageView(Resources::eImgTonemapped));

  // Resize visual helpers (depth buffer + scene depth descriptor set)
  m_visualHelpers.onResize(cmd, size, m_resources.gBuffers.getDepthImage(), m_resources.gBuffers.getDepthImageView(),
                           m_resources.linearSampler);

  // Camera (was handled by ElementCamera, now owned by the renderer)
  m_cameraManip->setWindowSize({size.width, size.height});
  m_cameraManip->adjustOrthographicAspect();

  resetFrame();  // Reset frame to restart the rendering
}

//--------------------------------------------------------------------------------------------------
bool GltfRenderer::isHeadlessMode() const
{
  return m_app != nullptr && m_app->isHeadless();
}

bool GltfRenderer::isAutomatedRun() const
{
  return isHeadlessMode();
}

void GltfRenderer::alignMaxSamplesForHeadless(uint32_t headlessFrames)
{
  // An explicit --ptMaxSamples is the point of the run (e.g. --frames 2000 --ptMaxSamples 1024)
  if(m_parameterParser && m_parameterParser->wasParsed("ptMaxSamples"))
    return;
  const int samplesPerFrame =
      m_pathTracer.m_adaptiveSampling ? PathTracer::MAX_ADAPTIVE_SAMPLES_PER_PIXEL : m_pathTracer.m_samplesPerFrame;
  const int64_t needed = std::min<int64_t>(int64_t(headlessFrames) * std::max(samplesPerFrame, 1), INT_MAX);
  if(m_resources.settings.maxSamples < needed)
  {
    LOGW("ptMaxSamples (%d) is less than headless --frames (%u) x %d spp per frame; setting it to %lld\n",
         m_resources.settings.maxSamples, headlessFrames, samplesPerFrame, static_cast<long long>(needed));
    m_resources.settings.maxSamples = static_cast<int>(needed);
  }
}

void GltfRenderer::applyHeadlessDefaults()
{
  if(!(m_parameterParser && m_parameterParser->wasParsed("animPlay")))
    m_animPlay = false;
  m_resources.animationControl.play = m_animPlay;
  // Nobody watches a headless frame: Auto SPP aims at throughput rather than a frame rate
  if(!(m_parameterParser && m_parameterParser->wasParsed("ptPerformanceTarget")))
    m_pathTracer.m_performanceTarget = PathTracer::PerformanceTarget::eThroughput;
}

std::filesystem::path GltfRenderer::headlessOutputPathOrDefault() const
{
  return m_resources.headlessOutputPath.empty() ? nvutils::getExecutablePath().replace_extension(".jpg") : m_resources.headlessOutputPath;
}

//--------------------------------------------------------------------------------------------------
// --outputSamples: the samples per pixel of the image the tonemapper shows. A denoised image counts
// the samples it was denoised from. Returns
// -1 for an image that is not a path-traced accumulation (the DLSS hand-off's blend included).
int GltfRenderer::displayedImageSamples(DisplayBuffer& source) const
{
  source = m_resources.settings.displayBuffer;
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer && m_pathTracer.handoffImage(m_resources))
    return -1;
#if defined(USE_DLSS)
  if(const RrStillDenoiser* rr = m_pathTracer.getRrStillDenoiser();
     source == DisplayBuffer::eRrStillDenoised && rr && rr->hasValidDenoisedOutput())
    return rr->denoisedSamples();
#endif
  source = DisplayBuffer::eRendered;  // what runTonemapPass falls back to
  return m_resources.accumulatedSamples;
}

//--------------------------------------------------------------------------------------------------
// --outputSamples: parse the counts when the option changed. They are also stops for the path tracer
// (Resources::sampleStops): a frame ends exactly on each, so none is stepped over, whatever the samples
// per frame. Called before the frame renders.
void GltfRenderer::refreshSampleTargets()
{
  SampleCapture& capture = m_sampleCapture;
  if(capture.parsedFrom == m_outputSamples)
    return;
  capture          = {.parsedFrom = m_outputSamples};
  std::string list = m_outputSamples;
  std::replace(list.begin(), list.end(), ',', ' ');
  std::istringstream stream(list);
  for(int value; stream >> value;)
    if(value > 0)
      capture.targets.push_back(value);
  std::sort(capture.targets.begin(), capture.targets.end());
  capture.targets.erase(std::unique(capture.targets.begin(), capture.targets.end()), capture.targets.end());
  m_resources.sampleStops = capture.targets;
}

//--------------------------------------------------------------------------------------------------
// --outputSamples: one run saves a whole convergence series instead of one run per sample count.
// When the accumulation restarts, the counts from the current one on are captured again, so the saved
// files always come from the last accumulation. When another image is shown (e.g. the first denoised
// one), the current count is captured again from it, and the counts no image reached yet still are.
// A count skipped over (several samples per frame, a denoiser interval) is saved at the first image
// past it, named by its actual count.
void GltfRenderer::updateSampleCaptures()
{
  SampleCapture& capture = m_sampleCapture;
  refreshSampleTargets();
  if(capture.targets.empty() || m_resources.settings.renderSystem != RenderingMode::ePathtracer)
    return;

  // A .hdr capture saves the rendered image, never a denoiser's (saveViewportImage): name it after
  // that image's samples, not after the denoised one on screen.
  const bool    linear = nvutils::extensionMatches(headlessOutputPathOrDefault(), ".hdr")
                      || nvutils::extensionMatches(headlessOutputPathOrDefault(), ".pfm");
  DisplayBuffer source{};
  const int     samples = linear ? m_resources.accumulatedSamples : displayedImageSamples(source);
  if(linear)
    source = DisplayBuffer::eRendered;
  if(samples <= 0)
    return;
  const size_t current = std::lower_bound(capture.targets.begin(), capture.targets.end(), samples) - capture.targets.begin();
  if(samples < capture.lastSamples)  // the accumulation restarted
    capture.next = current;
  else if(int(source) != capture.lastSource)  // another image: keep the counts not saved yet
    capture.next = std::min(capture.next, current);
  capture.lastSamples = samples;
  capture.lastSource  = int(source);

  if(capture.next < capture.targets.size() && capture.targets[capture.next] <= samples)
  {
    while(capture.next < capture.targets.size() && capture.targets[capture.next] <= samples)
      capture.next++;
    const std::filesystem::path output = headlessOutputPathOrDefault();
    capture.pending                    = output.parent_path()
                      / (output.stem().string() + "_" + std::to_string(samples) + "spp" + output.extension().string());
  }
}

//--------------------------------------------------------------------------------------------------
// The frame is submitted: save the image updateSampleCaptures() asked for. saveImageToFile records
// its copy on the same queue and waits for it, so it sees this frame's tonemapped image.
void GltfRenderer::onPostRender()
{
  if(!m_app)
    return;
  // the frame just submitted: had the GPU already finished the one before it, and waited on the CPU?
  if(fv::timing::enabled())
  {
    const nvvk::SemaphoreInfo frame = m_app->getFrameSignalSemaphore();
    uint64_t                  done  = 0;
    vkGetSemaphoreCounterValue(m_device, frame.semaphore, &done);
    m_lastFrameCpu.gpuIdleAtSubmit = m_lastFrameSignal != 0 && done >= m_lastFrameSignal;
    m_lastFrameSignal              = frame.value;
  }
  // A still's frames run one at a time. Queued, they gain a sample nothing can see, and an edit arriving
  // now would wait for all of them before its first moving frame, freezing and then jumping the image
  // at the start of every action. (A moving view's frames queue, for their rate; a window presents after this.)
  if(m_streamHost && m_resources.settings.renderSystem == RenderingMode::ePathtracer && !m_pathTracer.dlssFrame())
  {
    const nvvk::SemaphoreInfo frame = m_app->getFrameSignalSemaphore();
    const VkSemaphoreWaitInfo wait{.sType          = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                                   .semaphoreCount = 1,
                                   .pSemaphores    = &frame.semaphore,
                                   .pValues        = &frame.value};
    NVVK_CHECK(vkWaitSemaphores(m_device, &wait, std::numeric_limits<uint64_t>::max()));
  }
  if(!m_screenshotPending.empty())
  {
    saveViewportImage(m_screenshotPending);
    m_screenshotPending.clear();
  }
  updateLightRead();
  if(m_sampleCapture.pending.empty())
    return;
  saveViewportImage(m_sampleCapture.pending);
  m_sampleCapture.pending.clear();
}

// One rule for every way the viewport is saved (--output, --outputSamples, the screenshot
// parameter): a .hdr file gets the linear rendered image, so it can be measured (a .pfm the same, every
// bit of its floats, for a bit-exact comparison); an .exr the
// linear image the screen is made from (saveExr); any other extension gets what the screen shows,
// opaque as the screen and the EXR are: the path tracer's alpha is whether the camera ray hit
// something, and a PNG saved with it had the sky, the floor's fade and a cloud's edge see-through.
void GltfRenderer::saveViewportImage(const std::filesystem::path& filename)
{
  if(nvutils::extensionMatches(filename, ".exr"))
  {
    saveExr(filename);
    return;
  }
  const Resources::ImageType imageType =
      nvutils::extensionMatches(filename, ".hdr") || nvutils::extensionMatches(filename, ".pfm") ? Resources::eImgRendered :
                                                                                                   Resources::eImgTonemapped;
  m_app->saveImageToFile(m_resources.gBuffers.getColorImage(imageType), m_resources.gBuffers.getSize(), filename, 100,
                         VK_IMAGE_LAYOUT_GENERAL, /*opaque=*/imageType == Resources::eImgTonemapped);
}

// An EXR of what the frame was made from, for compositing and grading elsewhere: the denoised image the
// tonemapper took, with its exposure and white balance, linear Rec. 709 half floats, unclamped, before the
// tone curve and the grading. From the last frame drawn, its images as it left them: after a frame's
// submit (onPostRender) or at a headless run's end (--output).
std::vector<float> GltfRenderer::readTonemapInput(const shaderio::TonemapperData& tm, VkExtent2D& size)
{
  const TonemapInput& in = m_tonemapInput;
  size                   = {};
  if(in.size.width == 0 || in.size.height == 0 || !m_app)
    return {};
  // The frame's images still hold what it drew: the export pass from them, then its read back
  VkImage         linear{};
  VkDeviceMemory  linearMemory{};
  VkCommandBuffer cmd = m_app->createTempCmdBuffer();
  m_hdrOutput.cmdExportLinear(cmd, m_resources, in.size, tm, in.image);
  const VkExtent2D exported = m_hdrOutput.exportSize();
  VkResult result = nvvk::imageToLinear(cmd, m_device, m_app->getPhysicalDevice(), m_hdrOutput.exportImage(), exported,
                                        linear, linearMemory, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_LAYOUT_GENERAL);
  m_app->submitAndWaitTempCmdBuffer(cmd);
  std::vector<float> pixels;
  if(result == VK_SUCCESS)
  {
    VkImageSubresource  subresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout layout{};
    vkGetImageSubresourceLayout(m_device, linear, &subresource, &layout);
    const char* data = nullptr;
    result           = vkMapMemory(m_device, linearMemory, 0, VK_WHOLE_SIZE, 0, (void**)&data);
    if(result == VK_SUCCESS)
    {
      pixels.resize(size_t(exported.width) * exported.height * 4);
      data += layout.offset;
      for(uint32_t y = 0; y < exported.height; y++, data += layout.rowPitch)
        std::memcpy(pixels.data() + size_t(y) * exported.width * 4, data, size_t(exported.width) * 4 * sizeof(float));
      vkUnmapMemory(m_device, linearMemory);
    }
  }
  vkDeviceWaitIdle(m_device);  // nothing reads the export any more
  vkDestroyImage(m_device, linear, nullptr);
  vkFreeMemory(m_device, linearMemory, nullptr);
  m_hdrOutput.releaseExport();
  if(result != VK_SUCCESS)
  {
    LOGE("Reading the tone mapper's input back failed (VkResult %d)\n", int(result));
    return {};
  }
  size = exported;
  return pixels;
}

// The light's colour in the last frame (readLight): the tonemapper's input with no exposure or white
// balance (the export pass passes an inactive tone mapper's input through as it is)
void GltfRenderer::updateLightRead()
{
  if(!m_lightReadPending)
    return;
  m_lightReadPending = false;
  shaderio::TonemapperData raw = m_tonemapInput.data;
  raw.isActive                 = 0;
  VkExtent2D               size{};
  const std::vector<float> pixels = readTonemapInput(raw, size);
  m_lightRead = pixels.empty() ? std::nullopt : white_balance::estimateLight(pixels.data(), size.width, size.height);
  if(m_lightRead)
    LOGI("The frame's light: %.4f %.4f %.4f (%ux%u)\n", m_lightRead->x, m_lightRead->y, m_lightRead->z, size.width, size.height);
  else
    LOGW("The frame's light: no usable pixels\n");
}

void GltfRenderer::saveExr(const std::filesystem::path& filename)
{
  if(m_tonemapInput.size.width == 0 || m_tonemapInput.size.height == 0)
  {
    LOGE("Saving %s: no frame was drawn to export\n", nvutils::utf8FromPath(filename).c_str());
    return;
  }
#ifdef NVP_SUPPORTS_BASISU
  VkExtent2D               size{};
  const std::vector<float> pixels = readTonemapInput(m_tonemapInput.data, size);
  if(pixels.empty())
  {
    LOGE("Saving %s: reading the image back failed\n", nvutils::utf8FromPath(filename).c_str());
    return;
  }
  const char* err = nullptr;
  if(SaveEXR(pixels.data(), int(size.width), int(size.height), 4, /*save_as_fp16=*/1, nvutils::utf8FromPath(filename).c_str(), &err) != TINYEXR_SUCCESS)
  {
    LOGE("Saving %s: %s\n", nvutils::utf8FromPath(filename).c_str(), err ? err : "the EXR writer failed");
    FreeEXRErrorMessage(err);
    return;
  }
  LOGI("Saved %s (%ux%u, linear half floats)\n", nvutils::utf8FromPath(filename).c_str(), size.width, size.height);
#else
  m_hdrOutput.releaseExport();
  LOGE("Saving %s: this build has no EXR writer (basis_universal's tinyexr)\n", nvutils::utf8FromPath(filename).c_str());
#endif
}

void GltfRenderer::saveHeadlessOutputImage()
{
  std::string                 outputPath = headlessOutputPathOrDefault().string();
  const std::filesystem::path parentDir  = std::filesystem::path(outputPath).parent_path();
  if(!parentDir.empty() && !std::filesystem::exists(parentDir))
  {
    LOGW("GltfRenderer::saveHeadlessOutputImage(): output directory does not exist for path %s\n", outputPath.c_str());
  }
  if(!m_app)
  {
    LOGE("GltfRenderer::saveHeadlessOutputImage(): application is not set; cannot save image to %s\n", outputPath.c_str());
    return;
  }
  saveViewportImage(outputPath);
}

void GltfRenderer::onUIRender()
{
  // Run any post-restore hooks now that Application::run() has reloaded the ini (which happens
  // between onAttach and the first frame, in both windowed and headless paths). ImGui writes
  // restored values straight into storage without firing the parameter's callbackSuccess, so
  // derived state (e.g. Resources::sunDirection from the restored sunAzimuth/Elevation) would
  // otherwise stay stale until the user touched a UI slider.
  if(m_pendingRestoreCallbacks)
  {
    m_pendingRestoreCallbacks = false;
    m_settings.runPostRestoreHooks();
  }

  applyPendingSkyPresets();          // frame-top: start-up presets
  applyPendingEnvironmentRefresh();  // frame-top: re-bake / rebind the environment after a sky change (see method)

  // The viewport's per-frame camera step: camera transitions and camera.frame need it.
  m_cameraManip->updateAnim();
}

//--------------------------------------------------------------------------------------------------
// Render the scene
// What a pixel of the frame holds in GPU memory, for refuseFrameSize and for the room a change of mode
// has to find: the driver's usage between 1080p and 4K, a session per mode (scripts/memory-limit-check.py,
// RTX 4080, 2026-11-01). Both renderers keep their targets at the frame's size whichever draws, so
// the rasterizer's holds the path tracer's too. DLSS is its guides and the upscaler's history, which the
// driver holds.
constexpr uint32_t kRasterBytesPerPixel     = 236;
constexpr uint32_t kPathTracerBytesPerPixel = 209;
constexpr uint32_t kDlssBytesPerPixel       = 143;
constexpr uint32_t kMostBytesPerPixel       = kPathTracerBytesPerPixel + kDlssBytesPerPixel;

GltfRenderer::MemoryBudget GltfRenderer::deviceMemoryBudget() const
{
  MemoryBudget b;
  if(!m_memoryBudgetExtension || !m_app)
    return b;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
  VkPhysicalDeviceMemoryProperties2 props{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &budget};
  vkGetPhysicalDeviceMemoryProperties2(m_app->getPhysicalDevice(), &props);
  for(uint32_t i = 0; i < props.memoryProperties.memoryHeapCount; i++)
    if(props.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
    {
      b.budget += budget.heapBudget[i];
      b.usage += budget.heapUsage[i];
    }
  b.known = true;
  const AllocatedMemory allocated = allocatedMemory();
  b.allocatorBlocks               = allocated.blocks;
  b.allocatorAllocations          = allocated.allocations;
  return b;
}

std::string GltfRenderer::frameProfileJson() const
{
  std::string out = "{\"sections\":[";
  if(m_profilerTimeline)
  {
    nvutils::ProfilerTimeline::Snapshot snapshot;
    m_profilerTimeline->getFrameSnapshot(snapshot);
    bool first = true;
    for(size_t i = 0; i < snapshot.timerInfos.size(); i++)
    {
      const auto& info = snapshot.timerInfos[i];
      if(info.numAveraged == 0)
        continue;
      std::string name;
      for(char c : snapshot.timerNames[i])
        if(c == '"' || c == '\\')
          name += {'\\', c};
        else if(uint8_t(c) >= 0x20)
          name += c;
      char buf[96];
      // the profiler keeps microseconds
      std::snprintf(buf, sizeof(buf), "\",\"level\":%u,\"cpu\":%.3f,\"gpu\":%.3f}", info.level, info.cpu.average * 1e-3,
                    info.gpu.average * 1e-3);
      out += (first ? "{\"name\":\"" : ",{\"name\":\"") + name + buf;
      first = false;
    }
  }
  out += "]";
  const MemoryBudget b = deviceMemoryBudget();
  if(b.known)
  {
    char buf[96];
    std::snprintf(buf, sizeof(buf), ",\"gpuMemoryMB\":%.0f,\"gpuBudgetMB\":%.0f,\"gpuAllocatedMB\":%.0f", double(b.usage) / (1 << 20),
                  double(b.budget) / (1 << 20), double(allocatedMemory().allocations) / (1 << 20));
    out += buf;
  }
  // what the frame traces: everything shown, the backdrop's planet, plants and places as well as the
  // props (the residency's TLAS rows: a copy's triangles each time, and each submesh's once)
  if(m_resources.retainedGpu)
  {
    const rs::Residency::TraceCounts t = m_resources.retainedGpu->residency().traceCounts();
    out += ",\"traced\":{\"instances\":" + std::to_string(t.instances) + ",\"triangles\":" + std::to_string(t.triangles)
           + ",\"unique\":" + std::to_string(t.unique) + "}";
  }
  return out + "}";
}

double GltfRenderer::frameGpuMs() const
{
  nvutils::ProfilerTimeline::TimerInfo info;
  std::string                          api;
  // the profiler keeps microseconds
  return m_profilerTimeline && m_profilerTimeline->getFrameTimerInfo("Frame", info, api) ? info.gpu.last * 1e-3 : 0.0;
}

std::string GltfRenderer::refuseFrameSize(VkExtent2D size, double extraBytesPerPixel) const
{
  const MemoryBudget b = deviceMemoryBudget();
  if(!b.known)
    return {};
  const uint64_t packed = m_frameSizePacked.load();
  const int64_t  pixelsNow  = int64_t(packed >> 32) * int64_t(packed & 0xffffffffu);
  const int64_t  pixelsMore = int64_t(size.width) * size.height - pixelsNow;
  if(pixelsMore <= 0)
    return {};
  const double need = double(pixelsMore) * (frameBytesPerPixel() + extraBytesPerPixel);
  const double free = double(b.budget) - double(b.usage);
  // a tenth of what is free stays for the scene's own growth (a BLAS refit, a texture)
  if(need <= free * 0.9)
    return {};
  return fmt::format("a {}x{} frame needs about {:.1f} GB more of GPU memory and {:.1f} GB is free ({:.1f} of {:.1f} GB in use)",
                     size.width, size.height, need / 1e9, std::max(free, 0.0) / 1e9, b.usage / 1e9, b.budget / 1e9);
}

// What the allocator holds on the device and has handed out: the driver's usage counts whole blocks,
// so what was freed inside one still reads as used, though a new image can go there
GltfRenderer::AllocatedMemory GltfRenderer::allocatedMemory() const
{
  AllocatedMemory out;
  if(!m_app || !m_resources.allocator.getDevice())
    return out;
  VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
  vmaGetHeapBudgets(m_resources.allocator, budgets);
  VkPhysicalDeviceMemoryProperties props{};
  vkGetPhysicalDeviceMemoryProperties(m_app->getPhysicalDevice(), &props);
  for(uint32_t i = 0; i < props.memoryHeapCount; i++)
    if(props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
    {
      out.blocks += budgets[i].statistics.blockBytes;
      out.allocations += budgets[i].statistics.allocationBytes;
    }
    else
      out.system += budgets[i].statistics.blockBytes;
  return out;
}

HostRenderer::MemoryParts GltfRenderer::memoryParts() const
{
  MemoryParts out{.before = m_memoryBefore, .system = allocatedMemory().system};
  const auto  add = [&](const nvvkgltf::GpuMemoryTracker& of) {
    for(const auto& [name, stats] : of.getAll())
      if(stats.peakDeviceBytes > 0)
        out.parts.push_back({name, stats.deviceBytes, stats.peakDeviceBytes});
  };
  add(m_resources.appMemoryTracker);
  if(m_resources.retainedGpu)
    add(m_resources.retainedGpu->backend().memory());
  // The HDR environment's own: its classes are nvpro_core2's, which has no tracker
  uint64_t   environment = 0;
  const auto held        = [&](VmaAllocation allocation) {
    VmaAllocationInfo     info{};
    VkMemoryPropertyFlags flags = 0;
    if(!allocation)
      return;
    vmaGetAllocationInfo(m_resources.allocator, allocation, &info);
    vmaGetAllocationMemoryProperties(m_resources.allocator, allocation, &flags);
    environment += flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT ? info.size : 0;
  };
  if(!m_envOwnedByBaker)  // (else that image is EnvBaker's, which counts it)
    held(const_cast<nvvk::HdrIbl&>(m_resources.hdrIbl).getHdrImage().allocation);  // (it only reads)
  held(m_resources.hdrIbl.getEnvAccel().allocation);
  held(m_resources.hdrIbl.getEnvAccelCompensated().allocation);
  for(const nvvk::Image& image : m_resources.hdrDome.getTextures())
    held(image.allocation);
  out.parts.push_back({"HDR environment", environment, environment});
#if defined(USE_DLSS)
  if(const Dlss* dlss = activeDlss())
    out.dlss = dlss->allocatedBytes();
#endif
  return out;
}

std::vector<rs::HeldImage> GltfRenderer::heldImages() const
{
  return m_resources.retainedGpu ? m_resources.retainedGpu->residency().heldImages() : std::vector<rs::HeldImage>{};
}

uint64_t GltfRenderer::sceneBudget() const
{
  const uint64_t budget = deviceMemoryBudget().budget;
  const uint32_t limit  = m_resources.settings.sceneBudgetMB;
  return limit > 0 ? std::min<uint64_t>(budget, uint64_t(limit) << 20) : budget;
}

// A tenth of the budget stays free for what grows unasked (a BLAS refit, a denoiser's targets), and so
// does what the path tracer's frame would add to the rasterizer's, for a switch of mode to find.
std::optional<int64_t> GltfRenderer::sceneHeadroom() const
{
  const MemoryBudget b = deviceMemoryBudget();
  if(!b.known)
    return std::nullopt;
  const uint64_t packed = m_frameSizePacked.load();
  const uint64_t pixels = (packed >> 32) * (packed & 0xffffffffu);
  const uint32_t perPixel = frameBytesPerPixel();
  const uint64_t frameMore = perPixel < kMostBytesPerPixel ? pixels * (kMostBytesPerPixel - perPixel) : 0;
  const uint64_t budget = sceneBudget();
  const AllocatedMemory allocated = allocatedMemory();
  uint64_t              used      = b.usage - std::min<uint64_t>(b.usage, allocated.blocks - allocated.allocations);
  // memoryFillMB stands in for what the scene doesn't know of, so the scene comes in on top of it and spills
  used -= std::min<uint64_t>(used, uint64_t(m_memoryFill.size()) << 28);
  return int64_t(budget) - int64_t(budget / 10 + frameMore + used);
}

// A load or wear that can't fit even with every texture lowered would fall to system memory: on an RTX 4080
// about six times the frame time for what the view looks at (docs/scene-memory-plan.md). What can come in
// smaller does; the rest comes all the same, said so.
std::string GltfRenderer::geometryShortfall(uint64_t bytes, bool keepTextureDetail)
{
  const std::optional<int64_t> headroom = sceneHeadroom();
  if(!headroom)
    return {};
  // a 4K map at 2K hardly shows at a portrait's framing, and below that a skin's pores go before a
  // hair's strands do
  constexpr uint32_t kDetailExtent = 2048;
  const uint32_t     least         = keepTextureDetail ? kDetailExtent : rs::kLeastImageExtent;
  const int64_t      lowerable     = m_resources.retainedGpu ? int64_t(m_resources.retainedGpu->lowerableImageBytes(least)) : 0;
  const int64_t room      = *headroom - int64_t(m_pendingGeometry) + lowerable;
  if(int64_t(bytes) <= room)
    return {};
  const MemoryBudget b = deviceMemoryBudget();
  const auto size = [](double n) { return n < 1e9 ? fmt::format("{:.0f} MB", n / 1e6) : fmt::format("{:.1f} GB", n / 1e9); };
  return fmt::format("it needs about {} of GPU memory and {} can be freed ({:.1f} of {:.1f} GB in use), so part of the scene "
                     "runs from system memory and rendering is slower. Removing something or lowering Subdivision helps.",
                     size(double(bytes)), size(double(std::max<int64_t>(room, 0))), double(b.usage) / 1e9, double(b.budget) / 1e9);
}

uint64_t GltfRenderer::blasBytes(uint64_t triangles, uint64_t vertices, bool refittable) const
{
  if(triangles == 0 || !m_app)
    return 0;
  VkAccelerationStructureGeometryKHR geometry{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                                              .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR};
  geometry.geometry.triangles = {.sType        = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                 .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                 .vertexStride = sizeof(glm::vec3),
                                 .maxVertex    = uint32_t(std::min<uint64_t>(vertices ? vertices - 1 : 0, UINT32_MAX)),
                                 .indexType    = VK_INDEX_TYPE_UINT32};
  const VkAccelerationStructureBuildGeometryInfoKHR info{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type  = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                                                    | (refittable ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR :
                                                                    VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR)),
      .mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries   = &geometry};
  const uint32_t                           count = uint32_t(std::min<uint64_t>(triangles, UINT32_MAX));
  VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR(m_app->getDevice(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info, &count, &sizes);
  return refittable ? sizes.accelerationStructureSize : uint64_t(double(sizes.accelerationStructureSize) * rs::kCompactedBlasShare);
}

rs::MemoryLedger GltfRenderer::memoryLedger() const
{
  rs::MemoryLedger ledger = m_resources.retainedGpu ? m_resources.retainedGpu->residency().ledger() : rs::MemoryLedger{};
  const nvvk::BufferCircularAllocator::Report staging = m_resources.staging.getStagingReport();
  ledger.stagingHeld                                  = staging.allocatedSize;
  ledger.stagingLive                                  = staging.requestedSize;
  return ledger;
}

//--------------------------------------------------------------------------------------------------
// The wipe against a kept frame (setWipe): the tone-mapped image as this frame left it is kept when
// asked, and the kept one copied over the live image left of the divider. Copies only: the tone
// mapper, DLSS-NR and the HDR output are as they were. A kept frame of another size (a resize) goes.
void GltfRenderer::cmdWipe(VkCommandBuffer cmd)
{
  if(!m_wipeKeep && m_wipeAt < 0.0F)
    return;
  const VkExtent2D size  = m_resources.gBuffers.getSize();
  const VkImage    shown = m_resources.gBuffers.getColorImage(Resources::eImgTonemapped);
  if(m_wipeFrame.image && (m_wipeExtent.width != size.width || m_wipeExtent.height != size.height))
    dropWipeFrame();
  const uint32_t width = m_wipeAt >= 0.0F ? std::min(size.width, uint32_t(std::lround(m_wipeAt * float(size.width)))) : 0u;
  if(!m_wipeKeep && (!m_wipeFrame.image || width == 0))
    return;
  // after the tone mapper (compute) and DLSS-NR's blit wrote the image, and the HDR output read it
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
  const VkImageSubresourceLayers color{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  if(m_wipeKeep)
  {
    m_wipeKeep = false;
    if(!m_wipeFrame.image)
    {
      const VkImageCreateInfo info{.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                   .imageType     = VK_IMAGE_TYPE_2D,
                                   .format        = m_resources.gBuffers.getColorFormat(Resources::eImgTonemapped),
                                   .extent        = {size.width, size.height, 1},
                                   .mipLevels     = 1,
                                   .arrayLayers   = 1,
                                   .samples       = VK_SAMPLE_COUNT_1_BIT,
                                   .tiling        = VK_IMAGE_TILING_OPTIMAL,
                                   .usage         = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                   .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
      if(m_resources.allocator.createImage(m_wipeFrame, info) != VK_SUCCESS)
      {
        m_wipeFrame = {};
        return;
      }
      NVVK_DBG_NAME(m_wipeFrame.image);
      m_wipeExtent = size;
      nvvk::cmdImageMemoryBarrier(cmd, {m_wipeFrame.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL});
    }
    const VkImageCopy whole{.srcSubresource = color, .dstSubresource = color, .extent = {size.width, size.height, 1}};
    vkCmdCopyImage(cmd, shown, VK_IMAGE_LAYOUT_GENERAL, m_wipeFrame.image, VK_IMAGE_LAYOUT_GENERAL, 1, &whole);
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
  }
  if(width > 0 && m_wipeFrame.image)
  {
    const VkImageCopy left{.srcSubresource = color, .dstSubresource = color, .extent = {width, size.height, 1}};
    vkCmdCopyImage(cmd, m_wipeFrame.image, VK_IMAGE_LAYOUT_GENERAL, shown, VK_IMAGE_LAYOUT_GENERAL, 1, &left);
  }
  // the overlays draw into it next, the HDR output composes from it, the stream reads it
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

void GltfRenderer::onRender(VkCommandBuffer cmd)
{
  const bool timed = fv::timing::enabled();
  const auto start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  renderFrame(cmd);
  // Whatever the frame did, or returned early from: the HDR image gets its overlays, or the SDR image whole
  m_hdrOutput.cmdFinish(cmd, m_resources);
  if(timed)
    m_lastFrameCpu.recordMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void GltfRenderer::renderFrame(VkCommandBuffer cmd)
{
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  m_profilerTimeline->frameAdvance();
  gpu_trail::frameStart(cmd, ++m_trailFrames);
  // No sky while its images are away: the setting stays the user's, for all that is read and saved of it between frames
  if(m_skyAway.step(cmd, m_resources, m_skyBruneton, m_skyClouds, m_skyWanted, m_skyBytes))
  {
    m_rasterizer.freeRecordCommandBuffer(m_resources);  // it has their descriptor set
    m_skyBack = m_skyAway.here() && !m_skyHurries;
    resetFrame(/*sceneChanged=*/false);  // drawn again even if nothing moves, and no sample of the one is mixed with the other's
  }
  m_resources.skyAway = !m_skyAway.here();
  struct WithoutSky
  {
    shaderio::EnvSystem&      now;
    const shaderio::EnvSystem was = now;
    ~WithoutSky() { now = was; }
  } withoutSky{m_resources.settings.envSystem};
  if(m_resources.skyAway)
    m_resources.settings.envSystem = shaderio::EnvSystem::eNone;
  // for refuseFrameSize on the stream's thread
  m_frameBytesPerPixel.store((m_resources.settings.renderSystem == RenderingMode::ePathtracer ?
                                  kPathTracerBytesPerPixel + (m_pathTracer.isDlssEnabled() ? kDlssBytesPerPixel : 0) :
                                  kRasterBytesPerPixel)
                              + (m_hdrOutput.active() ? HdrOutput::kBytesPerPixel : 0) + (m_lens.active() ? Lens::kBytesPerPixel : 0) + (m_rain.active() ? Lens::kBytesPerPixel : 0) + (m_puffs.active() ? Lens::kBytesPerPixel : 0) + (m_bloom.active() ? Bloom::kBytesPerPixel : 0)
                              + (m_localExposure.active() ? LocalExposure::kBytesPerPixel : 0)
                              + (m_hairBlur.active() && m_resources.settings.renderSystem == RenderingMode::eRasterizer ? HairBlur::kBytesPerPixel : 0));
  {
    const VkExtent2D s = renderSize();
    m_frameSizePacked.store(uint64_t(s.width) << 32 | s.height);
  }
  // Before anything reads the sun: if the scene marks a light as the sky's sun, that light owns
  // its direction.
  m_skySun.syncFromMarkedLight();
  // A variant swapped in last frame that draws another image (a Display view, a still's light groups)
  // than the one that stood in while it built: the accumulation starts again with it
  if(m_pathTracer.takeAccumulationRestart())
    resetFrame(/*sceneChanged=*/false);

  // Loading pipeline: submit queued work, poll completion, run callbacks
  if(isAutomatedRun())
  {
    // The GPU work a load or rebuild enqueued (uploads, BLAS and TLAS builds), which the compose
    // that enqueued it never waits for: timed here, as its own depth-0 scope.
    std::optional<fv::timing::Scope> wait;
    if(fv::timing::enabled() && !m_loadPipeline.idle())
      wait.emplace("drain load pipeline");
    m_loadPipeline.drain();
  }
  else if(m_loadPipeline.poll())
    return;  // Still loading

  // Preview re-bake for a control that is being dragged. Unlike the commit path this records into
  // the frame's own command buffer and waits on nothing, so it belongs here rather than in
  // onUIRender: it is per-frame work, not a frame-boundary rebuild.
  if(m_envPreviewPending)
  {
    m_envPreviewPending = false;
    if(isBakedEnvironment(m_resources.settings.envSystem))
    {
      // Only the rasterizer reads the prefiltered cubemaps, so the path tracer skips the prefilter
      // and a drag costs it little more than the bake itself.
      const bool refreshDome = m_resources.settings.renderSystem == RenderingMode::eRasterizer;

      // Nothing waits here, so order explicitly: the LUTs, the lat-long image and the sun-disk
      // buffer are still being read by frames in flight, and are read again by this frame's
      // ray-tracing and graphics passes after the rewrite.
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

      // Most of the atmosphere controls -- Rayleigh, Mie, ozone, the planet radii -- change
      // nothing except the LUTs, so without a preview rebuild they look like dead sliders until
      // the mouse comes up. Preview quality is what makes that affordable: a sixteenth of the
      // directions and two bounces instead of four (see SkyBruneton::Quality), and recorded into this
      // frame rather than submitted and waited on. The commit that follows restores full quality.
      if(m_resources.settings.envSystem == shaderio::EnvSystem::eSky)
      {
        const shaderio::SkyAtmosphereParameters wanted = buildAtmosphereParameters();
        if(!m_skyBruneton.lutsSatisfy(wanted, SkyBruneton::kQualityPreview))
        {
          m_skyBruneton.setParameters(wanted);
          m_skyBruneton.recordPrecompute(cmd, SkyBruneton::kQualityPreview);
        }
      }

      // The baker holds the parameters from the last commit; refresh them or the preview re-bakes
      // the image it already has. Invisible for the authored skies -- their background is drawn
      // per-ray from settings, so only the lighting lagged -- but the Bruneton sky *is* its baked
      // image, so without this a drag showed nothing until the mouse came up.
      updateBakerParameters();
      m_envBaker.preview(cmd, m_resources, refreshDome);
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
      resetFrame();
    }
  }
  else if(m_envCommitOwed)
  {
    // First frame since the edits stopped: pay for the full rebuild the previews skipped.
    m_envCommitOwed = false;
    onEnvironmentChanged();
  }

  // Recycle staging from completed frames, then tag new uploads with this frame's signal.
  m_resources.staging.releaseCompletedAllocations();
  m_resources.staging.updateFrameSemaphoreState(nvvk::SemaphoreState::makeFixed(m_app->getFrameSignalSemaphore()));

  // Empty scene, clear the G-Buffer
  if(!m_resources.gpuView().hasContent())
  {
    reportMemory({});
    clearGbuffer(cmd);
    return;
  }

  // Keep runtime denoiser guide usage synchronized with the optimal-shader feature set.
  // PathTracer::ensureShadersAndPipelines() watches currentFeatureSet and recompiles when this flips.
  m_resources.currentFeatureSet.set(nvvkgltf::SceneFeatureSet::eDlssGuide, dlssGuideRequired());


  // Start the profiler section for the GPU timer
  auto timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, __FUNCTION__);

  updateClickPickState();   // Poll the previous click's async ray-pick, apply it once ready (see m_pendingClickPick)
  updateInspectState();     // ...and the pixel readout's
  updatePixelTimes();       // ...and the Time view's sums
  // Check for changes
  bool changed{false};
  changed |= m_pathTracer.pollStillDenoiser();  // DLSS-RR's still came on or went off
  changed |= syncRetainedScene(cmd);  // the clip, and the residency's sync of the host's edits
  m_skySun.findMarkedLight();

  // The rain's frame and its shelter map, which the path tracer reads for where it rains on what, and
  // the drops drawn after it for where they fall: every frame while it rains, the scene as synced
  m_rain.cmdPrepare(cmd, m_resources, m_resources.gBuffers.getSize(),
                    {.view        = m_cameraManip->getViewMatrix(),
                     .proj        = m_cameraManip->getPerspectiveMatrix(),
                     .depthExtent = m_pathTracer.depthExtent(m_resources.gBuffers.getSize())});

  // #DLSS motion: the retained scene keeps both tables current every sync (a row at rest is no motion)
  const bool dlss = m_resources.settings.renderSystem == RenderingMode::ePathtracer && m_pathTracer.isDlssEnabled();
  m_resources.dlssInstanceMotionActive = dlss && m_resources.gpuView().prevObjectToWorldTable() != 0;
  m_resources.dlssDeformMotionActive   = dlss && m_resources.gpuView().prevPositionTable() != 0;

  if(changed)
  {
    resetFrame();
  }
  if(updateCloudView(cmd))
    resetFrame(/*sceneChanged=*/false);  // the sky the still is of changed: what the camera sees of it, not its light
  refreshSampleTargets();                    // --outputSamples: the stops this frame may end on
  // the exposure as far as it has adapted to the view, before the trace reads it (its stop, its clamps)
  m_exposureAdapt.update(m_resources);
  bool frameChanged = updateFrameCounter();  // Check if the frame counter has changed
  // A shader variant built off the frame is taken in by the frame that traces, or here when none does
  // (the still is complete, or paused): left waiting, the edits it holds back would wait for an
  // unrelated change. It needs no frame of its own; one is traced only for what that leaves to do.
  const bool variantLeftWork = m_resources.settings.renderSystem == RenderingMode::ePathtracer && !(changed || frameChanged) && m_pathTracer.variantBuilt() && !m_pathTracer.takeBuiltVariant(m_resources);

  const bool traced = sample_schedule::frameTraces(changed, frameChanged, variantLeftWork);
  if(traced)
  {
    if(m_resources.frameCount == 0)
    {
      m_cpuTimer.reset();
      m_cpuTimePrinted = false;  // Reset print flag when rendering starts
    }

    // Update the scene frame information uniform buffer
    const glm::mat4 viewProj = m_cameraManip->getPerspectiveMatrix() * m_cameraManip->getViewMatrix();
    if(std::exchange(m_cameraCut, false))
    {
      m_prevMVP = viewProj;  // the camera was always here
      activeRenderer().onCameraCut(m_resources);
    }
    const VkExtent2D         gbufSize = m_resources.gBuffers.getSize();
    const glm::quat          envRot   = m_resources.settings.envRotationQuat();  // normalised
    shaderio::SceneFrameInfo finfo{
        .projInv        = glm::inverse(m_cameraManip->getPerspectiveMatrix()),
        .viewInv        = glm::inverse(m_cameraManip->getViewMatrix()),
        .viewProjMatrix = viewProj,
        .prevMVP        = m_prevMVP,
        .jitter         = {0.0f, 0.0f},
        .imageSize      = {float(gbufSize.width), float(gbufSize.height)},
        .flags =
            ((m_cameraManip->getProjectionType() == nvutils::CameraManipulator::Orthographic) ? shaderio::eSceneIsOrthographic : 0)
            | (m_resources.settings.useSolidBackground ? shaderio::eSceneUseSolidBackground : 0)
            // A baked analytic sky IS an environment image by the time the shaders see it:
            // same lat-long texture, same alias table, same prefiltered cubes. Flagging it as
            // such is what keeps sampling, MIS and raster IBL free of per-sky-type branches.
            | ((m_resources.settings.envSystem == shaderio::EnvSystem::eHdr || isBakedEnvironment(m_resources.settings.envSystem)) ?
                   shaderio::eSceneUseHdrEnvironment :
                   0)
            | ((m_resources.settings.envSystem == shaderio::EnvSystem::eNone) ? shaderio::eSceneUseNoEnvironment : 0)
            | (m_resources.settings.useInfinitePlane ? shaderio::eSceneUseInfinitePlane : 0)
            | ((m_resources.settings.useInfinitePlane && m_resources.settings.isShadowCatcher) ? shaderio::eSceneInfinitePlaneShadowCatcher : 0),
        .envRotation               = {envRot.x, envRot.y, envRot.z, envRot.w},
        .envBlur                   = m_resources.settings.hdrBlur,
        .envIntensity              = m_resources.settings.hdrEnvIntensity,
        .backgroundColor           = m_resources.settings.solidBackgroundColor,
        .visualization             = m_resources.settings.visualization,
        .infinitePlaneDistance     = m_resources.settings.infinitePlaneDistance,
        .infinitePlaneBaseColor    = m_resources.settings.infinitePlaneBaseColor,
        .infinitePlaneMetallic     = m_resources.settings.infinitePlaneMetallic,
        .infinitePlaneRoughness    = m_resources.settings.infinitePlaneRoughness,
        .shadowCatcherDarkenAmount = std::max(m_resources.settings.shadowCatcherDarkness, 0.0f),
        // Only the physical sky has a disk to draw; a null pointer is how every other environment
        // tells the background passes there is nothing to add. Declaration order matters here --
        // these sit before envSkyType in SceneFrameInfo.
        .sunDisk      = (m_resources.settings.envSystem == shaderio::EnvSystem::eSky) ?
                            reinterpret_cast<shaderio::SkySunDisk*>(m_envBaker.sunDiskAddress()) :
                            nullptr,
        .sunDirection = m_resources.sunDirection,
        // The sky's own sun, supplied only while the scene has no marked one. Selecting an
        // environment must not edit the user's scene, so nothing is added to the graph until a
        // save asks for it; from then on the marked light is the sun and this stays off.
        .rendererSunLight = (skyHasSun(m_resources.settings.envSystem) && m_skySun.lightIndex() < 0) ? 1 : 0,
        .sunLightIndex    = skyHasSun(m_resources.settings.envSystem) ? m_skySun.lightIndex() : -1,
        .envSkyType       = authoredSkyType(m_resources.settings.envSystem),
        .skyOmi           = buildSkyOmiParameters(),
        // Aerial perspective. Physical sky only (the sunDisk gate above says which), and the
        // altitude is the same fixed observer the bake uses -- metres in the settings because that
        // is what a person types, kilometres here because that is what the atmosphere works in.
        .aerialPerspectiveScale = m_resources.settings.atmoAerialPerspectiveScale,
        .observerAltitudeKm     = aerialPerspectiveEyeAltitudeKm(),
        // The gradient sky's sun. Zero for every other environment: the physical sky's sun comes
        // from `sunDisk` above, and no other sky has one.
        .skySunIlluminance = (m_resources.settings.envSystem == shaderio::EnvSystem::eGradient) ? gradientSunIlluminance() :
                                                                                                  glm::vec3(0.0F),
        .envSamplingGridWidth  = m_resources.hdrIbl.getSamplingGrid().width,
        .envSamplingGridHeight = m_resources.hdrIbl.getSamplingGrid().height,
        .skySunScale           = m_resources.settings.skySunScale,
        .envPickEstimate       = 0.25F * m_resources.hdrIbl.getIntegral(),
    };
    fillGround(finfo);
    fillShadow(finfo);
    // how far the water's moment has gone since the frame before: its ripples' motion, for DLSS
    // (none across the clock's wrap, or from a calm)
    const float waterStep = m_waterTime - m_waterTimeDrawn;
    finfo.waterStep       = m_waterTimeDrawn > 0.0F && waterStep > 0.0F && waterStep < 1.0F ? waterStep : 0.0F;
    m_waterTimeDrawn      = m_waterTime;
    fillHaze(finfo);
    finfo.estimator = std::clamp(m_resources.settings.ptEstimator, 0, 2);
    if(m_resources.settings.ptEyeCaustic)
      finfo.flags |= shaderio::eSceneEyeCaustic;
    finfo.cutoutCell = std::clamp(m_resources.settings.ptCutoutCell, 0.0F, 8.0F);
    finfo.aerialSunShare = std::clamp(m_resources.settings.ptAerialSunShare, 0.0F, 1.0F);
    {
      // The light groups' mix, for the frames that take it as their paths add light (a still that keeps
      // its groups takes it afterwards and reads none of this)
      const LightGroups::Mix mix = PathTracer::lightMix(m_resources);
      for(int i = 0; i < LIGHT_GROUP_COUNT; i++)
        finfo.lightMix[i] = mix[i];
      if(!lightMixNeutral(mix))
        finfo.flags |= shaderio::eSceneLightMix;
      // the groups the scene has light in: a still that keeps its lights apart gives each a turn
      finfo.lightGroupsUsed = PathTracer::lightGroupsUsed(m_resources);
    }
    finfo.moonDirection      = m_resources.settings.skyMoonDirection;
    finfo.moonScale          = m_resources.settings.skyMoonScale;
    finfo.moonEarthshine     = m_resources.settings.skyMoonEarthshine;
    finfo.skySecondDirection = m_resources.settings.skySecondDirection;
    finfo.skySecondScale     = m_resources.settings.skySecondScale;
    finfo.skyLightIsMoon     = m_resources.settings.skyLightIsMoon ? 1 : 0;
    finfo.outputScale        = m_resources.settings.ptOutputScale;
    finfo.celestialX         = m_resources.settings.skyCelestialX;
    finfo.celestialY         = m_resources.settings.skyCelestialY;
    finfo.celestialZ         = m_resources.settings.skyCelestialZ;
    finfo.nightScale         = m_resources.settings.envSystem == shaderio::EnvSystem::eSky ? m_resources.settings.skyNightScale : 0.0F;
    finfo.nightStars         = reinterpret_cast<shaderio::NightStar*>(m_nightStars.address);
    finfo.nightStarCells     = reinterpret_cast<shaderio::NightStarCell*>(m_nightStarCells.address);
    // where the rain lands (cmdPrepare traced its shelter map above)
    if(m_rain.prepared())
    {
      finfo.rainWet           = m_rain.wetness();
      finfo.rainPuddles       = m_rain.puddles();
      finfo.rainShear         = m_rain.shear();
      finfo.rainShelterCentre = m_rain.shelterCentre();
      finfo.rainShelter       = reinterpret_cast<float*>(m_rain.shelterAddress());
      // the rings show the moment the accumulation began: a still holds it, a moving view's every
      // frame begins one
      if(m_resources.frameCount == 0)
        m_rainRingTime = m_rain.time();
      finfo.rainRate = m_rain.rate();
      finfo.rainTime = m_rainRingTime;
    }
    // a planet's sea is the water (shaders/world_sea.h.slang), under whatever sky
    finfo.worldSeaRadius  = m_resources.settings.worldSeaRadius;
    finfo.worldSeaTop     = m_resources.settings.worldSeaTop;
    finfo.worldSeaWaves   = m_resources.settings.worldSeaWaves;
    finfo.worldSeaRipples = m_resources.settings.worldSeaRipples;
    // ... and its ground's maps (shaders/world_ground.h.slang): the slots its materials have now. With
    // no layer resident the ground is drawn as its mesh has it.
    // ... and its lakes and rivers, whose meshes a path meets as the water's surface
    if(m_resources.settings.worldInlandWater && !m_worldGround.water.isNone() && m_resources.retainedGpu)
    {
      finfo.worldWater      = m_resources.retainedGpu->residency().materialSlot(m_worldGround.water);
      finfo.worldWaterAtEye = m_worldWaterAtEye;
    }
    if(m_resources.settings.worldGroundMaps && !m_worldGround.ground.isNone() && m_resources.retainedGpu)
    {
      const rs::Residency& residency = m_resources.retainedGpu->residency();
      bool                 any       = false;
      for(int i = 0; i < int(HostRenderer::kWorldGroundLayers); i++)
      {
        const int   slot   = m_worldGround.layers[size_t(i)].isNone() ? -1 : residency.materialSlot(m_worldGround.layers[size_t(i)]);
        const float repeat = 1.0F / std::max(m_worldGround.tiles[size_t(i)], 1e-3F);
        (i < 4 ? finfo.worldGroundLayer : finfo.worldGroundLayerMore)[i & 3] = slot;
        (i < 4 ? finfo.worldGroundTile : finfo.worldGroundTileMore)[i & 3]   = repeat;
        any                                                                   = any || slot >= 0;
      }
      if(any)
        finfo.worldGround = residency.materialSlot(m_worldGround.ground);
    }
    // a planet that stands in the scene is the physical sky's: every question of the sky is asked
    // from a place of it (shaders/sky_world.h.slang)
    if(m_resources.settings.envSystem == shaderio::EnvSystem::eSky && m_resources.settings.worldRadius > 0.0F)
    {
      finfo.worldCentre   = m_resources.settings.worldCentre;
      finfo.worldRadiusKm = m_resources.settings.worldRadius;
      // ... and the other bodies in its sky (shaders/world_bodies.h.slang). The sun lights them, with
      // the dimmer the sky's sun has; while the moon is the sky's light everything is against its
      // light, and the sun on a body is that many times brighter.
      finfo.worldBodyCount = m_resources.settings.worldBodyCount;
      for(size_t i = 0; i < WORLD_BODY_MAX; i++)
      {
        finfo.worldBodyPlace[i] = m_resources.settings.worldBodyPlace[i];
        finfo.worldBodyLook[i]  = m_resources.settings.worldBodyLook[i];
      }
      finfo.worldBodyLight = worldBodySunScale();
      // ... and their light (src/fv_world_light.hpp): a body too dim to matter is none of the lights
      if(m_resources.settings.worldBodyLights && finfo.worldBodyCount > 0)
      {
        const fv::world_light::Lights& lights = worldBodyLightsNow();
        for(size_t i = 0; i < WORLD_BODY_MAX; i++)
        {
          const fv::world_light::Face& face = lights.shine[i];
          finfo.worldBodyShine[i]           = lights.lit[i] ? glm::vec4(face.light, 0.0F) : glm::vec4(0.0F);
          finfo.worldBodyToward[i]          = glm::vec4(glm::vec3(face.toward), float(face.spread));
        }
        for(size_t i = 0; i < WORLD_BODY_MAX * WORLD_BODY_MAX; i++)
          finfo.worldBodyFill[i] = glm::vec4(lights.fill[i], 0.0F);
        std::array<glm::vec4, WORLD_AIR_MAX> toward{}, light{};
        finfo.worldAirCount = worldAirLights(glm::quat(1.0F, 0.0F, 0.0F, 0.0F), toward, light);
        for(size_t i = 0; i < WORLD_AIR_MAX; i++)
        {
          finfo.worldAirToward[i] = toward[i];
          finfo.worldAirLight[i]  = light[i];
        }
      }
    }
    finfo.landFadeFrom   = m_resources.settings.landFadeFrom;
    finfo.landFadeTo     = m_resources.settings.landFadeTo;
    finfo.shadowRayShare = std::clamp(m_resources.settings.ptShadowShare, 0.0F, 1.0F);
    finfo.skinSlab       = m_resources.settings.ptSkinSlab ? 1 : 0;
    finfo.skinSpread     = m_resources.settings.ptSkinSpread ? 1 : 0;
    finfo.skinView       = m_resources.settings.ptSkinView ? 1 : 0;
    // the Time view: where this frame sums its pixels' time, and the scale a recent frame's gave it
    const PathTracer::PixelTimeFrame pixelTime = m_pathTracer.preparePixelTime(m_resources);
    finfo.pixelTime                            = pixelTime.sums;
    finfo.pixelTimeSlots                       = pixelTime.slots;
    finfo.pixelTimeScale                       = pixelTime.scale;
    // where the frame counts what it throws away as not finite
    finfo.invalidSamples = m_pathTracer.prepareInvalidSamples(m_resources);
    finfo.pixelTimeCount = std::clamp(m_resources.settings.pixelTimeCount, shaderio::kPixelTimeCountClock, shaderio::kPixelTimeCountShadowRays);
    // the moving view's bounce cache: where its table is (null without one), for the frames DLSS draws
    const RadianceCache::Frame radianceCache = m_pathTracer.prepareRadianceCache(m_resources);
    finfo.radianceCache                      = radianceCache.table;
    finfo.radianceCacheSlots                 = radianceCache.slots;
    finfo.radianceCacheCell                  = radianceCache.cell;
    finfo.radianceCacheFrame                 = radianceCache.frame;
    finfo.radianceCacheStill                 = radianceCache.still ? 1 : 0;
    // The clouds from where the camera is (updateCloudView): which sky image the frame takes and
    // where the camera stands from where it was baked, and the view image while it holds the clouds
    // of the moment from near enough. It looks where it was baked, which the camera may since have
    // turned from.
    finfo.cloudEye   = glm::vec4(0.0F, 0.0F, 0.0F, skyObserverAltitudeKm());
    finfo.cloudFrame = {envRot.x, envRot.y, envRot.z, envRot.w};
    if(m_resources.settings.envSystem == shaderio::EnvSystem::eSky && m_skyClouds.viewable())
    {
      // (round a planet the images are in the frame of the place they were baked from: cloudFrame)
      const float          worldRadius = m_resources.settings.worldRadius;
      const SkyCloudAnchor eye =
          cloudEyeOf(m_cameraManip->getViewMatrix(), envRot, skyObserverAltitudeKm(), m_cloudDrift, worldRadius, m_cloudTurn);
      const SkyCloudFollow& followed = m_skyClouds.followed();
      finfo.cloudEye                 = glm::vec4(cloudEyeFrom(followed.anchor, eye), followed.anchor.altitude);
      if(worldRadius > 0.0F)
      {
        // the anchors are points among the clouds, which the wind has turned (cloudTurn)
        const glm::quat among  = cloudAnchorFrame(followed.anchor, worldRadius);
        const glm::quat frame  = m_cloudTurn * among;
        const glm::quat shadow = m_skyClouds.shadowFrame();
        finfo.cloudEye         = glm::vec4(glm::conjugate(among) * cloudEyeFrom(followed.anchor, eye), cloudAnchorHeight(followed.anchor, worldRadius));
        finfo.cloudFrame       = {frame.x, frame.y, frame.z, frame.w};
        finfo.cloudTurn        = {m_cloudTurn.x, m_cloudTurn.y, m_cloudTurn.z, m_cloudTurn.w};
        finfo.cloudShadowFrame = {shadow.x, shadow.y, shadow.z, shadow.w};
        finfo.cloudShadowSpan  = m_skyClouds.shadowSpanKm();
      }
      finfo.cloudShadowShift         = m_skyClouds.shadowShift();
      finfo.cloudFront               = followed.front;
      finfo.cloudImageBase           = m_skyClouds.followedWholeBaseKm();
      if(m_skyClouds.viewCurrent() && cloudAnchorDistance(m_skyClouds.view().eye, eye) <= kCloudFollowDistance)
      {
        const SkyCloudView& view = m_skyClouds.view();
        finfo.cloudViewRight     = view.right;
        finfo.cloudViewUp        = view.up;
        finfo.cloudViewForward   = glm::vec4(view.forward, 1.0F);
        finfo.cloudViewUvScaleX  = float(view.size.x) / float(CLOUD_VIEW_CAPACITY);
        finfo.cloudViewUvScaleY  = float(view.size.y) / float(CLOUD_VIEW_CAPACITY);
        finfo.cloudViewEye       = glm::vec4(cloudEyeFrom(view.eye, eye), 0.0F);
      }
    }
    // Update the camera information
    m_prevMVP              = finfo.viewProjMatrix;
    finfo.rasterFrame      = int(m_resources.drawnFrameCount);
    finfo.rasterLightScale = m_resources.rasterLightScale();
    finfo.rasterGlow       = m_rasterizer.lightsWithEmitters() ? 1 : 0;
    finfo.rasterPeople     = m_rasterizer.peopleShading();
    finfo.rasterHairWidth  = m_rasterizer.hairWidth();

    vkCmdUpdateBuffer(cmd, m_resources.bFrameInfo.buffer, 0, sizeof(shaderio::SceneFrameInfo), &finfo);
    // Update the sky
    m_resources.sunYIsUp = m_cameraManip->getUp().y > 0.5f;
    // Make sure buffer is ready to be used
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                               | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);  // (the shadow map is drawn with it first)

    // Switch between renderers based on the current mode
    ++m_resources.drawnFrameCount;
    switch(m_resources.settings.renderSystem)
    {
      case RenderingMode::ePathtracer:
        m_pathTracer.onRender(cmd, m_resources);
        break;
      case RenderingMode::eRasterizer:
        m_rasterizer.onRender(cmd, m_resources);
        break;
    }
  }
  else
  {
    m_pathTracer.stopStillClock();  // a paused still's idle time is none of its time limit
    // Print CPU time only once after render completes
    if(!m_cpuTimePrinted)
    {
      LOGI("Rendering finished: %f ms\n", m_cpuTimer.getMilliseconds());
      m_cpuTimePrinted = true;
    }
    // Auto denoise the final image of the accumulation
    if(m_resources.settings.renderSystem == RenderingMode::ePathtracer && m_resources.accumulationComplete())
    {
      m_pathTracer.onAccumulationComplete(cmd, m_resources);
      // A headless run given --ptMaxSamples is done: this frame shows the final image (and its
      // denoise, when the adaptive stop ended it early), and --frames is only an upper bound.
      // Not while an image is still decoding: a large file's last texture can land after the first
      // samples are in, and the still begins again with it, so what is saved has every texture (two
      // runs of a 326 MB figure differed where its top's map had landed in one of them only).
      // Nor before DLSS-RR's still has run, NGX's async start included (a small scene's still can end first).
      const bool decoding = m_resources.retainedGpu && m_resources.retainedGpu->residency().queuedDecodes() > 0;
      if(isHeadlessMode() && m_parameterParser && m_parameterParser->wasParsed("ptMaxSamples") && m_app && !decoding
         && !m_pathTracer.stillDenoisePending(m_resources))
        m_app->close();
    }
  }

  // Apply the post-processing effects
  const bool nrAllowed = tonemap(cmd);
#if defined(USE_DLSS) && defined(USE_DLSSNR)
  // DLSS-NR: enhance eImgTonemapped (LDR) after tonemapping; NR expects display-range input.
  // Skip on guide buffers, visualization debug modes, and bypassed-tonemapper paths.
  if(nrAllowed)
    if(Dlss* dlss = activeDlss())
      if(dlss->isNrActive())
      {
        auto nrSection = m_profilerGpuTimer.cmdFrameSection(cmd, "DLSS-NR");
        dlss->evaluateNr(cmd);
      }
#endif
  // The SDR image is final: the HDR one keeps a copy to tell the overlays drawn next from it
  m_hdrOutput.cmdKeepSdr(cmd, m_resources);
  // The wipe's kept frame over its side, after that copy: the HDR image shows that side at SDR white,
  // as it shows an overlay. Not on a screenshot's frame, which is the live image whole.
  if(m_screenshotPending.empty())
    cmdWipe(cmd);
  // The overlays go into the tonemapped image; a frame a screenshot takes is drawn without them
  // (the stream shows that one frame bare, the next has them again)
  const bool overlays = m_screenshotPending.empty();
  if(overlays)
    silhouette(cmd);
  updateSampleCaptures();  // --outputSamples: the image is final for this frame
  // Async click ray-pick: record the pick dispatch on this frame's own command buffer - the TLAS is
  // already proven valid here (the path tracer/rasterizer just used it above) - then hand off a
  // frame-semaphore to poll instead of blocking. See m_pendingClickPick's comment (renderer.hpp).
  // The hover's pick goes the same way, when no click's is waiting or in flight. A click made while
  // a hover's is in flight takes the picker's one result: that hover is picked again.
  // A pivot's pick (pivotAt) goes before the hover's.
  if(m_pendingClickPick && m_pendingClickResult && m_pendingClickResult->hover)
    m_hover.due = true;
  if(!m_pendingClickPick && !m_pendingClickResult && m_pivotDue && m_cameraManip)
  {
    m_pendingClickPick = PendingClickPick{
        .modelViewInv   = glm::inverse(m_cameraManip->getViewMatrix()),
        .perspectiveInv = glm::inverse(m_cameraManip->getPerspectiveMatrix()),
        .isOrthographic = (m_cameraManip->getProjectionType() == nvutils::CameraManipulator::Orthographic) ? 1 : 0,
        .pickPos        = m_lens.rendered(*m_pivotDue),
        .isDoubleClick  = false,
        .pivot          = true,
    };
    m_pivotDue.reset();
  }
  if(!m_pendingClickPick && !m_pendingClickResult)
    hoverPickDue();
  if(m_pendingClickPick)
  {
    m_rayPicker.run(cmd, {.modelViewInv   = m_pendingClickPick->modelViewInv,
                          .perspectiveInv = m_pendingClickPick->perspectiveInv,
                          .isOrthographic = m_pendingClickPick->isOrthographic,
                          .pickPos        = m_pendingClickPick->pickPos,
                          // a click, a hover and the orbit's pivot land on what the camera sees, not on
                          // what it looks through (rs::Entity::offCamera)
                          .instanceMask = INSTANCE_MASK_CAMERA,
                          .tlas         = m_resources.gpuView().tlas()});
    m_pendingClickResult =
        PendingClickResult{.semaphoreState = nvvk::SemaphoreState::makeFixed(m_app->getFrameSignalSemaphore()),
                           .isDoubleClick  = m_pendingClickPick->isDoubleClick,
                           .hover          = m_pendingClickPick->hover,
                           .pivot          = m_pendingClickPick->pivot};
    m_pendingClickPick.reset();
  }
  // The pixel readout reads the frame's image as drawn, after every pass that writes it
  cmdInspect(cmd, traced);
  // The grid and transform gizmo are drawn into the frame: a headless --stream is the native
  // viewport, so the grid shows there.
  if(overlays)
  {
    renderVisualHelpers(cmd);
  }
}

//--------------------------------------------------------------------------------------------------
// Called with headless rendering, to save the final image
void GltfRenderer::onLastHeadlessFrame()
{
  if(m_sampleCapture.next < m_sampleCapture.targets.size())
    LOGW("--outputSamples: %d spp and above were not reached (the image has %d spp); raise --frames\n",
         m_sampleCapture.targets[m_sampleCapture.next], m_sampleCapture.lastSamples);
  saveHeadlessOutputImage();
}

#if defined(USE_DLSS)
//--------------------------------------------------------------------------------------------------
// Returns the Dlss instance owned by whichever renderer is currently active.
Dlss* GltfRenderer::activeDlss()
{
  return (m_resources.settings.renderSystem == RenderingMode::ePathtracer) ? m_pathTracer.getDlss() : m_rasterizer.getDlss();
}

const Dlss* GltfRenderer::activeDlss() const
{
  return (m_resources.settings.renderSystem == RenderingMode::ePathtracer) ? m_pathTracer.getDlss() : m_rasterizer.getDlss();
}
#endif

//--------------------------------------------------------------------------------------------------
// Runtime gate for path-tracer guide-buffer shader code.
bool GltfRenderer::dlssGuideRequired() const
{
  if(m_resources.settings.renderSystem != RenderingMode::ePathtracer)
    return false;

#if defined(USE_DLSS)
  // The build with guides is the one in the exe, warmed at start, and it writes none unless a denoiser
  // asks (ePtDenoiserGuides). Without guides there's nothing prepared: turning the denoiser off froze
  // the renderer for 27 s the first time, to compile and build the pipeline of a shader that differs
  // only by code that doesn't run. The optimal shader is built per scene anyway, and leaves it out.
  if(!m_resources.settings.optimalShader)
    return true;
  // DLSS-RR's guides: the moving view's, and the still's denoiser's, averaged over its samples
  if(m_pathTracer.isDlssEnabled() || m_pathTracer.rrStillOn())
    return true;
#endif

  return false;
}

//--------------------------------------------------------------------------------------------------
// Apply the tonemapper on the rendered image
bool GltfRenderer::tonemap(VkCommandBuffer cmd)
{
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  auto timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, __FUNCTION__);
  return runTonemapPass(cmd);
}

VkImage GltfRenderer::presentImage() const
{
  const VkImage hdr = m_hdrOutput.active() ? m_hdrOutput.image() : VK_NULL_HANDLE;
  return hdr != VK_NULL_HANDLE ? hdr : tonemappedImage();
}

VkFormat GltfRenderer::presentFormat() const
{
  return m_hdrOutput.active() && m_hdrOutput.image() != VK_NULL_HANDLE ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
}

bool GltfRenderer::setDisplayHdr(const DisplayHdr& display)
{
  m_hdrOutput.setDisplay(display, m_presentHdr, m_presentHdrPeak);
  return m_hdrOutput.active();
}

bool GltfRenderer::runTonemapPass(VkCommandBuffer cmd)
{
  // Select which buffer to tonemap based on user selection
  VkDescriptorImageInfo inputBuffer =
      m_resources.gBuffers.getColorSampleDescriptorImageInfo(Resources::eImgRendered, m_resources.linearSampler);
  VkExtent2D gbufSize         = m_resources.gBuffers.getSize();
  bool       usingGuideBuffer = false;
  bool       bypassTonemapper = false;


  // The still denoised by DLSS-RR, routed via the DisplayBuffer it sets when it denoises
#if defined(USE_DLSS)
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer && m_resources.settings.displayBuffer == DisplayBuffer::eRrStillDenoised)
  {
    const RrStillDenoiser* rr = m_pathTracer.getRrStillDenoiser();
    if(rr && rr->hasValidDenoisedOutput())
    {
      inputBuffer         = rr->getDescriptorImageInfo(RrStillDenoiser::eGBufferDenoised);
      inputBuffer.sampler = m_resources.linearSampler;
    }
  }
#endif
  // The DLSS hand-off, shown in place of the denoiser's view while the still's denoiser takes over from DLSS
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer)
  {
    if(const VkDescriptorImageInfo* handoff = m_pathTracer.handoffImage(m_resources))
    {
      inputBuffer         = *handoff;
      inputBuffer.sampler = m_resources.linearSampler;
    }
  }

#if defined(USE_DLSS)
  // Displaying or not DLSS guide buffer.
  if(Dlss* dlss = activeDlss())
  {
    if(auto guide = dlss->activeGuideImage())
    {
      inputBuffer         = guide->image;
      inputBuffer.sampler = m_resources.linearSampler;
      gbufSize            = guide->extent;
      usingGuideBuffer    = true;

      // Clear the output image to a distinct color so the DLSS render-resolution borders are
      // visible when the guide buffer is smaller than the display.
      VkImageSubresourceRange range = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
      vkCmdClearColorImage(cmd, m_resources.gBuffers.getColorImage(Resources::eImgTonemapped), VK_IMAGE_LAYOUT_GENERAL,
                           &kBackgroundClearColor, 1, &range);
      // Barrier: clear must complete before tonemapper compute shader runs
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);
    }
  }
#endif

  // Disable tonemapping for debug buffers or guide buffers (display raw values)
  // the image pre-exposed (Settings::ptOutputScale): its exposure that much less
  shaderio::TonemapperData tonemapperData = m_resources.shownTonemapper();
  // (the Time view's colours are display values too, though its paths are the shaded image's)
  // (the rasterizer's two views of its light are of light as well: seen at the picture's exposure)
  const bool               vizNormal      = (m_resources.settings.visualization == shaderio::Visualization::eRendered
                          || m_resources.settings.visualization == shaderio::Visualization::eClay
                          || m_resources.settings.visualization == shaderio::Visualization::eLightDirect
                          || m_resources.settings.visualization == shaderio::Visualization::eLightBounced)
                         && !PathTracer::pixelTimeOn(m_resources);
  if(!vizNormal || usingGuideBuffer)
    tonemapperData.isActive = 0;
  if(bypassTonemapper)
    tonemapperData.isActive = 0;
  tonemapperData.falseColor = m_falseColor ? 1 : 0;
  // The Samples view in place of the picture, on a still whose pixels count their samples (sampleCounts):
  // no lens, bloom or HDR image for it, which an HDR display then shows as the SDR image whole
  const std::optional<PathTracer::SampleCounts> sampleCounts =
      m_sampleMapOn && vizNormal && !usingGuideBuffer && !bypassTonemapper ? m_pathTracer.sampleCounts() : std::nullopt;
  // the grain moves with each frame drawn, as film's does, and holds on a finished still
  tonemapperData.grainSeed = uint32_t(m_resources.drawnFrameCount);

  // The hair softened (HairBlur) and the rain in the air (Rain), part of the picture an .exr keeps; then the lens's bend and fringes
  // (Lens), the glow and the star (Bloom), then the shadows lifted and the highlights held (local
  // exposure), on what the tone mapper and the HDR output take, not on a debug or guide view; an .exr
  // keeps the image without them (m_tonemapInput below)
  const bool  picture  = vizNormal && !usingGuideBuffer && !bypassTonemapper && tonemapperData.isActive && !sampleCounts;
  const float exposure = tonemapperData.autoExposure ? 1.0F : tonemapperData.exposure;
  if(picture && m_hairBlur.active() && m_resources.settings.renderSystem == RenderingMode::eRasterizer)
  {
    auto blurSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Hair blur");
    inputBuffer      = m_hairBlur.cmdApply(cmd, m_resources, inputBuffer, gbufSize, m_rasterizer.hairMask(m_resources),
                                           m_rasterizer.hairMaskExtent(), exposure);
  }
  if(picture && m_rain.active())
  {
    auto rainSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Rain");
    inputBuffer      = m_rain.cmdApply(cmd, m_resources, inputBuffer, gbufSize,
                                       {.view        = m_cameraManip->getViewMatrix(),
                                        .proj        = m_cameraManip->getPerspectiveMatrix(),
                                        .depthExtent = m_pathTracer.depthExtent(gbufSize)},
                                       m_profilerGpuTimer);
  }
  // ... and the smoke, the dust and the sparks (Puffs)
  if(picture && m_puffs.active())
  {
    auto       puffsSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Puffs");
    const bool traced       = m_resources.settings.renderSystem == RenderingMode::ePathtracer;
    inputBuffer             = m_puffs.cmdApply(cmd, m_resources, inputBuffer, gbufSize,
                                               {.view         = m_cameraManip->getViewMatrix(),
                                                .proj         = m_cameraManip->getPerspectiveMatrix(),
                                                .depthExtent  = traced ? m_pathTracer.depthExtent(gbufSize) : gbufSize,
                                                .jitter       = traced ? glm::vec2(0.0F) : m_rasterizer.drawnJitter(),
                                                .jitterExtent = traced ? glm::vec2(1.0F) : m_rasterizer.drawnExtent(),
                                                .scale        = traced ? m_resources.settings.ptOutputScale : 1.0F,
                                                .probes       = traced ? nullptr : m_rasterizer.probeTable()});
  }
  const VkDescriptorImageInfo unbloomed = inputBuffer;
  // the view metered for the exposure adapting to it: the light, before the lens and what follows
  if(picture && m_exposureAdapt.on())
    m_exposureAdapt.cmdMeter(cmd, m_resources, unbloomed, m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgTonemapped), gbufSize);
  if(picture && m_lens.active())
  {
    auto lensSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Lens");
    inputBuffer      = m_lens.cmdApply(cmd, m_resources, inputBuffer, gbufSize, overlaysShown());
  }
  else
    m_lens.skipped();
  if(picture && m_bloom.active())
  {
    auto bloomSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Bloom");
    inputBuffer       = m_bloom.cmdApply(cmd, m_resources, inputBuffer, gbufSize, exposure);
  }
  if(picture && m_localExposure.active())
  {
    auto localSection = m_profilerGpuTimer.cmdFrameSection(cmd, "Local exposure");
    inputBuffer       = m_localExposure.cmdApply(cmd, m_resources, inputBuffer, gbufSize, exposure, m_profilerGpuTimer);
  }

  m_resources.tonemapper.runCompute(cmd, gbufSize, tonemapperData, inputBuffer,
                                    m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgTonemapped));
  if(sampleCounts)
    m_sampleMap.cmdDraw(cmd, sampleCounts->image, m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgTonemapped),
                        gbufSize, sampleCounts->minSamples, m_resources.settings.maxSamples);

  // The HDR image from the same input and settings, while frames are HDR. Not for a DLSS guide view,
  // drawn into a corner of the SDR image, nor with auto exposure, which only the SDR tonemapper
  // measures: those frames show the SDR image whole (HdrOutput::cmdFinish).
  if(!usingGuideBuffer && !bypassTonemapper && !tonemapperData.autoExposure && !sampleCounts)
    m_hdrOutput.cmdTonemap(cmd, m_resources, gbufSize, tonemapperData, inputBuffer);
  // What an .exr saved from this frame is made from (saveExr)
  m_tonemapInput = {.image = unbloomed, .size = gbufSize, .data = tonemapperData};

  // Barrier: tonemapper compute writes must be visible to both the DLSS-NR compute pass (which
  // reads eImgTonemapped immediately after tonemap()) and the silhouette fragment shader.
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);

  // NR post-process is only valid on the main rendered path (not guide buffers, viz modes, or bypassed tonemapper).
  return vizNormal && !usingGuideBuffer && !bypassTonemapper && !sampleCounts;
}

//--------------------------------------------------------------------------------------------------
// Whether this frame draws something over the picture, in the image as rendered: the selection's
// outline, the grid, the gizmo or the helpers' lines (as the frame before left them; they are synced
// after the tone mapper). A screenshot's frame draws none. The lens keeps such a frame straight.
bool GltfRenderer::overlaysShown() const
{
  return m_screenshotPending.empty() && (!m_resources.selectedRenderNodes.empty() || m_visualHelpers.shouldRender());
}

//--------------------------------------------------------------------------------------------------
// Render the silhouette of the selected object(s)
//
// Selection visualization uses an ObjectID buffer (R32_UINT, filled on frame 0 by the path tracer
// with the first-hit render node ID per pixel) and a selection bitmask (one bit per
// render node). The silhouette compute shader reads ObjectID per pixel, checks the bitmask, and
// applies a Sobel edge filter where the bit is set, then composites the outline onto the image.
void GltfRenderer::silhouette(VkCommandBuffer cmd)
{
  // The hover's outline first, pale, so the selection's lies over it where they are the same item;
  // only from object IDs that are the picture's (hoverDraws)
  const bool hover = hoverDraws() && !m_resources.hoveredRenderNodes.empty();
  // Run the silhouette pass only when something is selected (one primitive or a node and its branch)
  // or hovered.
  if(m_resources.selectedRenderNodes.empty() && !hover)
    return;
  NVVK_DBG_SCOPE(cmd);  // <-- Helps to debug in NSight
  auto timerSection = m_profilerGpuTimer.cmdFrameSection(cmd, __FUNCTION__);
  if(hover)
    cmdOutline(cmd, m_resources.hoveredRenderNodes, m_resources.hoverBitMask, m_resources.bHoverBitMask, kHoverColor);
  if(!m_resources.selectedRenderNodes.empty())
    cmdOutline(cmd, m_resources.selectedRenderNodes, m_resources.selectionBitMask, m_resources.bSelectionBitMask,
               m_resources.settings.silhouetteColor);
}

// One silhouette: the CPU bitmask rebuilt from `renderNodes` and uploaded, then the silhouette compute
// in `color`.
void GltfRenderer::cmdOutline(VkCommandBuffer cmd, const std::unordered_set<int>& renderNodes, std::vector<uint32_t>& mask,
                              nvvk::Buffer& buffer, const glm::vec3& color)
{
  // Rebuild the bitmask and ensure its GPU buffer exists and is up to date.
  int numRenderNodes = static_cast<int>(m_resources.gpuView().renderNodeCapacity());
  Resources::fillBitMask(mask, renderNodes, numRenderNodes);
  const VkDeviceSize bitmaskBytes = mask.size() * sizeof(uint32_t);
  if(bitmaskBytes > 0)
  {
    // Build or update the bitmask buffer, a power of two of the bytes it needs (render node capacity
    // grows in powers of two); a smaller one goes once no frame in flight reads it
    if(buffer.buffer == VK_NULL_HANDLE || buffer.bufferSize < bitmaskBytes)
    {
      if(buffer.buffer != VK_NULL_HANDLE)
        m_app->submitResourceFree([alloc = &m_resources.allocator, old = buffer]() mutable { alloc->destroyBuffer(old); });
      buffer = {};
      NVVK_CHECK(m_resources.allocator.createBuffer(buffer, std::bit_ceil(bitmaskBytes),
                                                    VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT
                                                        | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
                                                    VMA_MEMORY_USAGE_CPU_TO_GPU));
      NVVK_DBG_NAME(buffer.buffer);
    }

    // In case the bitmask is too large (> 524,288 render nodes), we need to update it in chunks
    constexpr VkDeviceSize kMaxCmdUpdateSize = 65536;
    for(VkDeviceSize offset = 0; offset < bitmaskBytes; offset += kMaxCmdUpdateSize)
    {
      const VkDeviceSize chunkSize = std::min(kMaxCmdUpdateSize, bitmaskBytes - offset);
      vkCmdUpdateBuffer(cmd, buffer.buffer, offset, chunkSize, reinterpret_cast<const uint8_t*>(mask.data()) + offset);
    }
    nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  }

  std::vector<VkDescriptorImageInfo> imageInfos = {
      m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgSelection),
      m_resources.gBuffers.getColorStorageImageInfo(Resources::eImgTonemapped),
  };
  VkDescriptorBufferInfo bitmaskBufferInfo = {buffer.buffer, 0, bitmaskBytes};
  m_silhouette.setColor(color);
  m_silhouette.dispatch(cmd, m_resources.gBuffers.getSize(), imageInfos, bitmaskBufferInfo, static_cast<uint32_t>(mask.size()));
  // the next outline's compute, the overlays' fragment shaders
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
}

//--------------------------------------------------------------------------------------------------
// Render visual helpers (grid + transform gizmo) onto the tonemapped image
void GltfRenderer::renderVisualHelpers(VkCommandBuffer cmd)
{
  // Sync grid and snap settings to visual helpers
  m_visualHelpers.grid.setVisible(m_resources.settings.showGrid);
  m_visualHelpers.grid.style().baseUnit = m_resources.settings.gridUnit;
  m_visualHelpers.transform.setSnapEnabled(m_resources.settings.snapEnabled);
  m_visualHelpers.transform.setSnapValues(m_resources.settings.snapMove, m_resources.settings.snapRotation, m_resources.settings.snapScale);
  m_visualHelpers.transform.setTransformSpace(m_resources.settings.gizmoLocal ? TransformHelperVk::TransformSpace::eLocal :
                                                                               TransformHelperVk::TransformSpace::eWorld);

  // Sync gizmo attachment from selection state
  updateGizmoAttachment();

  if(!m_visualHelpers.shouldRender())
    return;

  NVVK_DBG_SCOPE(cmd);

  const VkExtent2D size = m_resources.gBuffers.getSize();
  glm::vec2        viewportSize(static_cast<float>(size.width), static_cast<float>(size.height));
  // The path tracer writes depth at the size it traces, from the depth image's corner: a DLSS frame at
  // DLSS's input size, a still's frames at the image's own. Not by whether DLSS is up: it stays up
  // through a still it handed to the accumulation, whose depth is full-size.
  const VkExtent2D depthExtent = m_resources.settings.renderSystem == RenderingMode::ePathtracer ? m_pathTracer.depthExtent(size) : size;
  const glm::vec2  depthBufferSize(static_cast<float>(depthExtent.width), static_cast<float>(depthExtent.height));

  m_visualHelpers.render(cmd, m_resources.gBuffers.getColorImage(Resources::eImgTonemapped),
                         m_resources.gBuffers.getColorAttachmentView(Resources::eImgTonemapped), m_resources.descriptorSet,
                         m_cameraManip->getViewMatrix(), m_cameraManip->getPerspectiveMatrix(), viewportSize, depthBufferSize);
}

//--------------------------------------------------------------------------------------------------
// Set DLSS hardware/extension availability per NGX feature (Ray Reconstruction / Super Resolution).
// This should be called early, before any DLSS initialization occurs.
void GltfRenderer::setDlssHardwareAvailability(bool rrAvailable, bool srAvailable)
{
  m_resources.settings.dlssRrHardwareAvailable = rrAvailable;
  m_resources.settings.dlssSrHardwareAvailable = srAvailable;
}

//--------------------------------------------------------------------------------------------------
// Set Shader Execution Reordering (VK_EXT_ray_tracing_invocation_reorder) availability. Call
// before the path tracer is attached: it decides whether SER is compiled into the shader.
void GltfRenderer::setSerAvailable(bool available)
{
  m_resources.settings.serHardwareAvailable = available;
}

//--------------------------------------------------------------------------------------------------
// VK_KHR_shader_clock's device clock (shaderDeviceClock): the Time view times each pixel by it
void GltfRenderer::setShaderClockAvailable(bool available)
{
  m_resources.settings.shaderClockAvailable = available;
}

//--------------------------------------------------------------------------------------------------
// The Time view: each pixel coloured by how long its thread ran against the frame's average
// (pixel_time.h.slang), and the frame's time by what the pixels show for the observer
void GltfRenderer::setPixelTime(bool on)
{
  if(m_resources.settings.pixelTime == on)
    return;
  m_resources.settings.pixelTime = on;
  m_pixelTimeLast                = {};
  resetFrame();
}

void GltfRenderer::updatePixelTimes()
{
  std::optional<pixel_time::Reading> reading = m_pathTracer.takePixelTimeReading();
  if(!reading || !PathTracer::pixelTimeOn(m_resources))
    return;
  // a few times a second: the sums of one frame of millions of pixels hardly move between frames; the
  // log of a run without a host every few seconds
  const auto now = std::chrono::steady_clock::now();
  if(m_pixelTimeLast != std::chrono::steady_clock::time_point{}
     && now - m_pixelTimeLast < (m_pixelTimeObserver ? kPixelTimeEvery : kPixelTimeLogEvery))
    return;
  m_pixelTimeLast = now;
  if(!m_pixelTimeObserver)
  {
    logPixelTimes(*reading);
    return;
  }
  PixelTimes times{.ticks = reading->ticks, .samples = reading->samples, .counting = reading->counting};
  for(const pixel_time::Slot& slot : reading->slots)
  {
    PixelTimes::Part part{.ticks = slot.ticks, .samples = slot.samples};
    if(slot.slot == shaderio::kPixelTimeGround)
      part.kind = PixelTimes::Kind::eGround;
    else if(slot.slot == shaderio::kPixelTimeWater)
      part.kind = PixelTimes::Kind::eWater;
    else if(slot.slot >= shaderio::kPixelTimeOther)
    {
      part.kind = PixelTimes::Kind::eMesh;
      if(slot.slot >= shaderio::kPixelTimeInstance)
        part.pick = instancePickAt(int(slot.slot - shaderio::kPixelTimeInstance), 0);
    }
    times.parts.push_back(part);
  }
  m_pixelTimeObserver(times);
}

// The Time view's sums in the log, by the entity each instance draws (a run without a host to name props)
void GltfRenderer::logPixelTimes(const pixel_time::Reading& reading)
{
  std::vector<pixel_time::Group> groups;
  for(const pixel_time::Slot& slot : reading.slots)
  {
    std::string key = slot.slot == shaderio::kPixelTimeSky    ? "sky" :
                      slot.slot == shaderio::kPixelTimeGround ? "ground" :
                      slot.slot == shaderio::kPixelTimeWater  ? "water" :
                                                                "other";
    if(slot.slot >= shaderio::kPixelTimeInstance && m_resources.retainedGpu)
      if(const rs::Residency::Instance* inst = m_resources.retainedGpu->residency().instance(slot.slot - shaderio::kPixelTimeInstance))
        if(const rs::Entity* entity = hostScene().entity(inst->entity))
          key = entity->name.empty() ? "entity " + std::to_string(inst->entity.index) : entity->name;
    groups.push_back({.key = std::move(key), .ticks = slot.ticks, .samples = slot.samples});
  }
  std::string line;
  for(const pixel_time::Share& share : pixel_time::shares(groups, 8, "the rest"))
    line += fmt::format("{}{} {:.1f}% (x{:.2f})", line.empty() ? "" : ", ", share.key, 100.0 * share.share, share.cost);
  // the frame's average a sample: the clock's ticks (nanoseconds on NVIDIA), or the count
  const double perSample = reading.samples > 0 ? double(reading.ticks) / double(reading.samples) : 0.0;
  LOGI("[time] %llu samples, %s %.2f a sample: %s\n", static_cast<unsigned long long>(reading.samples),
       pixel_time::countingName(reading.counting), perSample, line.c_str());
}

//--------------------------------------------------------------------------------------------------
// Names of the extensions enabled on the device. Call before the path tracer is attached, which
// reads them (pipeline statistics).
void GltfRenderer::setDeviceExtensions(std::vector<std::string> extensions)
{
  m_resources.deviceExtensions = std::move(extensions);
}

//--------------------------------------------------------------------------------------------------
// Set Opacity Micromap (VK_KHR_opacity_micromap) availability: whether the device supports it, and
// whether the user enabled it (--useOpacityMicromap). When unavailable, the
// EXT_mesh_opacity_micromap glTF extension is ignored. Call early, before scene creation.
void GltfRenderer::setOpacityMicromapAvailable(bool hardware, bool enabled)
{
  m_resources.settings.opacityMicromapMissing   = enabled && !hardware;
  m_resources.settings.opacityMicromapSupported = hardware && enabled;
}

//--------------------------------------------------------------------------------------------------
// Clear the G-Buffer
void GltfRenderer::clearGbuffer(VkCommandBuffer cmd)
{
  VkImageSubresourceRange range = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
  vkCmdClearColorImage(cmd, m_resources.gBuffers.getColorImage(Resources::eImgTonemapped), VK_IMAGE_LAYOUT_GENERAL,
                       &kBackgroundClearColor, 1, &range);

  // Ensure the clear operation completes before any subsequent reads from this image
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}

//--------------------------------------------------------------------------------------------------
// Create the uniform buffer for frame-specific data: per-frame camera matrices, environment
// settings and debug information, updated each frame.
//
void GltfRenderer::createResourceBuffers()
{
  // Create the buffer of the current camera transformation, changing at each frame
  NVVK_CHECK(m_resources.allocator.createBuffer(m_resources.bFrameInfo, sizeof(shaderio::SceneFrameInfo),
                                                VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
                                                VMA_MEMORY_USAGE_CPU_TO_GPU));
  NVVK_DBG_NAME(m_resources.bFrameInfo.buffer);
}

//--------------------------------------------------------------------------------------------------
// Create the descriptor set and the pipelines
// There are two descriptor: one for the textures (set) and one (push) for the top level acceleration structure and the default output image
// There are two pipelines: one for the PathTracer and one for the Rasterizer
// The descriptor set is shared between the two pipelines
void GltfRenderer::createDescriptorSets()
{
  // Reserve texture descriptors (m_maxTextures from renderer.hpp, clamped to device limits)
  VkPhysicalDeviceProperties deviceProperties;
  vkGetPhysicalDeviceProperties(m_app->getPhysicalDevice(), &deviceProperties);
  m_maxTextures = std::min(m_maxTextures, deviceProperties.limits.maxDescriptorSetSampledImages - 1);  // Set limits of sample textures (defaut: 100 000)
  m_maxSamplers = std::min(m_maxTextures, deviceProperties.limits.maxDescriptorSetSamplers - 1);

  // 0: Descriptor SET: scene material images (SAMPLED_IMAGE) and samplers (SAMPLER) are now separate
  // bindless arrays instead of one combined-image-sampler array (see GltfTextureInfo.index/samplerIndex).
  m_resources.descriptorBinding[0].addBinding(shaderio::BindingPoints::eTextures, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                              m_maxTextures, VK_SHADER_STAGE_ALL, nullptr,
                                              VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                                                  | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
  m_resources.descriptorBinding[0].addBinding(shaderio::BindingPoints::eSamplers, VK_DESCRIPTOR_TYPE_SAMPLER,
                                              m_maxSamplers, VK_SHADER_STAGE_ALL, nullptr,
                                              VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                                                  | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
  // 2D IBL/transmission textures (see shaderio.h HDR_* indices):
  //   [0] HDR_IMAGE_INDEX   lat-long HDR environment image
  //   [1] HDR_LUT_INDEX     GGX split-sum BRDF LUT
  //   [2] HDR_SHEEN_INDEX   Charlie sheen directional-albedo LUT (raster only)
  //   [3] HDR_OPAQUE_INDEX  opaque-pass color capture for screen-space transmission (raster only)
  // PARTIALLY_BOUND lets the path tracer leave slots [2]/[3] unbound.
  m_resources.descriptorBinding[0].addBinding(shaderio::BindingPoints::eTexturesHdr, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              HDR_TEXTURE_COUNT, VK_SHADER_STAGE_ALL, nullptr,
                                              VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                                                  | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
  // Prefiltered HDR cubemaps: [0] diffuse Lambertian, [1] GGX glossy.
  m_resources.descriptorBinding[0].addBinding(shaderio::BindingPoints::eTexturesCube,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2, VK_SHADER_STAGE_ALL, nullptr,
                                              VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT
                                                  | VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
  NVVK_CHECK(m_resources.descriptorBinding[0].createDescriptorSetLayout(
      m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, &m_resources.descriptorSetLayout[0]));
  NVVK_DBG_NAME(m_resources.descriptorSetLayout[0]);

  // Pool sizes are derived from descriptorBinding[0] (now SAMPLED_IMAGE + SAMPLER for the scene, plus
  // COMBINED_IMAGE_SAMPLER for the HDR/cube arrays). Each nvapp::ImTexture (viewport: 1, DLSS guides: 8,
  // and a margin) additionally uses one VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE descriptor.
  constexpr uint32_t                kImTextureMaxSets = 15;
  std::vector<VkDescriptorPoolSize> poolSize          = m_resources.descriptorBinding[0].calculatePoolSizes();
  poolSize.push_back({VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kImTextureMaxSets});
  VkDescriptorPoolCreateInfo dpoolInfo = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT |  // allows descriptor sets to be updated after they have been bound to a command buffer
               VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,  // individual descriptor sets can be freed from the descriptor pool
      .maxSets       = kImTextureMaxSets + 1,                      // ImTexture sets + the scene texture set
      .poolSizeCount = uint32_t(poolSize.size()),
      .pPoolSizes    = poolSize.data(),
  };
  NVVK_CHECK(vkCreateDescriptorPool(m_device, &dpoolInfo, nullptr, &m_resources.descriptorPool));
  NVVK_DBG_NAME(m_resources.descriptorPool);

  VkDescriptorSetAllocateInfo allocInfo = {
      .sType              = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool     = m_resources.descriptorPool,
      .descriptorSetCount = 1,
      .pSetLayouts        = &m_resources.descriptorSetLayout[0],
  };
  NVVK_CHECK(vkAllocateDescriptorSets(m_device, &allocInfo, &m_resources.descriptorSet));
  NVVK_DBG_NAME(m_resources.descriptorSet);


  // 1: Descriptor PUSH: top level acceleration structure and the output image
  m_resources.descriptorBinding[1].addBinding(shaderio::BindingPoints::eTlas,
                                              VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_ALL);
  m_resources.descriptorBinding[1].addBinding(shaderio::BindingPoints::eOutImages, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                              shaderio::OutputImage::eOutputImageSlots, VK_SHADER_STAGE_ALL);
  m_resources.descriptorBinding[1].addBinding(shaderio::BindingPoints::eOutDepth, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                                              VK_SHADER_STAGE_ALL);

  NVVK_CHECK(m_resources.descriptorBinding[1].createDescriptorSetLayout(m_device, VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                                                        &m_resources.descriptorSetLayout[1]));
  NVVK_DBG_NAME(m_resources.descriptorSetLayout[1]);
}

void GltfRenderer::setRenderSystem(RenderingMode mode)
{
  if(m_resources.settings.renderSystem == mode)
    return;
  m_resources.settings.renderSystem = mode;
  onRenderSystemChanged();
}

//--------------------------------------------------------------------------------------------------
// Recompile the active renderer's shaders and show the result.
// SYNC NOTE: the recompile destroys live pipelines, so the queue must be drained first.
bool GltfRenderer::reloadShaders()
{
  vkQueueWaitIdle(m_app->getQueue(0).queue);
  const bool compiled = compileShaders();
  resetFrame();
  return compiled;
}

//--------------------------------------------------------------------------------------------------
// Recompile the shaders of the current renderer.
bool GltfRenderer::compileShaders()
{
  nvutils::ScopedTimer st(__FUNCTION__);
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer)
  {
    return m_pathTracer.reloadShader(m_resources);
  }
  return m_rasterizer.compileShader(m_resources, true);
}

//--------------------------------------------------------------------------------------------------
// Reset the frame counter
void GltfRenderer::resetFrame(bool sceneChanged)
{
  m_resources.frameCount = -1;
  m_framesSinceChange    = 0;
  if(sceneChanged)
    m_resources.sceneChanges++;
}

void GltfRenderer::cameraCut()
{
  m_cameraCut = true;
  m_exposureAdapt.cut();
  resetFrame(/*sceneChanged=*/false);  // drawn even if the new view is the old one
}

//--------------------------------------------------------------------------------------------------
// Update the frame counter
// This is called every frame to update the frame counter or to reset it if the camera has changed
// The frame counter is used to limit the number of frames rendered
// If the frame counter is greater than the maximum number of frames, the rendering stops
// Returns true if the frame counter is less than the maximum number of frames
bool GltfRenderer::updateFrameCounter()
{

  static nvutils::CameraManipulator::Camera ref_camera{};

  const auto currentCamera = m_cameraManip->getCamera();

  if(ref_camera != currentCamera)
  {
    resetFrame(/*sceneChanged=*/false);
    ref_camera = currentCamera;
  }
  // kept live (the `liveWhenStill` setting): every frame as a camera move's, so the view stays the
  // moving one and draws on
  else if(m_resources.settings.liveWhenStill)
    resetFrame(/*sceneChanged=*/false);

  if(m_resources.accumulationComplete())
  {
    return false;
  }
  // a drape on its way (setStillPaused): what the still would refine is about to change
  if(m_stillPaused && m_framesSinceChange >= kPausedStillFrames)
    return false;
  m_framesSinceChange++;
  // The rasterizer's image is complete after one frame, or once its bounced light has settled where it
  // has probes: drawing it again changes nothing, and a drawn-frame count that stands still is what lets
  // the frame stream idle (frame_stream.cpp). A
  // dirty scene still draws (the caller ORs this with its dirty flags). Not with DLSS on, whose
  // super-resolution accumulates its jittered frames.
  if(m_resources.settings.renderSystem == RenderingMode::eRasterizer && m_resources.frameCount >= 1)
  {
#if defined(USE_DLSS)
    const bool dlssActive = m_rasterizer.getDlss() && m_rasterizer.getDlss()->isActive();
#else
    const bool dlssActive = false;
#endif
    // (the count waits at 1 meanwhile, as below: these frames are no accumulation for its bound to end)
    if(!dlssActive)
      return m_framesSinceChange <= m_rasterizer.framesToSettle(m_resources);
  }
  // The DLSS frames of a hand-off delay are no part of the accumulation: the count waits at 1 (frame
  // 0 was DLSS's) so the frame bound cannot end the still before it begins. They draw all the same.
  if(m_resources.settings.renderSystem == RenderingMode::ePathtracer && m_resources.frameCount >= 1 && m_pathTracer.dlssHandoffDelayPending())
    return true;
  m_resources.frameCount++;
  return true;
}

//--------------------------------------------------------------------------------------------------
// Destroy the resources
// Resource cleanup follows a specific order to prevent validation errors:
// 1. First flush any pending command buffers to ensure GPU work is complete
// 2. Then destroy higher-level objects before their dependencies
// 3. Finally clean up allocator after all resources using it are destroyed
// This ensures proper synchronization and prevents use-after-free errors
void GltfRenderer::destroyResources()
{

  m_loadPipeline.destroy();
  m_resources.retainedGpu.reset();  // while the allocator, the uploader and the sampler pool live
  m_resources.retainedSpare.reset();

  m_resources.allocator.destroyBuffer(m_resources.bFrameInfo);
  if(m_resources.bSelectionBitMask.buffer != VK_NULL_HANDLE)
    m_resources.allocator.destroyBuffer(m_resources.bSelectionBitMask);
  if(m_resources.bHoverBitMask.buffer != VK_NULL_HANDLE)
    m_resources.allocator.destroyBuffer(m_resources.bHoverBitMask);

  vkDestroyDescriptorSetLayout(m_device, m_resources.descriptorSetLayout[0], nullptr);
  vkDestroyDescriptorSetLayout(m_device, m_resources.descriptorSetLayout[1], nullptr);
  vkDestroyDescriptorPool(m_device, m_resources.descriptorPool, nullptr);
  vkDestroyCommandPool(m_device, m_transientCmdPool, nullptr);

  m_profilerGpuTimer.deinit();
  {
#ifdef USE_NVMCP
    // Automation (MCP) reads the timeline from a worker thread under this same lock, so take it
    // here: the release only happens once no read is in flight, and every later read sees nullptr.
    const std::lock_guard<std::mutex> lock(m_profilerTimelineMutex);
#endif
    g_profilerManager.destroyTimeline(m_profilerTimeline);
    m_profilerTimeline = nullptr;
  }
  m_silhouette.deinit(m_resources);
  m_hdrOutput.deinit(m_resources);
  m_rain.deinit(m_resources);
  m_puffs.deinit();
  m_lens.deinit(m_resources);
  m_hairBlur.deinit(m_resources);
  m_bloom.deinit(m_resources);
  m_localExposure.deinit(m_resources);
  m_exposureAdapt.deinit(m_resources);
  m_sampleMap.deinit(m_resources);
  if(m_wipeFrame.image)
    m_resources.allocator.destroyImage(m_wipeFrame);
  m_wipeFrame = {};
  m_skyAway.deinit(m_resources);
  m_skyBruneton.deinit(m_resources);
  m_envBaker.deinit(m_resources);
  m_skyClouds.deinit(m_resources);
  m_resources.allocator.destroyBuffer(m_nightStars);
  m_resources.allocator.destroyBuffer(m_nightStarCells);

  m_resources.tonemapper.deinit();
  m_resources.appMemoryTracker.untrack("GBuffers", m_resources.gBuffers, Resources::eImgCount);
  m_resources.tonemappedUi.deinit();
  m_resources.gBuffers.deinit();
  m_resources.hdrIbl.deinit();
  m_resources.hdrDome.deinit();
  m_resources.samplerPool.deinit();
  m_resources.staging.deinit();
  m_rayPicker.deinit();
  m_resources.allocator.deinit();
}



