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

//
// rs::GpuBackend without a GPU, for the residency tests (docs: daz-viewer
// docs/retained-scene-plan.md, "The seam"). It keeps what the GPU would hold, so a test (and from
// P3a1 the ResidencyOracle) can read it back:
//  - shadow bytes per buffer, at fake device addresses from an OffsetAllocator (16-byte units);
//  - each BLAS's input and a hash of the bytes it was built or refitted from, and each opacity
//    micromap's inputs (a BLAS linking a dead micromap, or a micromap destroyed while a BLAS links
//    it, is an error);
//  - each TLAS's rows and how it was last built;
//  - the texture and sampler descriptor tables, barriers and deform dispatches in call order;
//  - a frame clock with N frames in flight that runs a retire closure N frames after it was queued,
//    as nvapp::Application's free queue does; and the waitIdle calls.
//  - deform dispatches run on the shadow bytes as the shaders would, so the outputs can be read back.
// Misuse (a dead handle, a range past a buffer's end, an invalid refit or TLAS update, a write into
// a buffer an earlier frame may still read with no frame-to-write barrier first, a read of what a
// pass wrote with no barrier between) is recorded in errors() rather than thrown, so a test can
// assert there was none.
//

#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "scene_gpu_backend.hpp"

#include <cstring>
#include <span>

#include <glm/glm.hpp>

#include "shaders/unit_vector_pack.h.slang"

namespace OffsetAllocator {
class Allocator;
}

namespace rs {

// A vertex stream's normals or tangents, a uint each (shaders/unit_vector_pack.h.slang), read back as the
// shaders read them
inline std::vector<glm::vec3> streamNormals(std::span<const std::byte> bytes)
{
  std::vector<uint32_t> packed(bytes.size() / 4);
  std::memcpy(packed.data(), bytes.data(), packed.size() * 4);
  std::vector<glm::vec3> out(packed.size());
  for(size_t i = 0; i < out.size(); i++)
    out[i] = shaderio::unpackUnitVector(packed[i]);
  return out;
}

inline std::vector<glm::vec4> streamTangents(std::span<const std::byte> bytes)
{
  std::vector<uint32_t> packed(bytes.size() / 4);
  std::memcpy(packed.data(), bytes.data(), packed.size() * 4);
  std::vector<glm::vec4> out(packed.size());
  for(size_t i = 0; i < out.size(); i++)
    out[i] = shaderio::unpackTangent(packed[i]);
  return out;
}

class FakeGpuBackend : public GpuBackend
{
public:
  struct Buffer
  {
    BufferDesc             desc;
    uint64_t               address = 0;
    std::vector<std::byte> bytes;
    uint32_t               allocOffset   = 0;  // the OffsetAllocator allocation behind the address
    uint32_t               allocMetadata = 0;
    uint64_t               createdFrame  = 0;
    bool                   noMemory      = false;  // it found none (setMemoryLimit)
  };
  struct Image
  {
    std::string name, uri;
    bool        srgb = false;
    ImageInfo   info;
  };
  struct Blas
  {
    BlasInput       input;
    AccelBuildFlags flags       = 0;
    uint64_t        contentHash = 0;  // positions and indices at the last build or refit
    bool            compacted   = false;
    uint32_t        builds      = 0;
    uint32_t        refits      = 0;
    uint64_t        builtFrame  = 0;  // the frame of its last build or refit
    uint64_t        sizedFrame  = 0;  // the frame of its last build, whose compacted size a later frame reads
    bool            noMemory    = false;  // it found none (setMemoryLimit)
  };
  struct Micromap
  {
    std::vector<unsigned char> data, triangles;
    uint32_t                   triangleStride = 0;
    std::vector<MicromapUsage> usages;
  };
  struct Tlas
  {
    uint32_t             capacity = 0;
    std::vector<TlasRow> rows;
    uint32_t             builds   = 0;
    uint64_t             builtFrame = 0;
  };

  explicit FakeGpuBackend(uint32_t framesInFlight = 3);
  ~FakeGpuBackend() override;

  // GpuBackend
  void         beginFrame() override;
  uint64_t     frame() const override { return m_frame; }
  void         retire(std::function<void()> closure) override;
  void         waitIdle() override;
  BufferHandle createBuffer(const BufferDesc& desc) override;
  bool         takeAllocationFailed() override { return std::exchange(m_allocationFailed, false); }
  // What it can hold at most, what is alive counted: a buffer (mayFail) or BLAS past it finds no memory
  void         setMemoryLimit(std::optional<uint64_t> bytes) { m_memoryLimit = bytes; }
  void         destroyBuffer(BufferHandle buffer) override;
  uint64_t     bufferAddress(BufferHandle buffer) const override;
  uint64_t     bufferSize(BufferHandle buffer) const override;
  void         upload(BufferHandle dst, uint64_t offset, std::span<const std::byte> bytes) override;
  void copyBuffer(BufferHandle src, uint64_t srcOffset, BufferHandle dst, uint64_t dstOffset, uint64_t size) override;
  // "decodes" what it is given: width and height as the source says (a "mips" one over its downscale),
  // two channels for two components, less the levels source.maxExtent leaves out; a source with nothing in it, or a uri
  // starting "missing", can't be read, and one starting "nomem" finds no GPU memory
  ImageHandle createImage(const ImageSource& source, ImageInfo& info) override;
  void dropPrefetch(const std::string& uri, bool) override { droppedPrefetches.push_back(uri); }
  std::vector<std::string> droppedPrefetches;
  void createImages(std::span<const ImageSource> sources, std::span<ImageHandle> images, std::span<ImageInfo> infos) override
  {
    m_imageBatches.push_back(sources.size());
    GpuBackend::createImages(sources, images, infos);
  }
  // the sizes of the createImages calls so far
  const std::vector<size_t>& imageBatches() const { return m_imageBatches; }
  // Decodes begun are made at the next takeDecodes, all in one createImages batch, unless held: a decode
  // still running on a worker
  uint64_t               startDecode(const ImageSource& source) override;
  std::vector<MadeImage> takeDecodes(uint64_t budget) override;
  void                   cancelDecode(uint64_t ticket) override;
  bool                   decodesReady() const override { return !m_decodesHeld && !m_decodes.empty(); }
  void                   holdDecodes(bool held) { m_decodesHeld = held; }
  // begun and not yet taken or cancelled, by name
  std::vector<std::string> decodesRunning() const;
  uint32_t                 decodesCancelled() const { return m_decodesCancelled; }
  // a chain's levels only: as createImage would make it with those left out, no decode counted
  ImageHandle copyImageLevels(ImageHandle image, uint32_t dropLevels, ImageInfo& info) override;
  uint32_t    imageCopies() const { return m_imageCopies; }
  // what is made from now on lies in system memory, until told otherwise
  void setSpilling(bool on) { m_spilling = on; }
  bool bufferSpilled(BufferHandle buffer) const override { return m_spilledBuffers.count(buffer.value) > 0; }
  bool imageSpilled(ImageHandle image) const override { return m_spilledImages.count(image.value) > 0; }
  bool accelSpilled(AccelHandle accel) const override { return m_spilledAccels.count(accel.value) > 0; }
  void        destroyImage(ImageHandle image) override;
  uint32_t                maxImageExtent() const override { return m_maxImageExtent; }
  std::optional<int64_t>  imageHeadroom() const override { return m_imageHeadroom; }
  // a source's width and height halved to 1, at 4 bytes a texel, for one with a uri starting "chain"
  std::optional<ImageChain> imageChain(const ImageSource& source) override;
  void setMaxImageExtent(uint32_t extent) { m_maxImageExtent = extent; }
  void setImageHeadroom(std::optional<int64_t> bytes) { m_imageHeadroom = bytes; }
  void        writeTextureDescriptor(uint32_t slot, ImageHandle image) override;
  void        writeSamplerDescriptor(uint32_t slot, const GpuSamplerDesc& desc) override;
  bool                       opacityMicromaps() const override { return m_opacityMicromaps; }
  void                       setOpacityMicromaps(bool built) { m_opacityMicromaps = built; }  // on by default
  AccelHandle                buildMicromap(const MicromapInput& input) override;
  AccelHandle buildBlas(const BlasInput& input, AccelBuildFlags flags) override;
  void        refitBlas(AccelHandle blas, const BlasInput& input) override;
  AccelHandle compactBlas(AccelHandle blas) override;
  AccelHandle createTlas(uint32_t capacity) override;
  void        buildTlasRows(AccelHandle tlas, std::span<const TlasRow> rows, std::span<const uint32_t> changed, bool everyRow) override;
  void        destroyAccel(AccelHandle accel) override;
  // as a driver might: kBlasBytesPerTriangle a triangle as built, kCompactedBlasBytesPerTriangle compacted,
  // kCompactedRefittableBlasBytesPerTriangle compacted when built to be refitted too
  uint64_t    accelBytes(AccelHandle accel) const override;
  uint64_t    buildScratchBytes() const override { return 0; }
  uint64_t    spilledBytes() const override { return m_spilledBuffers.size() + m_spilledImages.size() + m_spilledAccels.size(); }
  static constexpr uint64_t kBlasBytesPerTriangle = 64, kCompactedBlasBytesPerTriangle = 26, kCompactedRefittableBlasBytesPerTriangle = 56;
  // Everything alive on the fake device, retired or not: buffers, images and acceleration structures
  uint64_t    liveBytes() const;
  void        dispatchDeform(const DeformDispatch& dispatch) override;
  // shaders/hair_sim.h.slang's passes run as C++ over the buffers' bytes, the addresses in the HairBuffers
  // taken back to them, and recorded
  struct HairPass
  {
    uint32_t     pass = 0, count = 0;
    BufferHandle buffers;
  };
  void                         dispatchHair(uint32_t pass, uint32_t count, BufferHandle buffers) override;
  const std::vector<HairPass>& hairPasses() const { return m_hairPasses; }
  void        barrier(GpuBarrier barrier) override;
  // The means over the shader's own points of a pattern the image's name gives: "half", lit (white)
  // where U's fraction is at least 0.5 and black elsewhere; "mean=<v>" grey v; else white. Taken once
  // its frame has completed (its retire).
  uint64_t                   averageTexels(std::span<const shaderio::TexelTriangle> triangles) override;
  std::vector<TexelAverages> takeTexelAverages() override;
  uint32_t                   texelAveragesAsked() const { return m_texelAveragesAsked; }

  // What the GPU holds; nullptr for a dead or unknown handle
  const Buffer* buffer(BufferHandle buffer) const;
  const Image*  image(ImageHandle image) const;
  const Blas*     blas(AccelHandle blas) const;
  const Micromap* micromap(AccelHandle micromap) const;
  const Tlas*   tlas(AccelHandle tlas) const;
  // The live buffer bytes [address, address + size) fall in, or an empty span when no single live
  // buffer holds the whole range
  std::span<const std::byte> bytesAt(uint64_t address, uint64_t size) const;
  // The hash a BLAS built from this input now would get; 0 when its ranges don't resolve
  uint64_t contentHash(const BlasInput& input) const;

  const std::map<uint32_t, ImageHandle>&    textureDescriptors() const { return m_textureDescriptors; }
  const std::map<uint32_t, GpuSamplerDesc>& samplerDescriptors() const { return m_samplerDescriptors; }
  const std::vector<GpuBarrier>&            barriers() const { return m_barriers; }
  // every upload so far: buffer, offset, size
  struct UploadRecord
  {
    BufferHandle buffer;
    uint64_t     offset = 0, size = 0;
  };
  const std::vector<UploadRecord>&          uploads() const { return m_uploads; }
  void                                      clearUploads() { m_uploads.clear(); }
  const std::vector<DeformDispatch>&        deforms() const { return m_deforms; }
  uint32_t                                  framesInFlight() const { return m_framesInFlight; }
  uint32_t                                  waitIdleCount() const { return m_waitIdleCount; }
  size_t                                    pendingRetires() const { return m_retires.size(); }
  size_t                                    liveBuffers() const { return m_buffers.size(); }
  size_t                                    liveImages() const { return m_images.size(); }
  bool                                      hasImage(ImageHandle image) const { return m_images.count(image.value) != 0; }
  ImageInfo                                 imageInfo(ImageHandle image) const
  {
    const auto it = m_images.find(image.value);
    return it == m_images.end() ? ImageInfo{} : it->second.info;
  }
  size_t liveAccels() const { return m_blases.size() + m_tlases.size() + m_micromaps.size(); }
  const std::vector<std::string>&           errors() const { return m_errors; }
  // What the work recorded so far leaves unfenced for the frame's shading and tracing: uploads with
  // no transfer-to-shader barrier after them, builds with no build-to-trace barrier after them. (A
  // build that reads unfenced bytes, or a TLAS build over unfenced BLAS builds, is an error at once.)
  std::vector<std::string> unfencedForTheFrame() const;

  // The fake's address range: 16-byte units in a 32-bit allocator, from a base that no real buffer
  // address in a test could be confused with
  static constexpr uint64_t kAddressBase = 0x1000'0000'0000ull;
  static constexpr uint64_t kAddressUnit = 16;

private:
  struct Retire
  {
    uint64_t              frame;
    std::function<void()> closure;
  };

  void    error(std::string message);
  Buffer* liveBuffer(BufferHandle handle, const char* op);
  void    written(BufferHandle handle);
  // a write into a buffer from an earlier frame, which needs this frame's frame-to-write barrier first
  void    overwritten(const Buffer& b, const char* op);
  // a build reading [address, address + size): an error when its buffer was written unfenced
  void readByBuild(uint64_t address, const char* op);
  // a BLAS input's micromap link: a live micromap, its indices inside a live buffer
  void checkMicromapLink(const BlasInput& input, const char* op);

  uint32_t m_framesInFlight;
  uint64_t m_frame         = 0;
  std::vector<HairPass> m_hairPasses;
  struct TexelJob
  {
    TexelAverages         averages;
    std::shared_ptr<bool> done = std::make_shared<bool>(false);
  };
  std::vector<TexelJob> m_texelJobs;
  uint64_t              m_nextTexelTicket    = 1;
  uint32_t              m_texelAveragesAsked = 0;  // triangles, over every call
  uint64_t m_nextHandle    = 1;
  uint32_t m_waitIdleCount = 0;
  bool     m_opacityMicromaps = true;
  bool     m_allocationFailed = false;
  std::optional<uint64_t> m_memoryLimit;

  std::unique_ptr<OffsetAllocator::Allocator> m_addresses;
  std::unordered_map<uint64_t, Buffer>        m_buffers;
  std::unordered_map<uint64_t, Image>         m_images;
  uint32_t                                    m_maxImageExtent = 0;
  std::optional<int64_t>                      m_imageHeadroom;
  std::vector<size_t>                         m_imageBatches;
  std::map<uint64_t, HeldImageSource>         m_decodes;  // begun, by ticket
  uint64_t                                    m_nextDecode       = 1;
  bool                                        m_decodesHeld      = false;
  uint32_t                                    m_decodesCancelled = 0;
  uint32_t                                    m_imageCopies = 0;
  bool                                        m_spilling    = false;
  std::set<uint64_t>                          m_spilledBuffers, m_spilledImages, m_spilledAccels;
  std::vector<UploadRecord>                   m_uploads;
  std::unordered_map<uint64_t, Blas>          m_blases;
  std::unordered_map<uint64_t, Micromap>      m_micromaps;
  std::unordered_map<uint64_t, Tlas>          m_tlases;
  std::map<uint32_t, ImageHandle>             m_textureDescriptors;
  std::map<uint32_t, uint64_t>                m_slotShownSince;  // a texture slot in use: the frame it was first written in
  bool                                        m_inRetire = false;  // running the retire closures of beginFrame
  std::map<uint32_t, GpuSamplerDesc>          m_samplerDescriptors;
  std::vector<GpuBarrier>                     m_barriers;
  // buffers written since the last barrier that fences them for builds, and for shading; BLAS
  // builds or refits since the last build-to-build, and AS builds since the last build-to-trace
  std::set<uint64_t>                          m_writtenBeforeBuild, m_writtenBeforeShading;
  bool                                        m_blasBeforeTlas = false, m_buildsBeforeTrace = false;
  // deform outputs written since the last barrier that fences them for builds and shading, and for
  // the next deform pass; whether this frame has its frame-to-write barrier
  std::set<uint64_t>                          m_computeBeforeBuild, m_computeBeforeCompute;
  bool                                        m_frameFenced = false;
  std::vector<DeformDispatch>                 m_deforms;
  std::vector<Retire>                         m_retires;
  std::vector<std::string>                    m_errors;
};

}  // namespace rs
