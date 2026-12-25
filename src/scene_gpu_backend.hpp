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
// The only thing the retained scene's residency layer calls on the GPU (docs: daz-viewer
// docs/retained-scene-plan.md, "Testing without a GPU"). Vulkan-free, so the residency code and its
// tests build without a device: the Vulkan backend wraps the allocator, the uploader and the AS
// builder; FakeGpuBackend (tests/common) keeps shadow bytes and a frame clock instead.
//
// Handles are opaque and never reused: a destroyed one names nothing. Commands are recorded into the
// current frame in call order; addresses are device addresses, valid from create to destroy.
//

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "image_levels.hpp"
#include "shaders/emissive_texels_io.h.slang"

namespace rs {

template <class Tag>
struct GpuHandle
{
  uint64_t value = 0;  // 0: none

  explicit operator bool() const { return value != 0; }
  bool     operator==(const GpuHandle&) const = default;
};

struct GpuBufferTag;
struct GpuImageTag;
struct GpuAccelTag;
using BufferHandle = GpuHandle<GpuBufferTag>;
using ImageHandle  = GpuHandle<GpuImageTag>;
using AccelHandle  = GpuHandle<GpuAccelTag>;  // a BLAS, a TLAS or an opacity micromap

enum BufferUsageBits : uint32_t
{
  eBufferVertex     = 1u << 0,
  eBufferIndex      = 1u << 1,
  eBufferStorage    = 1u << 2,
  eBufferAccelInput = 1u << 3,  // read by a BLAS build (positions, indices, micromap indices)
};
using BufferUsageFlags = uint32_t;

struct BufferDesc
{
  uint64_t         size  = 0;
  BufferUsageFlags usage = 0;
  const char*      name  = nullptr;  // debug name
  // what a mesh holds: with no memory to be found anywhere, none is an answer (takeAllocationFailed)
  bool             mayFail = false;
};

// An image as it came, for the backend to decode: a file, encoded bytes (a GLB's, a data URI's), or
// pixels a loader already decoded
struct ImageSource
{
  std::string                    uri;  // an absolute path or a data URI
  std::span<const unsigned char> bytes;
  std::string                    mimeType;
  std::span<const unsigned char> pixels;  // width x height x component channels of `bits` bits
  int                            width = -1, height = -1, component = 0, bits = 8;
  bool                           srgb = false;  // sampled as colour
  std::string                    name;
  uint32_t                       maxExtent = 0;  // the stored levels above this long edge are left out; 0: none
  // decoded at 1/downscale of its size where its format allows (a JPEG): a stand-in for a cook
  uint32_t downscale = 1;
};

// A source with its own copy of the bytes and pixels: what a decode away from the render thread reads,
// as the record its spans were over may go meanwhile. A move keeps the spans, as a vector's storage
// moves with it.
struct HeldImageSource
{
  explicit HeldImageSource(const ImageSource& from)
      : source(from)
      , m_bytes(from.bytes.begin(), from.bytes.end())
      , m_pixels(from.pixels.begin(), from.pixels.end())
  {
    source.bytes  = m_bytes;
    source.pixels = m_pixels;
  }
  HeldImageSource(HeldImageSource&&)            = default;
  HeldImageSource& operator=(HeldImageSource&&) = default;
  HeldImageSource(const HeldImageSource&)       = delete;

  ImageSource source;

private:
  std::vector<unsigned char> m_bytes, m_pixels;
};

// What decoding found, for the materials that sample the image
struct ImageInfo
{
  uint32_t width = 0, height = 0;
  bool     twoChannel    = false;  // exactly two colour channels (BC5, R8G8, ...): a normal map's X and Y
  float    meanLuminance = -1.f;   // linear, Rec. 709, of its texels; negative where unknown
  float    slopeVariance = -1.f;   // a normal map's slopes' variance (imageSlopeVariance); negative where unknown
  uint64_t bytes         = 0;      // the GPU memory it holds (the residency's grace budget)
  bool     outOfMemory   = false;  // no image, for want of GPU memory
  bool     storedLevels  = false;  // its mips came from its source, so it can be decoded again smaller
  uint32_t levels        = 0;      // the mip levels it has
};

// glTF sampler values (TINYGLTF_TEXTURE_FILTER_*, TINYGLTF_TEXTURE_WRAP_*); a filter of -1 is unset
struct GpuSamplerDesc
{
  int  magFilter                               = -1;
  int  minFilter                               = -1;
  int  wrapS                                   = 10497;  // REPEAT
  int  wrapT                                   = 10497;
  bool operator==(const GpuSamplerDesc&) const = default;
};

// One triangle geometry: float3 positions at vertexAddress with vertexStride, uint32 indices; and
// the opacity micromap its triangles take their opacity from, if any: triangle i takes the
// micromap's triangle micromapBaseTriangle + the i-th micromap index (micromapIndexSize bytes each
// at micromapIndexAddress), or micromapBaseTriangle + i with no index buffer
struct BlasInput
{
  uint64_t    vertexAddress = 0;
  uint32_t    vertexStride  = 12;
  uint32_t    vertexCount   = 0;
  uint64_t    indexAddress  = 0;
  uint32_t    indexCount    = 0;
  bool        opaque        = true;
  AccelHandle micromap;
  uint64_t    micromapIndexAddress               = 0;
  uint32_t    micromapIndexSize                  = 0;  // 1, 2 or 4
  uint32_t    micromapBaseTriangle               = 0;
  bool        operator==(const BlasInput&) const = default;
};

// An opacity micromap's build inputs, in VK_KHR_opacity_micromap's layout: the packed opacity bits,
// the per-triangle records (VkMicromapTriangleKHR, triangleStride bytes apart) and the usage
// histogram
struct MicromapUsage
{
  uint32_t count = 0, subdivisionLevel = 0, format = 0;  // VkMicromapUsageKHR
  bool     operator==(const MicromapUsage&) const = default;
};
struct MicromapInput
{
  std::span<const unsigned char> data, triangles;
  uint32_t                       triangleStride = 8;
  std::span<const MicromapUsage> usages;
};

enum AccelBuildBits : uint32_t
{
  eAccelPreferFastTrace = 1u << 0,
  eAccelAllowUpdate     = 1u << 1,
  eAccelAllowCompaction = 1u << 2,
};
using AccelBuildFlags = uint32_t;

// A TLAS instance row; a hole is a row with no BLAS and mask 0
struct TlasRow
{
  float       transform[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};  // object to world, row major
  uint32_t    customIndex     = 0;                                           // 24 bits
  uint8_t     mask            = 0;
  uint32_t    flags           = 0;  // VkGeometryInstanceFlagsKHR bits
  AccelHandle blas;
};


// The execution dependencies the residency layer asks for between its passes
enum class GpuBarrier
{
  eTransferToShader,  // uploads and copies, then shading and the compute passes
  eTransferToBuild,   // uploads and copies, then AS builds
  eComputeToBuild,    // deform and transform passes, then AS builds and the frame's shading
  eComputeToCompute,  // a deform pass, then the deform pass that reads what it wrote (morph, then skin)
  eBuildToBuild,      // BLAS builds, then the TLAS build
  eBuildToTrace,      // AS builds, then ray tracing and raster
  // what the frames still in flight read, then this frame's uploads, copies and deform passes that
  // overwrite it (a vertex stream, a table row): recorded before the first of them
  eFrameToWrite,
};

enum class DeformKind
{
  eMorph,
  eSkin,
  eStencil,  // weighted gathers: a subdivision level, or refined vertices copied to their splits
  eNormals,   // welded vertex normals from triangle lists
  eTangents,  // vertex tangents from corner lists
};

// A range of a buffer a pass reads or writes from `offset` on; no buffer: none (the pass skips it)
struct BufferRange
{
  BufferHandle buffer;
  uint64_t     offset = 0;
  bool         operator==(const BufferRange&) const = default;
};

// One deform pass over a mesh's vertices, as shaders/morph.comp.slang and skinning.comp.slang take
// it (animation_io.h.slang). A morph adds each target's weighted deltas (targetCount blocks of
// vertexCount deltas, target-major) to the base; a skin blends four joints per vertex. Normals and
// tangents are written only where both the base and the output name a buffer.
struct DeformDispatch
{
  DeformKind  kind        = DeformKind::eMorph;
  uint32_t    vertexCount = 0;
  // float3 positions; normals and tangents packed in a uint each (shaders/unit_vector_pack.h.slang),
  // but for the normals pass's output, which is float3 for the gather that follows
  BufferRange basePositions, baseNormals, baseTangents;
  BufferRange outPositions, outNormals, outTangents;
  // morph: float3 deltas, and the targets' float weights
  BufferRange positionDeltas, normalDeltas, tangentDeltas, morphWeights;
  uint32_t    targetCount = 0;
  // skin: int4 joints and float4 weights per vertex, then the joints' float4x4 matrices and their
  // normal matrices as the shader reads float3x3 (36 bytes each, packed)
  BufferRange joints, weights, jointMatrices, normalMatrices;
  uint32_t    jointCount = 0;
  // DAZ's skinning (gpu-figures-plan.md F3): influences five to eight (none: four), the joints' dual
  // quaternions (rs::JointDualQuat each; none: linear only) and the dual quaternion share per vertex
  // (none: `dualQuat` for every vertex)
  BufferRange joints1, weights1, jointDualQuats, dualQuatShares;
  float       dualQuat = 0;
  // stencil (shaders/stencil.comp.slang): vertexCount rows over the base positions' sourceCount
  // float3s, into the output positions; each row the sum of weights[k] * base[columns[k]] for k in
  // [rowStart[row], rowStart[row + 1]) (no weights: 1 each), or with no rowStart base[columns[row]]
  // normals (vertex_normals.comp.slang): vertexCount output normals, each the unit sum of the edge
  // cross products of the triangles (uint3 over the base positions' sourceCount) that
  // columns[rowStart[v] .. rowStart[v + 1]) names; triangleCount of them. A stencil's offsets (float3
  // per row, when given) are added to its rows' sums
  // tangents (vertex_tangents.comp.slang): vertexCount output tangents from the base positions,
  // normals and uvs, each over the triangles whose corners (3 * triangle + corner)
  // columns[rowStart[v] .. rowStart[v + 1]) names, as tinygltf::utils::computeTangents makes them
  BufferRange rowStart, columns, stencilWeights, stencilOffsets, triangles;  // uint32, uint32, float, float3, uint3
  // a stencil's offsets turned: per base element where its X and Y axes went (a packed tangent and normal,
  // as the skin writes them), each row's offset turning as its first column has; none: as they are
  BufferRange frameX, frameY;
  BufferRange uvs;  // float2
  // a stencil's rows as packed unit directions (the drawn normals), in place of outPositions
  BufferRange outUnit;
  // a stencil level's HD edits (StencilPushConstant): per row starts (uint32, rows + 1), per edit its
  // frame (uint32) and offset (float3); the cage the frames are made of (float3) and five cage
  // vertices per frame (int32). None: none
  BufferRange hdStart, hdFrame, hdOffsets, hdCage, hdFrameVertices;
  uint32_t    sourceCount = 0, triangleCount = 0;
};
// The packed normal matrices are glm::mat3 on the host and float3x3 in the shader: 36 bytes apart
inline constexpr uint64_t kNormalMatrixStride = 36;

class GpuBackend
{
public:
  virtual ~GpuBackend() = default;

  // ---------- Frame ----------
  // Starts the next frame: runs the retire closures of the frame that last used this frame's slot in
  // the ring, whose work has now completed.
  virtual void     beginFrame()  = 0;
  virtual uint64_t frame() const = 0;
  // Runs once no frame in flight can still use what the closure frees (a frame cycle later).
  virtual void retire(std::function<void()> closure) = 0;
  // A full idle wait; the retained path calls it only on scene replace and teardown.
  virtual void waitIdle() = 0;

  // ---------- Buffers ----------
  // With BufferDesc::mayFail and no memory, a buffer of no bytes at address 0: writes and passes over it do
  // nothing, and it is retired as any other
  virtual BufferHandle createBuffer(const BufferDesc& desc) = 0;
  // Whether a buffer (mayFail) or a BLAS found no memory since the last call
  virtual bool takeAllocationFailed() = 0;
  // Now: from a retire closure for a buffer a frame in flight may still read.
  virtual void     destroyBuffer(BufferHandle buffer)                                          = 0;
  virtual uint64_t bufferAddress(BufferHandle buffer) const                                    = 0;
  virtual uint64_t bufferSize(BufferHandle buffer) const                                       = 0;
  virtual void     upload(BufferHandle dst, uint64_t offset, std::span<const std::byte> bytes) = 0;
  virtual void copyBuffer(BufferHandle src, uint64_t srcOffset, BufferHandle dst, uint64_t dstOffset, uint64_t size) = 0;

  // ---------- Images and descriptors ----------
  // The image decoded, its mips made; none when it can't be read (its slot keeps the default image).
  virtual ImageHandle createImage(const ImageSource& source, ImageInfo& info) = 0;
  // A decode a host did ahead for this file isn't needed after all: the image was there already.
  virtual void dropPrefetch(const std::string& /*uri*/, bool /*srgb*/) {}
  // Several at once, in order (a backend may decode them side by side); `images` and `infos` as
  // long as `sources`
  virtual void createImages(std::span<const ImageSource> sources, std::span<ImageHandle> images, std::span<ImageInfo> infos)
  {
    for(size_t i = 0; i < sources.size(); i++)
      images[i] = createImage(sources[i], infos[i]);
  }
  // Decodes away from the render thread, which never waits for one: a decode begun, by its ticket
  // (never 0). What it decodes is made into an image by a later takeDecodes.
  virtual uint64_t startDecode(const ImageSource& source) = 0;
  struct MadeImage
  {
    uint64_t    ticket = 0;
    ImageHandle image;  // none: it couldn't be read, or found no memory (info.outOfMemory)
    ImageInfo   info;
  };
  // The decodes done since, each made into an image in this frame as createImage makes one, until
  // `budget` bytes of texels are staged (the first whatever its size); the rest wait for the next call
  virtual std::vector<MadeImage> takeDecodes(uint64_t budget) = 0;
  // A decode not wanted after all: what it decodes is let go of, never made
  virtual void cancelDecode(uint64_t ticket) = 0;
  // Whether a takeDecodes now would make one
  virtual bool decodesReady() const = 0;
  // A new image of `image`'s levels from `dropLevels` down, copied from it in this frame: nothing read or
  // decoded (0: all of them, which moves it to where a new allocation lands). None where it can't: no such
  // levels, or no memory for it (`info.outOfMemory`).
  virtual ImageHandle copyImageLevels(ImageHandle /*image*/, uint32_t /*dropLevels*/, ImageInfo& info)
  {
    info = {};
    return {};
  }
  virtual void destroyImage(ImageHandle image) = 0;
  // The largest long edge a new image keeps (Max texture size); 0: no limit
  virtual uint32_t maxImageExtent() const { return 0; }
  // The bytes of new images that fit in GPU memory now, negative when it is over already; none where
  // that is unknown
  virtual std::optional<int64_t> imageHeadroom() const { return std::nullopt; }
  // A source's stored mip chain, without decoding it; none for an image without one
  virtual std::optional<ImageChain> imageChain(const ImageSource&) { return std::nullopt; }
  // A slot of the scene's texture array; no image writes the default one.
  virtual void writeTextureDescriptor(uint32_t slot, ImageHandle image)          = 0;
  virtual void writeSamplerDescriptor(uint32_t slot, const GpuSamplerDesc& desc) = 0;

  // ---------- Acceleration structures ----------
  // Whether the device builds opacity micromaps (VK_KHR_opacity_micromap); without, no BLAS links one.
  virtual bool opacityMicromaps() const = 0;
  // A new opacity micromap, its inputs uploaded and its build recorded in this frame ahead of any
  // BLAS build that links it; outlives every BLAS that does.
  virtual AccelHandle buildMicromap(const MicromapInput& input) = 0;
  // A new BLAS, its build recorded in this frame. With no memory for it or its scratch, or over a buffer
  // that found none, one that holds nothing and no TLAS row reaches (takeAllocationFailed).
  virtual AccelHandle buildBlas(const BlasInput& input, AccelBuildFlags flags) = 0;
  // In place; the BLAS was built with eAccelAllowUpdate (or is the compacted copy of one that was), and
  // the input keeps its addresses and index count.
  virtual void refitBlas(AccelHandle blas, const BlasInput& input) = 0;
  // A compacted copy of a BLAS built with eAccelAllowCompaction, recorded in this frame; the caller
  // retires the original. None while its compacted size isn't known (the frame that built it is in
  // flight): ask again in a later frame. The BLAS itself when it stays as built (no smaller, or no
  // size to read). The copy of one built with eAccelAllowUpdate too is refitted as the original was.
  virtual AccelHandle compactBlas(AccelHandle blas) = 0;
  // A TLAS of up to `capacity` rows; its handle stays until it is destroyed.
  virtual AccelHandle createTlas(uint32_t capacity)                                             = 0;
  // Every row written again
  void buildTlas(AccelHandle tlas, std::span<const TlasRow> rows) { buildTlasRows(tlas, rows, {}, true); }
  // `changed`, ascending: the rows that differ from the last build's, the rest as they were (unless
  // `everyRow`, as into a new TLAS); a row past the last build's is one of them. A sway of a forest's
  // copies moves a fifth of its 190,000 rows, and writing every one again was 6 ms a frame. Always a
  // build, never an update: the rows' BLASes change from one to the next, which an update can't take.
  virtual void buildTlasRows(AccelHandle tlas, std::span<const TlasRow> rows, std::span<const uint32_t> changed, bool everyRow) = 0;
  virtual void        destroyAccel(AccelHandle accel)                                           = 0;
  // What one holds on the device: a TLAS's instances and scratch with it, a micromap's inputs until they go
  virtual uint64_t accelBytes(AccelHandle accel) const = 0;
  // What the BLAS builds' shared scratch holds
  virtual uint64_t buildScratchBytes() const = 0;
  // What of everything alive the allocator couldn't place on the device: rays and shaders read it from
  // system memory, over the bus
  virtual uint64_t spilledBytes() const = 0;
  // Whether it is one of those
  virtual bool bufferSpilled(BufferHandle) const { return false; }
  virtual bool imageSpilled(ImageHandle) const { return false; }
  virtual bool accelSpilled(AccelHandle) const { return false; }

  // ---------- Passes ----------
  virtual void dispatchDeform(const DeformDispatch& dispatch) = 0;
  // Dynamic hair's compute pass `pass` (shaders/hair_sim.comp.slang) over `count` threads, what it reads and
  // writes named by the shaderio::HairBuffers in `buffers`
  virtual void dispatchHair(uint32_t pass, uint32_t count, BufferHandle buffers) = 0;
  // A diagnostic: `bytes` of a buffer a compute pass just wrote, handed to `done` once the frame's work is done
  // (a retire closure). None of the scene's work depends on it; by default nothing is read
  virtual void readBack(BufferHandle /*src*/, uint64_t /*offset*/, uint64_t /*bytes*/, std::function<void(const std::byte*)> /*done*/) {}
  virtual void barrier(GpuBarrier barrier)                    = 0;

  // A textured emitter's mean linear colour over each of `triangles`, as its texture samples there
  // (shaders/emissive_texels.comp.slang), recorded into this frame after what is queued; its ticket,
  // 0 where this backend has no such pass (its emitters are then weighed whole). The slots must hold
  // their images in this frame, as any slot a frame samples does.
  virtual uint64_t averageTexels(std::span<const shaderio::TexelTriangle> /*triangles*/) { return 0; }
  struct TexelAverages
  {
    uint64_t               ticket = 0;
    std::vector<glm::vec3> means;  // one per triangle, in order
  };
  // The averages whose frames have completed, each once
  virtual std::vector<TexelAverages> takeTexelAverages() { return {}; }
};

}  // namespace rs
