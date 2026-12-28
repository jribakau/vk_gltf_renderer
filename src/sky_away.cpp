/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "sky_away.hpp"

#include <algorithm>
#include <cassert>

#include <nvapp/application.hpp>
#include <nvutils/logger.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/check_error.hpp>
#include <nvvk/debug_util.hpp>
#include <nvvk/default_structs.hpp>

#include "resources.hpp"
#include "sky_bruneton.hpp"
#include "sky_clouds.hpp"

namespace {

constexpr uint32_t kFramesInFlight = 8;  // more than there are: by then none is left that has the sets of the images that went

VkDeviceSize texelBytes(VkFormat format)
{
  switch(format)
  {
    case VK_FORMAT_R8_UNORM:
      return 1;
    case VK_FORMAT_R16_SFLOAT:
      return 2;
    case VK_FORMAT_R8G8B8A8_UNORM:
      return 4;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 8;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 16;
    default:
      assert(false && "a format the sky's images don't have");
      return 16;
  }
}

// Its levels one after another in a buffer, and how large that is
VkDeviceSize regionsOf(const nvvk::Image& image, std::vector<VkBufferImageCopy>& regions)
{
  VkDeviceSize at = 0;
  regions.clear();
  for(uint32_t mip = 0; mip < image.mipLevels; mip++)
  {
    const VkExtent3D size{std::max(image.extent.width >> mip, 1U), std::max(image.extent.height >> mip, 1U), std::max(image.extent.depth >> mip, 1U)};
    regions.push_back({.bufferOffset = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 1}, .imageExtent = size});
    at += (VkDeviceSize(size.width) * size.height * size.depth * texelBytes(image.format) + 15) & ~VkDeviceSize(15);
  }
  return at;
}

}  // namespace

void SkyAway::makeStandIns(VkCommandBuffer cmd, Resources& res, SkyBruneton& air, SkyClouds& clouds)
{
  if(m_flat.image != VK_NULL_HANDLE)
    return;
  for(nvvk::Image* image : {&m_flat, &m_deep})
  {
    const bool        is3D = image == &m_deep;
    VkImageCreateInfo info = DEFAULT_VkImageCreateInfo;
    info.imageType         = is3D ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    info.extent            = {1, 1, 1};
    info.format            = VK_FORMAT_R16G16B16A16_SFLOAT;
    info.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageViewCreateInfo view = DEFAULT_VkImageViewCreateInfo;
    view.viewType              = is3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
    NVVK_CHECK(res.allocator.createImage(*image, info, view));
    NVVK_DBG_NAME(image->image);
    NVVK_CHECK(res.samplerPool.acquireSampler(image->descriptor.sampler));
    image->descriptor.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    nvvk::cmdImageMemoryBarrier(cmd, {image->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL});
    const VkClearColorValue       black{};
    const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &black, 1, &all);
  }
  air.setStandIns(m_flat, m_deep);
  clouds.setStandIn(m_flat);
}

bool SkyAway::copy(VkCommandBuffer cmd, Resources& res, const std::vector<nvvk::Image*>& images, uint64_t bytes)
{
  const bool goes = m_is == Is::eLeaves;
  m_kept.resize(images.size());
  std::vector<VkBufferImageCopy> regions;
  uint64_t                       moved = 0;
  for(; m_next < images.size(); m_next++)
  {
    const nvvk::Image& image = *images[m_next];
    const VkDeviceSize size  = regionsOf(image, regions);
    if(moved > 0 && moved + size > bytes)
      return false;
    moved += size;
    nvvk::Buffer& kept = m_kept[m_next];
    if(goes)
    {
      NVVK_CHECK(res.allocator.createBuffer(kept, size, VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST));
      NVVK_DBG_NAME(kept.buffer);
      vkCmdCopyImageToBuffer(cmd, image.image, VK_IMAGE_LAYOUT_GENERAL, kept.buffer, uint32_t(regions.size()), regions.data());
    }
    else
    {
      vkCmdCopyBufferToImage(cmd, kept.buffer, image.image, VK_IMAGE_LAYOUT_GENERAL, uint32_t(regions.size()), regions.data());
      res.app->submitResourceFree([allocator = &res.allocator, old = kept]() mutable { allocator->destroyBuffer(old); });
      kept = {};
    }
  }
  return true;
}

bool SkyAway::step(VkCommandBuffer cmd, Resources& res, SkyBruneton& air, SkyClouds& clouds, bool wanted, uint64_t bytes)
{
  bool       others = false;
  const auto images = [&] {
    std::vector<nvvk::Image*> all = air.images();
    for(nvvk::Image* image : clouds.images())
      all.push_back(image);
    return all;
  };
  switch(m_is)
  {
    case Is::eHere:
      if(wanted)
        return false;
      makeStandIns(cmd, res, air, clouds);
      res.skyLutDescriptorSet   = air.getStandInSet();
      res.skyCloudDescriptorSet = clouds.getStandInSet();
      others                    = true;
      m_is                      = Is::eLeaves;
      m_next                    = 0;
      [[fallthrough]];
    case Is::eLeaves:
      // (what the last frames wrote of them)
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
      if(!copy(cmd, res, images(), bytes))
        return others;
      air.letGo(res);
      clouds.letGo(res);
      m_is     = Is::eAway;
      m_frames = 0;
      return others;
    case Is::eAway:
      if(++m_frames < kFramesInFlight || !wanted)
        return false;
      air.makeAgain(cmd, res);
      clouds.makeAgain(cmd, res);
      m_is   = Is::eComes;
      m_next = 0;
      [[fallthrough]];
    case Is::eComes:
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
      if(!copy(cmd, res, images(), bytes))
        return false;
      nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
      res.skyLutDescriptorSet   = air.getDescriptorSet();
      res.skyCloudDescriptorSet = clouds.getDescriptorSet();
      m_is                      = Is::eHere;
      return true;
  }
  return false;
}

void SkyAway::deinit(Resources& res)
{
  for(nvvk::Buffer& kept : m_kept)
    if(kept.buffer != VK_NULL_HANDLE)
      res.allocator.destroyBuffer(kept);
  m_kept.clear();
  for(nvvk::Image* image : {&m_flat, &m_deep})
    if(image->image != VK_NULL_HANDLE)
    {
      res.samplerPool.releaseSampler(image->descriptor.sampler);
      res.allocator.destroyImage(*image);
      *image = {};
    }
}
