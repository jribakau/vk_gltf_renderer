/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// Host/device interface of the puffs pass (src/puffs.hpp; shaders/puffs.slang): smoke, dust, chips and
// sparks in the air, drawn over the image the tone mapper takes.
//

#ifndef PUFFS_IO_H
#define PUFFS_IO_H 1

#include "nvshaders/slang_types.h"
#include "gltf_scene_io.h.slang"
#include "shaderio.h"

NAMESPACE_SHADERIO_BEGIN()

#define PUFFS_WORKGROUP_SIZE 16
#define PUFFS_LIGHT_GROUP 16   // puffs lit a workgroup
#define PUFFS_MOST 2048        // drawn a frame at most

// Set 1, push descriptors (set 0 is the scene's), in VK_IMAGE_LAYOUT_GENERAL
enum PuffsBindings
{
  ePuffsIn    = 0,  // Sampler2D: the image as it comes
  ePuffsOut   = 1,  // RWTexture2D: the image the puffs are drawn over (RGBA16F)
  ePuffsDepth = 2,  // Sampler2D<float>: the scene's depth
  ePuffsTlas  = 3,  // the scene, for their shadows
};

// Something small or soft in the air, always turned to the eye
struct Puff
{
  float3 at;       // its middle, metres
  float  radius;   // metres
  float3 along;    // it is drawn out this far to either side of its middle (a streak), metres
  float  opacity;  // 0 to 1
  float3 colour;   // what it sends back of the light on it
  float  hard;     // 0: smoke, frayed and soft where it meets a surface; 1: a chip with an edge
  float3 glow;     // light of its own, cd/m2
  float  seed;     // which one of its kind it is
  float  turn;     // radians on the screen
  float  churn;    // how far the smoke has turned over within itself
  float2 _pad;
};

// The light on one, worked out once a frame (puffsLight): the same from everywhere, and what more there
// is of it from one side
struct PuffLight
{
  float3 mean;
  float  _pad0;
  float3 side;
  float  _pad1;
};

struct PuffsFrame
{
  float4x4        viewProj;
  float3          eye;
  float           scale;      // the image's light over the scene's
  float3          right;      // the camera's
  float           focal;      // pixels a metre at a metre
  float3          up;
  float           depthA;     // how far a depth z is in front of the eye: |depthB / (z + depthA)|
  float2          viewport;   // pixels
  float2          depthSize;  // the depth image's part that was written, pixels
  float2          jitter;     // of what it was drawn with, in its pixels
  float           depthB;
  int             count;
  SceneFrameInfo* frameInfo;
  GltfScene*      gltfScene;
  uint*           probes;     // the light bounced about (gi_probes.h.slang), null: the environment's
  PuffLight*      lights;
  Puff*           puffs;      // the farthest first
};

struct PuffsPush
{
  PuffsFrame*     frame;
  SceneFrameInfo* frameInfo;  // (what surface_opacity.h.slang and scene_rays.h.slang read)
  GltfScene*      gltfScene;
  int2            size;
};

NAMESPACE_SHADERIO_END()

#endif  // PUFFS_IO_H
