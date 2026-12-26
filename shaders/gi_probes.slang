/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// The rasterizer's bounced light (gi_probes.h.slang, GiProbes::cmdUpdate): a frame's round of rays for
// the probes the host picked. traceMain sends them and works out what each brings back; blendMain folds
// them into the probes. Two passes, so that a ray reads its neighbours' light whole.

#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
#include "gltf_material_eval.h.slang"
#include "shaderio.h"
#include "nvshaders/functions.h.slang"
#include "nvshaders/random.h.slang"
#include "nvshaders/light_contrib.h.slang"
#include "nvshaders/ray_utils.h.slang"  // pointOffset, for get_hit.h.slang
#include "nvshaders/pbr_ibl_eval.h.slang"
#include "get_hit.h.slang"
#include "sky_background.h.slang"  // makeSkySunLight, applySkySunLight
#include "ground.h.slang"
#include "common.h.slang"
#include "gltf_light_ies.h.slang"
#include "gi_probes.h.slang"
#include "light_pick.h.slang"  // for light_tree.h.slang
#include "light_tree.h.slang"

// clang-format off
[[vk::push_constant]]                             ConstantBuffer<GiProbesPushConstant> pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]      Texture2D                            allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]      SamplerState                         allSamplers[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]  SamplerCube                          texturesCube[];
[[vk::binding(0, 1)]]                             RaytracingAccelerationStructure      g_tlas;
// clang-format on

#include "surface_opacity.h.slang"
#include "scene_rays.h.slang"
#include "gi_rays.h.slang"

struct GiProbe
{
  int    row;
  int3   cell;
  float3 position;
  float  spacing;
};

GiProbe probeOf(uint place)
{
  const int cascade = int(place) / GI_CASCADE_PROBES;
  const int slot    = int(place) % GI_CASCADE_PROBES;
  GiProbe   p       = {};
  p.spacing         = giSpacing(giFloat(pushConst.probes[0]), cascade);
  p.cell            = int3(giPointOfSlot(slot % GI_NX, giFirst(pushConst.eye.x, p.spacing, GI_NX), GI_NX),
                           giPointOfSlot((slot / GI_NX) % GI_NY, giFirst(pushConst.eye.y, p.spacing, GI_NY), GI_NY),
                           giPointOfSlot(slot / (GI_NX * GI_NY), giFirst(pushConst.eye.z, p.spacing, GI_NZ), GI_NZ));
  p.position        = float3(p.cell) * p.spacing;
  p.row             = giRow(cascade, p.cell.x, p.cell.y, p.cell.z);
  return p;
}

// The round's rays turned as one, each probe its own way
float3 roundRay(uint place, int ray)
{
  uint        seed = xxhash32(uint3(place, uint(pushConst.round), 0x6769u));
  const float a    = rand(seed);
  const float b    = rand(seed);
  const float c    = rand(seed);
  return giTurn(giRandomTurn(a, b, c), giRayDirection(ray));
}

[shader("compute")]
[numthreads(GI_RAYS, 1, 1)]
void traceMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
  const uint    place = pushConst.updates[group.x];
  const GiProbe probe = probeOf(place);
  uint          seed  = xxhash32(uint3(place * uint(GI_RAYS) + thread.x, uint(pushConst.round), 0x7261u));
  // (read about as coarsely as the ray stands for: a round has GI_RAYS of them for the whole sphere)
  float4        r     = giTrace(probe.position, roundRay(place, int(thread.x)), sqrt(4.0 / float(GI_RAYS)), false, seed);
  if(!giFinite(r.xyz))
    r.xyz = float3(0.0);
  uint* round = pushConst.rays + group.x * uint(GI_ROUND);
  for(int i = 0; i < 4; i++)
    round[thread.x * 4 + i] = asuint(r[i]);

  // the picks: the lamps' bright spots, then what glows far off
  if(thread.x < uint(pushConst.frameInfo.rasterGlow != 0 ? GI_PICKS : GI_SPOTS))
  {
    float3 dir;
    float3 light;
    if(thread.x < uint(GI_SPOTS))
      light = giSpotLight(giLampSpot(probe.position, float3(0.0), seed), probe.position, 0.0, dir);
    else
    {
      const GiSample glow = giGlowRest(probe.position, 0.0, seed);
      light               = glow.light;
      dir                 = glow.dir;
    }
    if(!giFinite(light) || !giFinite(dir))
      light = float3(0.0);
    uint* to = round + 4 * GI_RAYS + 8 * thread.x;
    for(int i = 0; i < 3; i++)
    {
      to[i]     = asuint(light[i]);
      to[4 + i] = asuint(dir[i]);
    }
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]  // GI_DEPTH_SIDE^2: a thread a texel of the distances; the first also does the light
void blendMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
  const uint    place = pushConst.updates[group.x];
  const GiProbe probe = probeOf(place);
  uint*         row   = pushConst.probes + probe.row;
  uint*         from  = pushConst.rays + group.x * uint(GI_ROUND);
  const float3  texel = giDepthDirection(int(thread.x) % GI_DEPTH_SIDE, int(thread.x) / GI_DEPTH_SIDE);
  const float   reach = giMaxDepth(probe.spacing);

  // What the probe held, read by every thread before any writes (the barrier is the buffer's as well)
  const bool   same = all(int3(row[0], row[1], row[2]) == probe.cell);
  const float  held = same ? asfloat(row[GI_COUNT]) : 0.0;
  const float3 was  = float3(asfloat(row[GI_LIGHT]), asfloat(row[GI_LIGHT + 1]), asfloat(row[GI_LIGHT + 2]));
  const float  most = max(was.x, max(was.y, was.z));
  GiTrend      trend = {};
  trend.drift        = asfloat(row[GI_TREND]);
  trend.scatter      = asfloat(row[GI_TREND + 1]);

  float3 light[4]    = {float3(0.0), float3(0.0), float3(0.0), float3(0.0)};
  float4 sky         = float4(0.0);
  float  solid       = 0.0;
  float2 depth       = float2(0.0);
  float  depthWeight = 0.0;
  for(int i = 0; i < GI_RAYS; i++)
  {
    const float3 d    = roundRay(place, i);
    float3       l    = float3(asfloat(from[i * 4]), asfloat(from[i * 4 + 1]), asfloat(from[i * 4 + 2]));
    const float  top  = max(l.x, max(l.y, l.z));
    if(held > 0.0 && most > 0.0 && top > most * GI_BRIGHTEST_RAY)
      l *= most * GI_BRIGHTEST_RAY / top;
    const float  t    = asfloat(from[i * 4 + 3]);
    const float  each = 1.0 / float(GI_RAYS);
    light[0] += l * each;
    light[1] += l * (d.x * each);
    light[2] += l * (d.y * each);
    light[3] += l * (d.z * each);
    if(t >= GI_TO_SKY)
      sky += float4(1.0, d) * each;
    if(t < 0.0)
      solid += each;
    const float w    = giDepthWeight(d, texel);
    const float went = min(abs(t), reach);
    depth += float2(went, went * went) * w;
    depthWeight += w;
  }
  const int picks = pushConst.frameInfo.rasterGlow != 0 ? GI_PICKS : GI_SPOTS;
  for(int i = 0; i < picks; i++)
  {
    // what one sends, over the whole ball a mean is taken over
    uint*        at  = from + 4 * GI_RAYS + 8 * i;
    const float3 d   = float3(asfloat(at[4]), asfloat(at[5]), asfloat(at[6]));
    float3       l   = float3(asfloat(at[0]), asfloat(at[1]), asfloat(at[2])) / (4.0 * M_PI * float(i < GI_SPOTS ? GI_SPOTS : GI_GLOWS));
    const float  top = max(l.x, max(l.y, l.z)) * float(GI_RAYS);
    if(held > 0.0 && most > 0.0 && top > most * GI_BRIGHTEST_RAY)
      l *= most * GI_BRIGHTEST_RAY / top;
    light[0] += l;
    light[1] += l * d.x;
    light[2] += l * d.y;
    light[3] += l * d.z;
  }

  trend            = giFollow(trend, max(light[0].x, max(light[0].y, light[0].z)), most, !(held > 0.0));
  const float keep  = giKeep(same, held, giChanging(trend, most));
  const float mix = 1.0 / (keep + 1.0);
  float2      old = giUnpack(row[GI_DEPTH + thread.x]);
  AllMemoryBarrierWithGroupSync();

  if(depthWeight > 1.0e-6)
    depth /= depthWeight;
  else
    depth = held > 0.0 ? old : float2(reach, reach * reach);
  old                      = lerp(old, depth, mix);
  row[GI_DEPTH + thread.x] = giPack(old.x, old.y);
  if(thread.x != 0)
    return;

  // an empty row's words may be anything: with nothing kept they count for nothing
  for(int i = 0; i < 4; i++)
  {
    for(int c = 0; c < 3; c++)
    {
      const int at = GI_LIGHT + i * 3 + c;
      row[at]      = asuint(keep > 0.0 ? lerp(asfloat(row[at]), light[i][c], mix) : light[i][c]);
    }
    row[GI_SKY + i] = asuint(keep > 0.0 ? lerp(asfloat(row[GI_SKY + i]), sky[i], mix) : sky[i]);
  }
  row[GI_SOLID]     = asuint(keep > 0.0 ? lerp(asfloat(row[GI_SOLID]), solid, mix) : solid);
  row[GI_COUNT]     = asuint(keep + 1.0);
  row[GI_TREND]     = asuint(trend.drift);
  row[GI_TREND + 1] = asuint(trend.scatter);
  for(int i = 0; i < 3; i++)
    row[i] = uint(probe.cell[i]);
}
