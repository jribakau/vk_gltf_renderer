/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// The rasterizer's light lists (light_clusters.h.slang, LightClusters::cmdBuild): one thread a cluster,
// each light tried against the cluster's box and put into its list by strength.

#include "gltf_scene_io.h.slang"
#include "shaderio.h"
#include "light_clusters.h.slang"
#include "glow_lights.h.slang"

// clang-format off
[[vk::push_constant]] ConstantBuffer<LightClusterPushConstant> pushConst;
// clang-format on

// The view-space point of the image at `ndc` and depth `z`
float3 viewPoint(float2 ndc, float z)
{
  const float4 v = mul(float4(ndc, z, 1.0), pushConst.frameInfo.projInv);
  return v.xyz / v.w;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
  const int cluster = int(tid.x);
  if(cluster >= LC_CLUSTERS)
    return;
  SceneFrameInfo* fi    = pushConst.frameInfo;
  GltfScene*      scene = pushConst.gltfScene;

  const int tileX = cluster % LC_TILES_X;
  const int tileY = (cluster / LC_TILES_X) % LC_TILES_Y;
  const int slice = cluster / (LC_TILES_X * LC_TILES_Y);

  // The tile's corner rays, a pixel wider each way: the scene is drawn jittered within its pixels
  const float2 tile  = float2(2.0 / float(LC_TILES_X), 2.0 / float(LC_TILES_Y));
  const float2 slack = 2.0 / fi.imageSize;
  float3       near4[4];
  float3       far4[4];
  for(int i = 0; i < 4; i++)
  {
    const int2   side = int2(i & 1, i >> 1);
    const float2 ndc  = float2(int2(tileX, tileY) + side) * tile - 1.0 + (float2(side) * 2.0 - 1.0) * slack;
    near4[i]          = viewPoint(ndc, 0.25);
    far4[i]           = viewPoint(ndc, 0.75);
  }
  const LightClusterBox box = lightClusterBox(near4, far4, slice, (fi.flags & SceneFrameInfoFlags::eSceneIsOrthographic) != 0);

  const float3 right = normalize(float3(fi.viewInv[0].x, fi.viewInv[0].y, fi.viewInv[0].z));
  const float3 up    = normalize(float3(fi.viewInv[1].x, fi.viewInv[1].y, fi.viewInv[1].z));
  const float3 back  = normalize(float3(fi.viewInv[2].x, fi.viewInv[2].y, fi.viewInv[2].z));
  const float3 eye   = float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z);

  // The lights that reach the box, strongest first (an insertion sort: a list is a few lights long).
  // One past the scene's is the sky's own sun, as in the raster's light loop. The light with the shadow
  // map goes last, whatever its strength: it needs none of the traced shadows the first ones have.
  uint      lights[LC_MAX_LIGHTS]    = {};
  float     strengths[LC_MAX_LIGHTS] = {};
  int       count                    = 0;
  int       mapped                   = -1;
  // After them the emitters, by names of their own (LC_GLOW).
  const int numLights                = scene.numLights + (fi.rendererSunLight != 0 ? 1 : 0);
  const int numGlows                 = fi.rasterGlow != 0 ? scene.numGlowLights : 0;
  for(int l = 0; l < numLights + numGlows; l++)
  {
    float strength = LC_EVERYWHERE;
    if(l >= numLights)
    {
      const GlowLight glow = scene.glowLights[l - numLights];
      const float3    to   = glow.center - eye;
      strength = glowReach(box, float3(dot(to, right), dot(to, up), dot(to, back)),
                           float3(dot(glow.axisX, right), dot(glow.axisX, up), dot(glow.axisX, back)),
                           float3(dot(glow.axisY, right), dot(glow.axisY, up), dot(glow.axisY, back)), glow,
                           glowInvRange(glow, fi.rasterLightScale));
    }
    else if(l < scene.numLights)
    {
      const GltfLight light = scene.lights[l];
      if(light.type != LightType::eLightTypeDirectional)
      {
        const float3 to   = light.position - eye;
        const bool   spot = light.type == LightType::eLightTypeSpot;
        const float3 dir  = normalize(light.direction);
        strength = lightClusterReach(box, float3(dot(to, right), dot(to, up), dot(to, back)),
                                     float3(dot(dir, right), dot(dir, up), dot(dir, back)),
                                     abs(light.intensity) * max(light.color.x, max(light.color.y, light.color.z)),
                                     light.angularSizeOrInvRange, light.radius, spot ? cos(light.outerAngle) : -1.0,
                                     spot ? sin(light.outerAngle) : 0.0);
      }
    }
    if(!(strength > 0.0))
      continue;
    if(l == fi.shadowLightIndex)
    {
      mapped = l;
      continue;
    }
    // room is kept for the shadow map's light
    const int room = LC_MAX_LIGHTS - 1;
    if(count == room && strength <= strengths[room - 1])
      continue;
    int at = count < room ? count++ : room - 1;
    for(; at > 0 && strengths[at - 1] < strength; at--)
    {
      strengths[at] = strengths[at - 1];
      lights[at]    = lights[at - 1];
    }
    strengths[at] = strength;
    lights[at]    = uint(l < numLights ? l : l - numLights + LC_GLOW);
  }
  if(mapped >= 0)
    lights[count++] = uint(mapped);

  uint* row = pushConst.lightClusters + cluster * LC_STRIDE;
  row[0]    = uint(count);
  for(int i = 0; i < count; i++)
    row[1 + i] = lights[i];
}
