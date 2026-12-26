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

// clang-format off
[[vk::push_constant]]                             ConstantBuffer<GiProbesPushConstant> pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]      Texture2D                            allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]      SamplerState                         allSamplers[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]  SamplerCube                          texturesCube[];
[[vk::binding(0, 1)]]                             RaytracingAccelerationStructure      g_tlas;
// clang-format on

#include "surface_opacity.h.slang"
#include "scene_rays.h.slang"

// A ray's four floats: what it brought back, then how far it went, negative when it met the back of a
// surface; GI_TO_SKY when it met nothing
static const float GI_TO_SKY = 1.0e20;

// How blurred the sky is for a ray, as the roughness its prefiltered cube is read at: a round has few
// rays, and a small bright spot met by one in a hundred of them would flicker
static const float GI_SKY_BLUR = 0.4;

// The most of the light it receives a surface sends on: the bounces add up, so one near white would keep
// what the interpolation between probes puts in
static const float GI_MAX_ALBEDO = 0.95;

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

// The light that reaches `p`, a surface of normal `n`, from the scene's lights, over pi. A ray to one
// sun and one to one lamp, each picked by what it would bring: the cost is the same for one lamp or a
// hundred, and the mean is all of them.
float3 directLight(GltfRenderNode* node, float3 p, float3 n, float offset, inout uint seed)
{
  SceneFrameInfo* fi        = pushConst.frameInfo;
  GltfScene*      scene     = pushConst.gltfScene;
  const int       numLights = scene.numLights + (fi.rendererSunLight != 0 ? 1 : 0);
  float           sum[2]    = {0.0, 0.0};
  float           weight[2] = {0.0, 0.0};
  float3          light3[2] = {float3(0.0), float3(0.0)};
  float3          dir[2]    = {float3(0.0), float3(0.0)};
  float           dist[2]   = {0.0, 0.0};
  uint            mask[2]   = {0u, 0u};
  float           u[2]      = {rand(seed), rand(seed)};
  for(int i = 0; i < numLights; i++)
  {
    GltfLight light = (i >= scene.numLights) ? makeSkySunLight(fi) : scene.lights[i];
    applySkySunLight(light, i, fi);
    if(node != nullptr && (node.unlit & light.litBit) != 0)
      continue;
    const LightContrib contrib = singleLightContribution(light, p, n);
    const float3       arrives = contrib.intensity * max(dot(n, -contrib.incidentVector), 0.0) * evalIesFactor(scene, light, p);
    const float        w       = max(arrives.x, max(arrives.y, arrives.z));
    if(!(w > 0.0))
      continue;
    const int   k = light.type == LightType::eLightTypeDirectional ? 0 : 1;
    sum[k] += w;
    const float share = w / sum[k];
    if(u[k] < share)
    {
      u[k] /= share;
      weight[k] = w;
      light3[k] = arrives;
      dir[k]    = -contrib.incidentVector;
      dist[k]   = k == 0 ? 1.0e30 : max(contrib.distance - light.radius, 0.0);
      mask[k]   = light.shadowMask & uint(SHADOW_RAY_INSTANCES);
    }
    else
      u[k] = (u[k] - share) / max(1.0 - share, 1.0e-6);
  }
  float3 result = float3(0.0);
  for(int k = 0; k < 2; k++)
  {
    if(weight[k] > 0.0)
      result += light3[k] * (sum[k] / weight[k]) * rayVisibility(p + n * offset, dir[k], dist[k], mask[k]);
  }
  return result * M_1_PI;
}

// What a matt surface at `p` sends back of the light on it: the lights', and what the probes know of the rest
float3 bounce(GltfRenderNode* node, float3 albedo, float3 p, float3 n, float3 v, float offset, inout uint seed)
{
  SceneFrameInfo* fi    = pushConst.frameInfo;
  const float3    light = directLight(node, p, n, offset, seed);
  const GiAround  about = giAround(pushConst.probes, pushConst.eye, p, n, v);
  float3          rest  = giIrradiance(about.light, n) * (1.0 - about.outside);
  if(about.outside > 0.0 && !hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
    rest += getIBLDiffuse(texturesCube[HDR_DIFFUSE_INDEX], n, fi.envRotation, fi.envIntensity) * about.outside;
  return min(albedo, float3(GI_MAX_ALBEDO)) * (light + rest);
}

float4 traceProbeRay(float3 origin, float3 dir, inout uint seed)
{
  SceneFrameInfo* fi = pushConst.frameInfo;
  RayDesc         ray;
  ray.Origin    = origin;
  ray.Direction = dir;
  ray.TMin      = 0.0;
  ray.TMax      = 1.0e6;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
  q.TraceRayInline(g_tlas, RAY_FLAG_FORCE_NON_OPAQUE, uint(INSTANCE_MASK_OTHER), ray);
  while(q.Proceed())
  {
    if(q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
      continue;
    // a surface that lets half the light through or more is as if not there: glass, thin hair
    if(rayOpacity(q.CandidateInstanceIndex(), q.CandidateInstanceID(), q.CandidatePrimitiveIndex(),
                  q.CandidateTriangleBarycentrics(), dir) >= 0.5)
      q.CommitNonOpaqueTriangleHit();
  }
  const bool  hitScene = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
  const float t        = hitScene ? q.CommittedRayT() : ray.TMax;

  // the ground plane, which is in no acceleration structure; where it fades, as often as it is there
  if(!hasFlag(fi.flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher))
  {
    const float tGround = infinitePlaneCrossing(origin, dir, t, fi);
    if(tGround > 0.0)
    {
      const float3 p = origin + dir * tGround;
      if(rand(seed) < groundFadeWeight(p, fi))
        return float4(bounce(nullptr, fi.infinitePlaneBaseColor, p, float3(0.0, 1.0, 0.0), -dir,
                             1.0e-5 * max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z)))), seed), tGround);
    }
  }

  if(!hitScene)
  {
    float3 sky = float3(0.0);
    if(!hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
      sky = getIBLRadianceGGX(texturesCube[HDR_GLOSSY_INDEX], dir, dir, GI_SKY_BLUR, fi.envRotation, fi.envIntensity);
    return float4(sky, GI_TO_SKY);
  }

  GltfRenderNode*           node      = pushConst.gltfScene->renderNodes + q.CommittedInstanceIndex();
  const GltfRenderNode      n         = *node;
  const GltfRenderPrimitive primitive = pushConst.gltfScene->renderPrimitives[q.CommittedInstanceID()];
  GltfShadeMaterial         material  = pushConst.gltfScene->materials[max(0, n.materialID)];
  const float2              b         = q.CommittedTriangleBarycentrics();
  const HitState            hit = getHitState(primitive, float3(1.0 - b.x - b.y, b.x, b.y), n.worldToObject, n.objectToWorld,
                                              q.CommittedPrimitiveIndex(), dir);
  if(!hit.frontFace && material.doubleSided == 0)
    return float4(float3(0.0), -t);

  // read about as coarsely as the ray stands for: a round has GI_RAYS of them for the whole sphere
  MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false,
                                      hit.texelDensity * t * sqrt(4.0 / float(GI_RAYS)));
  mesh.baseColorVertexMul = hit.color;
  mesh.masks              = hit.masks;
  const PbrMaterial mat   = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);
  const float3      facing = dot(hit.nrm, dir) > 0.0 ? hit.geonrm : hit.nrm;
  // (a metal's reflection counts as matt)
  const float3 sent = mat.emissive + bounce(node, mat.baseColor, hit.pos, facing, -dir, max(2.0 * hit.offsetDistance, 1.0e-5), seed);
  return float4(sent, t);
}

[shader("compute")]
[numthreads(GI_RAYS, 1, 1)]
void traceMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
  const uint    place = pushConst.updates[group.x];
  const GiProbe probe = probeOf(place);
  uint          seed  = xxhash32(uint3(place * uint(GI_RAYS) + thread.x, uint(pushConst.round), 0x7261u));
  float4        r     = traceProbeRay(probe.position, roundRay(place, int(thread.x)), seed);
  if(any(isnan(r.xyz)) || any(isinf(r.xyz)))
    r.xyz = float3(0.0);
  uint* to = pushConst.rays + (group.x * uint(GI_RAYS) + thread.x) * 4;
  for(int i = 0; i < 4; i++)
    to[i] = asuint(r[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]  // GI_DEPTH_SIDE^2: a thread a texel of the distances; the first also does the light
void blendMain(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
  const uint    place = pushConst.updates[group.x];
  const GiProbe probe = probeOf(place);
  uint*         row   = pushConst.probes + probe.row;
  uint*         from  = pushConst.rays + group.x * uint(GI_RAYS) * 4;
  const float3  texel = giDepthDirection(int(thread.x) % GI_DEPTH_SIDE, int(thread.x) / GI_DEPTH_SIDE);
  const float   reach = giMaxDepth(probe.spacing);

  float3 light[4]    = {float3(0.0), float3(0.0), float3(0.0), float3(0.0)};
  float4 sky         = float4(0.0);
  float  solid       = 0.0;
  float2 depth       = float2(0.0);
  float  depthWeight = 0.0;
  for(int i = 0; i < GI_RAYS; i++)
  {
    const float3 d    = roundRay(place, i);
    const float3 l    = float3(asfloat(from[i * 4]), asfloat(from[i * 4 + 1]), asfloat(from[i * 4 + 2]));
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

  // What the probe held, read by every thread before any writes (the barrier is the buffer's as well)
  const bool  same = all(int3(row[0], row[1], row[2]) == probe.cell);
  const float held = same ? asfloat(row[GI_COUNT]) : 0.0;
  const float3 was = float3(asfloat(row[GI_LIGHT]), asfloat(row[GI_LIGHT + 1]), asfloat(row[GI_LIGHT + 2]));
  GiTrend     trend = {};
  trend.drift       = asfloat(row[GI_TREND]);
  trend.scatter     = asfloat(row[GI_TREND + 1]);
  const float most  = max(was.x, max(was.y, was.z));
  trend             = giFollow(trend, max(light[0].x, max(light[0].y, light[0].z)), most, !(held > 0.0));
  const float keep  = giKeep(same, held, giChanging(trend, most));
  const float mix  = 1.0 / (keep + 1.0);
  float2      old  = giUnpack(row[GI_DEPTH + thread.x]);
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
