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

#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
// Raster runs in a fragment shader, where implicit-LOD .Sample() has valid screen-space
// derivatives and gives correct hardware mipmapping. Opt into that path in getTexture();
// the path tracer (compute/raygen) has no such derivatives and uses explicit mip 0 instead.
#define RASTER_PIPELINE 1
#include "gltf_material_eval.h.slang"
#include "shaderio.h"
#ifdef HAS_DLSS_MOTION
#include "dlss_util.h"  // calculateMotionVector (clip-pos overload) - only when DLAA motion attachment is built in
#endif
#include "get_hit.h.slang"
#include "common.h.slang"

// NVSHADERS are under: https://github.com/nvpro-samples/nvpro_core2/tree/main/nvshaders
#include "nvshaders/bsdf_functions.h.slang"
#include "nvshaders/bsdf_types.h.slang"
#include "nvshaders/functions.h.slang"
#include "nvshaders/hdr_env_sampling.h.slang"
#include "nvshaders/light_contrib.h.slang"

#include "sky_background.h.slang"  // makeSkySunLight
#include "ground.h.slang"
#include "aerial_perspective.h.slang"
#include "gltf_light_ies.h.slang"
#include "nvshaders/pbr_ggx_microfacet.h.slang"
#include "nvshaders/pbr_direct_eval.h.slang"
#include "nvshaders/pbr_ibl_eval.h.slang"
#include "nvshaders/ray_utils.h.slang"
#include "nvshaders/sample_blur.h.slang"
#include "raster_ibl.h.slang"


// Bindings
// clang-format off
[[vk::push_constant]]                                       ConstantBuffer<RasterPushConstant>  pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]                Texture2D                           allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]                SamplerState                        allSamplers[];
[[vk::binding(BindingPoints::eTexturesHdr, 0)]]             Sampler2D                           texturesHdr[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]            SamplerCube                         texturesCube[];

// Set 1 is SkyBruneton's runtime set -- the scattering LUTs and the atmosphere they were built
// from -- bound for aerial perspective alone. The path tracer binds the same set at index 3 of its
// own layout; a set number belongs to the pipeline, not to the resources, which is why the shared
// header takes them as arguments rather than declaring them.
[[vk::binding(0, 1)]] Sampler2D<float3>                       g_transmittance;
[[vk::binding(1, 1)]] Sampler3D<float4>                       g_scattering;
[[vk::binding(2, 1)]] Sampler3D<float4>                       g_singleMie;
[[vk::binding(3, 1)]] Sampler2D<float3>                       g_irradiance;
[[vk::binding(4, 1)]] ConstantBuffer<SkyAtmosphereParameters> g_atmosphere;

// Set 2 is the rasterizer's sun shadow map (Rasterizer::renderShadowMap): depth along the shadow
// light, a comparison sampler for the filter and a point sampler for the blocker search.
[[vk::binding(0, 2)]] Texture2D<float>        g_shadowMap;
[[vk::binding(1, 2)]] SamplerComparisonState  g_shadowCompare;
[[vk::binding(2, 2)]] SamplerState            g_shadowPoint;

// Set 3 is the scene's TLAS (a push descriptor), for the ray-traced shadows of the lights the
// shadow map does not cover. Pushed only when the scene has one; pushConst.rtShadowRays is 0 then.
[[vk::binding(0, 3)]] RaytracingAccelerationStructure g_tlas;
// ...and the occlusion pass's result (raster_occlusion.slang), when pushConst.occlusionReady
[[vk::binding(1, 3)]] Texture2DArray<float4>          g_occlusion;
// clang-format on

#include "surface_opacity.h.slang"
#include "raster_rays.h.slang"

// The slope of the receiver's plane in the shadow map, d(depth)/d(u, v), from the screen-space
// derivatives of its shadow-map coordinates (receiver-plane depth bias): sunShadow tilts each tap's
// comparison depth along it, so the taps on a curved or tilted surface's far side do not find the
// surface itself. Derivatives: call it where control flow is uniform, at the top of a fragment
// shader. No steeper than 85 degrees, where the plane stops being a useful guess.
float2 shadowReceiverSlope(float3 worldPos)
{
  SceneFrameInfo* fi   = pushConst.frameInfo;
  const float4    clip = mul(float4(worldPos, 1.0), fi.shadowViewProj);
  const float3    s    = float3(clip.xy * 0.5 + 0.5, clip.z);
  const float3    dx   = ddx(s);
  const float3    dy   = ddy(s);
  const float     det  = dx.x * dy.y - dx.y * dy.x;
  if(fi.shadowLightIndex < 0 || abs(det) < 1e-14)
    return float2(0.0);
  const float2 slope    = float2(dx.z * dy.y - dx.y * dy.z, dx.x * dy.z - dy.x * dx.z) / det;
  const float  maxSlope = 11.4 * fi.shadowTexelWorld * float(fi.shadowMapSize) / max(fi.shadowDepthRange, 1e-6);
  return clamp(slope, -maxSlope, maxSlope);
}

// How much of the shadow light reaches `worldPos`: 1 lit, 0 in shadow. `receiverSlope`:
// shadowReceiverSlope's, or 0 for the flat comparison.
//
// Contact-hardening soft shadows (PCSS). A blocker search finds the average occluder depth, the
// penumbra is (receiver - blocker) x tan(the light's angular radius) -- the same angular size the
// path tracer samples the light's disk with, so one softness matches between the two -- and a
// rotated Vogel-disk PCF filters over it. Without contact hardening the radius is fixed by the
// light's size at a typical occluder distance. Everything is in metres until the last step.
float sunShadow(float3 worldPos, float3 geoNormal, float3 toLight, float angularSize, float2 pixel, float2 receiverSlope = float2(0.0))
{
  SceneFrameInfo* fi = pushConst.frameInfo;

  // Offset along the normal by how grazing the light is: what the depth bias alone cannot fix.
  const float  NoL      = dot(geoNormal, toLight);
  const float3 n        = NoL < 0.0 ? -geoNormal : geoNormal;
  const float  sinTheta = sqrt(saturate(1.0 - NoL * NoL));
  const float3 p        = worldPos + n * fi.shadowNormalBias * max(sinTheta, 0.2);

  const float4 clip = mul(float4(p, 1.0), fi.shadowViewProj);
  const float2 uv   = clip.xy * 0.5 + 0.5;
  if(any(uv < 0.0) || any(uv > 1.0) || clip.z <= 0.0)
    return 1.0;  // outside the box: nothing there casts
  // Past the far plane is beyond every caster: shadowed wherever the map has a blocker.
  const float receiver = min(clip.z, 1.0) - fi.shadowBias / fi.shadowDepthRange;

  const float tanHalf    = tan(0.5 * angularSize);
  const float uvPerMetre = 1.0 / (fi.shadowTexelWorld * float(fi.shadowMapSize));
  const float maxRadius  = 48.0 * fi.shadowTexelWorld;
  // (turned every frame where DLSS adds the frames up, which jitters them)
  const float phi = (any(fi.jitter != 0.0) ? rasterNoise(pixel, 1).x : interleavedGradientNoise(pixel)) * 6.28318531;

  float radius;
  if(fi.shadowContactHardening != 0)
  {
    // The widest penumbra any occluder could throw here comes from one at the near plane.
    const float search = clamp(receiver * fi.shadowDepthRange * tanHalf, 2.0 * fi.shadowMinRadius, maxRadius);
    float       sum    = 0.0;
    int         count  = 0;
    [unroll]
    for(int i = 0; i < 16; ++i)
    {
      const float2 o = vogelDisk(i, 16, phi) * search * uvPerMetre;
      const float  d = g_shadowMap.SampleLevel(g_shadowPoint, uv + o, 0.0);
      if(d < receiver + dot(o, receiverSlope))
      {
        sum += d;
        ++count;
      }
    }
    if(count == 0)
      return 1.0;
    // every tap of the widest penumbra blocked: the umbra, no filter needed
    if(count == 16)
      return 0.0;
    const float blocker = sum / float(count);
    radius              = (receiver - blocker) * fi.shadowDepthRange * tanHalf;
  }
  else
  {
    radius = 0.25 * fi.shadowDepthRange * tanHalf;
  }
  radius = clamp(radius, fi.shadowMinRadius, maxRadius);

  float lit = 0.0;
  [unroll]
  for(int i = 0; i < 32; ++i)
  {
    const float2 o = vogelDisk(i, 32, phi) * radius * uvPerMetre;
    lit += g_shadowMap.SampleCmpLevelZero(g_shadowCompare, uv + o, receiver + dot(o, receiverSlope));
  }
  return lit / 32.0;
}

// A texel of the occlusion pass, its shadows as cluster `cluster` orders its lights
RasterOcclusion occlusionTexel(int2 q, int cluster)
{
  RasterOcclusion o;
  for(int i = 0; i < RASTER_SHADOW_LAYERS; i++)
    o.layers[i] = g_occlusion.Load(int4(q, i, 0));
  return occlusionInCluster(o, pushConst.lightClusters, occlusionCluster(q, o.layers[0].y), cluster, rasterOcclusionNone());
}

// ... and its bounced light
RasterBounced bouncedTexel(int2 q)
{
  return {g_occlusion.Load(int4(q, RASTER_LAYER_LIGHT, 0)), g_occlusion.Load(int4(q, RASTER_LAYER_COLOUR, 0))};
}

// The bounced light of rasterOcclusion, from the four texels at `base`, `f` the way to the farther ones. A loop of
// its own, before the shadows' (raster_occlusion.slang, accumulateLight, has why).
RasterBounced upsampledBounced(int2 base, float2 f, int2 size, SeenPlane plane, float depth)
{
  RasterBounced sum          = rasterBouncedNone();
  float         weight       = 0.0;
  int2          nearest      = int2(-1);
  float         nearestDelta = 1e30;
  for(int i = 0; i < 4; i++)
  {
    const int2  o  = int2(i & 1, i >> 1);
    const int2  q  = clamp(base + o, int2(0), size - 1);
    const float qd = g_occlusion.Load(int4(q, 0, 0)).y;
    if(qd <= 0.0)
      continue;
    if(abs(qd - depth) < nearestDelta)
    {
      nearestDelta = abs(qd - depth);
      nearest      = q;
    }
    const float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y) * samePlane(plane, q, qd);
    if(w <= 0.0)
      continue;
    const RasterBounced b = bouncedTexel(q);
    sum.light += w * b.light;
    sum.colour += w * b.colour;
    weight += w;
  }
  if(weight >= 1e-3)
    return {sum.light / weight, sum.colour / weight};
  if(nearest.x >= 0 && nearestDelta <= 0.03 * depth)
    return bouncedTexel(nearest);
  return rasterBouncedNone();
}

// The occlusion pass's result at a fragment: a bilinear upsample of its half-resolution texels, each
// weighted by how near it is to the plane of the fragment's surface (`N`, the triangle's normal), so
// nothing comes across a silhouette or round a corner; where none is on it (a hair's ribbons, thinner than
// a texel, over each other), the nearest in depth, and of that no bounced light if it is another surface's.
// False where no texel has a surface (the edge of a thin surface over the background) or the pass did not
// run. `cluster` is the fragment's own (fragmentCluster): the shadows come back in the order of its list.
bool rasterOcclusion(float2 fragCoord, float3 worldPos, float3 N, int cluster, out RasterOcclusion occ, out RasterBounced bounced)
{
  occ     = rasterOcclusionNone();
  bounced = rasterBouncedNone();
  if(pushConst.occlusionReady == 0)
    return false;
  uint3 size;
  g_occlusion.GetDimensions(size.x, size.y, size.z);
  const float d = max(viewDepth(worldPos), 1e-3);
  // a texel stands for the top-left pixel of its 2x2 block (traceMain): its centre is at +0.25
  const float2    u    = fragCoord * 0.5 - 0.25;
  const int2      base  = int2(floor(u));
  const float2    f     = u - float2(base);
  const SeenPlane plane = seenPlane(worldPos, N);
  if(pushConst.bouncedFrames > 0)
    bounced = upsampledBounced(base, f, int2(size.xy), plane, d);
  RasterOcclusion sum = rasterOcclusionNone();
  for(int i = 0; i < RASTER_SHADOW_LAYERS; i++)
    sum.layers[i] = float4(0.0);
  float wsum         = 0.0;
  int2  nearest      = int2(-1);
  float nearestDelta = 1e30;
  for(int i = 0; i < 4; i++)
  {
    const int2  o  = int2(i & 1, i >> 1);
    const int2  q  = clamp(base + o, int2(0), int2(size.xy) - 1);
    const float qd = g_occlusion.Load(int4(q, 0, 0)).y;
    if(qd <= 0.0)
      continue;
    if(abs(qd - d) < nearestDelta)
    {
      nearestDelta = abs(qd - d);
      nearest      = q;
    }
    const float w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y) * samePlane(plane, q, qd);
    if(w <= 0.0)
      continue;
    const RasterOcclusion t = occlusionTexel(q, cluster);
    for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
      sum.layers[l] += w * t.layers[l];
    wsum += w;
  }
  if(wsum < 1e-3)
  {
    if(nearest.x < 0)
      return false;
    occ = occlusionTexel(nearest, cluster);
    return true;
  }
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    occ.layers[l] = sum.layers[l] / wsum;
  return true;
}

// The light cluster of a fragment, for its list of lights (light_clusters.h.slang)
int fragmentCluster(float2 fragCoord, float3 worldPos)
{
  const float2 size = pushConst.frameInfo.imageSize;
  return lightClusterIndex(fragCoord.x, fragCoord.y, size.x, size.y, viewDepth(worldPos));
}

// How near the eye the sun's shadow map is too coarse for what throws the shadow (a nose, a chin, a lock of hair), and
// how far off such a thing is, in metres: there a ray looks as well
static const float SUN_NEAR  = 5.0;
static const float SUN_REACH = 0.6;
// How far off a strand another is that counts as before it, at most, in metres
static const float HAIR_CLOSE = 0.004;

// The shadow term for light `lightIndex`, the `place`-th of the fragment's list: the shadow map's for the
// shadow light, and near the eye a ray's; for the others, the occlusion pass's when it has this fragment, else traced here when
// the scene has a TLAS, else 1. Traced here, the lights past the slots take a ray each.
float lightShadow(int place, int lightIndex, GltfLight light, HitState hit, float3 geoNormal, float2 pixel, float2 receiverSlope,
                  bool haveOcclusion, RasterOcclusion occ, bool nearRay = true)
{
  if(lightIndex == pushConst.frameInfo.shadowLightIndex && light.type == LightType::eLightTypeDirectional)
  {
    const float lit  = sunShadow(hit.pos, geoNormal, -light.direction, light.angularSizeOrInvRange, pixel, receiverSlope);
    const float near = nearRay && pushConst.rtShadowRays > 0 && pushConst.frameInfo.rasterPeople > 1 ? smoothstep(SUN_NEAR, 0.8 * SUN_NEAR, viewDepth(hit.pos)) : 0.0;
    return lit <= 0.0 || near <= 0.0 ? lit : lit * lerp(1.0, rayTracedShadow(lightIndex, light, hit, geoNormal, pixel, 1, SUN_REACH), near);
  }
  if(pushConst.rtShadowRays <= 0)
    return 1.0;
  if(haveOcclusion)
    return rasterOcclusionShadow(occ, min(place, RASTER_OCCLUSION_REST));
  const int rays = place < LC_SHADOW_SLOTS ? pushConst.rtShadowRays : 1;
  if(lightIndex >= LC_GLOW)
    return rayTracedGlowShadow(lightIndex & 255, pushConst.gltfScene.glowLights[lightIndex - LC_GLOW], hit, geoNormal, pixel, rays);
  return rayTracedShadow(lightIndex, light, hit, geoNormal, pixel, rays);
}

// ... for a strand of hair, of which the map only tells whether another is before it, so that one gets all of the
// sun or none: near the eye a ray goes through the hair before it, which takes a part of the light at each layer
// (hairLayer), and the map tells of what is further off than that.
float hairShadow(int place, int lightIndex, GltfLight light, HitState hit, float2 pixel, float2 receiverSlope, bool haveOcclusion, RasterOcclusion occ)
{
  const float near = lightIndex == pushConst.frameInfo.shadowLightIndex && light.type == LightType::eLightTypeDirectional
                             && pushConst.rtShadowRays > 0 && pushConst.frameInfo.rasterPeople > 1 ?
                         smoothstep(SUN_NEAR, 0.8 * SUN_NEAR, viewDepth(hit.pos)) :
                         0.0;
  const float map  = near < 1.0 ? lightShadow(place, lightIndex, light, hit, hit.geonrm, pixel, receiverSlope, haveOcclusion, occ, false) : 0.0;
  if(near <= 0.0)
    return map;
  const float3 toSun = -light.direction;
  // (it sets out a little past the strand, which those about it lie as close to as they do to each other)
  HitState from  = hit;
  from.pos       = hit.pos + toSun * (HAIR_CLOSE * rasterNoise(pixel, 9).x);
  from.shadowPos = from.pos;
  const float through = rayTracedShadow(lightIndex, light, from, hit.geonrm, pixel, 1, SUN_REACH);
  const float past    = through > 0.0 ? sunShadow(hit.pos + toSun * SUN_REACH, hit.geonrm, toSun, light.angularSizeOrInvRange, pixel, receiverSlope) : 0.0;
  return lerp(map, through * past, near);
}

// What occlusion `ao` leaves of a diffuse lobe of `albedo` once the light it blocks bounces back off
// the nearby surfaces (Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect
// Occlusion"; Unreal's AOMultiBounce).
float3 aoMultiBounce(float ao, float3 albedo)
{
  const float3 a = 2.0404 * albedo - 0.3324;
  const float3 b = -4.7951 * albedo + 0.6417;
  const float3 c = 2.7552 * albedo + 0.6903;
  return max(float3(ao), ((ao * a + b) * ao + c) * ao);
}

// The share of a specular lobe's environment light that occlusion `ao` leaves, at the view's angle
// and the lobe's GGX alpha (Lagarde and de Rousiers 2014, "Moving Frostbite to PBR").
float specularOcclusion(float NoV, float ao, float alpha)
{
  return saturate(pow(NoV + ao, exp2(-16.0 * alpha - 1.0)) - 1.0 + ao);
}

// The GGX alphas of a surface whose normal turns within the pixel: as much rougher as the highlights of all those
// normals are together, or fine threads and folds seen from afar glitter and streak (Tokuyoshi and Kaplanyan 2019,
// "Improved Geometric Specular Antialiasing"). Taken where every fragment of the quad comes by.
float2 steadyRoughness(float2 alpha, float3 n)
{
  const float3 dx     = ddx(n);
  const float3 dy     = ddy(n);
  const float  spread = min(M_1_PI * (dot(dx, dx) + dot(dy, dy)), 0.18);
  return sqrt(saturate(alpha * alpha + spread));
}

#include "raster_character.h.slang"


// Where in its triangle a fragment is. The hardware says (VK_KHR_fragment_shader_barycentric), but a
// software Vulkan driver may not (USE_SOFTWARE_VULKAN in CMakeLists.txt): there it is worked out from
// the interpolated world position, which is linear over the triangle too.
#ifdef RASTER_BARYCENTRICS_FROM_POSITION
#define BARYCENTRICS_INPUT
#define BARYCENTRICS() barycentricsAt(input.worldPos, primitiveID)

float3 barycentricsAt(float3 worldPos, uint primitiveID)
{
  GltfRenderNode      renderNode      = pushConst.gltfScene->renderNodes[pushConst.renderNodeID];
  GltfRenderPrimitive renderPrimitive = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  const uint3         idx             = getTriangleIndices(renderPrimitive, int(primitiveID));
  const float3 p0 = mul(float4(getVertexPosition(renderPrimitive, idx.x), 1.0), renderNode.objectToWorld).xyz;
  const float3 e1 = mul(float4(getVertexPosition(renderPrimitive, idx.y), 1.0), renderNode.objectToWorld).xyz - p0;
  const float3 e2 = mul(float4(getVertexPosition(renderPrimitive, idx.z), 1.0), renderNode.objectToWorld).xyz - p0;
  const float3 d  = worldPos - p0;
  const float3 n  = cross(e1, e2);
  const float  nn = dot(n, n);
  if(nn <= 0.0)
    return float3(1.0, 0.0, 0.0);
  const float v = dot(cross(d, e2), n) / nn;
  const float w = dot(cross(e1, d), n) / nn;
  return float3(1.0 - v - w, v, w);
}
#else
#define BARYCENTRICS_INPUT , float3 baryWeights: SV_Barycentrics
#define BARYCENTRICS() baryWeights
#endif

// Define the vertex attributes that will be provided by the vertex buffer
// Note: In Slang, we use semantic annotations (: POSITION, etc.) to specify
// how these fields map to vertex buffer data
struct VertexInput
{
  [[vk::binding(0)]]
  float3 position : POSITION;  // Vertex position in model space
};

// Define the data that will be interpolated and passed from vertex to fragment shader
// Note: SV_Position is a special semantic in Slang/HLSL for the clip-space position
//
// currClipUnjit/prevClipUnjit are clip-space positions WITHOUT the DLSS sub-pixel jitter.
// They are used in the fragment shader to compute screen-space motion vectors that the
// DLSS network expects (NGX wants un-jittered MVs and de-jitters them itself via
// InJitterOffsetX/Y). When DLAA is disabled `position` and `currClipUnjit` are identical
// because frameInfo.jitter defaults to (0,0). The unjittered fields are only emitted in
// builds that ship the motion attachment (USE_DLSS=ON); USE_DLSS=OFF builds drop them so
// Slang's DCE removes the prevMVP multiply and the extra interpolators.
struct VertexOutput
{
  float4 position : SV_Position;  // Clip space position (jittered when DLAA on) - required
  float3 worldPos;
#ifdef HAS_DLSS_MOTION
  float4 currClipUnjit;  // Current-frame unjittered clip-space position
  float4 prevClipUnjit;  // Previous-frame unjittered clip-space position
#endif
  float4 fibreDetail;    // tangent correction in world space, stable variation per follower
  float  hairOwn;        // how wide a strand of hair is over how wide it is drawn (widenedHair); 1 for all else
};

// Define the final output of the fragment shader. Color attachments:
//   0 = shaded color (or DLAA input when enabled)
//   1 = render-node ID for silhouette/picking
//   2 = screen-space motion vector ([prev - curr] in normalized 0..1 screen UV) for DLAA -
//       ONLY in USE_DLSS=ON builds. USE_DLSS=OFF binaries drop this attachment entirely so
//       the rasterizer pipeline has 2 color outputs and the rasterizer's Dlss (Kind::SR)
//       instance never allocates a motion image. HAS_DLSS_MOTION is passed by CMake when USE_DLSS=ON.
struct PixelOutput
{
  float4 color : SV_TARGET0;
  float4 selection : SV_TARGET1;
#ifdef HAS_DLSS_MOTION
  float2 motion : SV_TARGET2;
#endif
};


// ---------- Screen-space transmission (KHR_materials_transmission, ibl.glsl:58-114) ----------
//
// `texturesHdr[HDR_OPAQUE_INDEX]` was filled by the rasterizer's first pass with the resolved
// opaque image downsized to OPAQUE_COLOR_SIZE x OPAQUE_COLOR_SIZE plus a full mip chain.
// Roughness drives the mip LOD via `applyIorToRoughness(roughness, ior) * log2(size)`, the same
// mapping the Khronos reference uses.

float3 getTransmissionSample(float2 uv, float roughness, float ior)
{
  float framebufferLod = log2(float(OPAQUE_COLOR_SIZE)) * applyIorToRoughness(roughness, ior);
  return texturesHdr[HDR_OPAQUE_INDEX].SampleLevel(uv, framebufferLod).rgb;
}

// The environment about a surface at `P` of normal `N` seen along `V`, and the probes' light there where the
// frame has probes
// `bounced`: the occlusion pass's at the fragment, for the light it gathered there, where it did
RasterIbl rasterIbl(float3 P, float3 N, float3 V, RasterBounced bounced)
{
  SceneFrameInfo* fi  = pushConst.frameInfo;
  RasterIbl       ibl;
  ibl.diffuseEnv      = texturesCube[HDR_DIFFUSE_INDEX];
  ibl.glossyEnv       = texturesCube[HDR_GLOSSY_INDEX];
  ibl.ggxLut          = texturesHdr[HDR_LUT_INDEX];
  ibl.sheenLut        = texturesHdr[HDR_SHEEN_INDEX];
  ibl.envRotation     = fi.envRotation;
  ibl.envIntensity    = hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment) ? 0.0 : fi.envIntensity;
  ibl.probes          = pushConst.giProbes != nullptr;
  ibl.about.light     = giNone();
  ibl.about.outside   = 1.0;
  if(ibl.probes)
    ibl.about = giAround(pushConst.giProbes, float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z), P, N, V);
  ibl.gathered = pushConst.bouncedFrames > 0 && bounced.colour.z > 0.0;
  ibl.here     = bounced;
  ibl.faceN    = dot(N, V) < 0.0 ? -N : N;
  return ibl;
}

#if GLTF_USE_RETROREFLECTION
// KHR_materials_retroreflection excludes additional lobes -- transmission, clearcoat, and sheen --
// from the mirrored-V blend: they see the real V and are added back untouched (see the
// `cf - cfBrdf` isolation below). Anisotropy and iridescence stay in, since they're direction-
// dependent modifiers of the base metal/dielectric lobe and must see the same (mirrored) V that
// lobe uses (per Khronos spec author confirmation, github.com/KhronosGroup/glTF/pull/2610).
PbrMaterial disableExcludedRetroLobes(PbrMaterial mat)
{
  mat.transmission              = 0.0f;
  mat.diffuseTransmissionFactor = 0.0f;
  mat.clearcoat                 = 0.0f;
  mat.sheenColor                = float3(0.0f);
  return mat;
}

// MRM (Portsmouth et al. 2026): blend reflection lobes only; keep regular BTDF (Portsmouth Sec. 5).
float3 bsdfEvalPunctualKhronosMRM(PbrMaterial mat, float3 V, float3 pointToLight, float3 lightIntensity, float3 transmissionRay, float dttThickness, Sampler2D sheenLUT, float lightSinAlpha)
{
  float3 cf = bsdfEvaluatePunctualKhronos(mat, V, pointToLight, lightIntensity, transmissionRay, dttThickness, sheenLUT, lightSinAlpha);
  if(mat.retroreflection <= 0.0f)
    return cf;

  PbrMaterial matBrdf = disableExcludedRetroLobes(mat);
  float3 cfBrdf = bsdfEvaluatePunctualKhronos(matBrdf, V, pointToLight, lightIntensity, transmissionRay, dttThickness, sheenLUT, lightSinAlpha);

  // V is outgoing (toward camera); MRM uses the incident view ray: reflect(-V, N).
  float3 Vp = reflect(-V, mat.N);
  float3 crBrdf = bsdfEvaluatePunctualKhronos(matBrdf, Vp, pointToLight, lightIntensity, transmissionRay, dttThickness, sheenLUT, lightSinAlpha);
  return (cf - cfBrdf) + lerp(cfBrdf, crBrdf, mat.retroreflection);
}

float3 evalRasterIBLMRM(PbrMaterial mat,
                        float3      V,
                        RasterIbl   ibl,
                        float       dttThickness,
                        float3      f_specular_transmission,
                        bool        haveTransmissionSample,
                        float3      diffuseOcclusion,
                        float       specularOcclusion)
{
  float3 cf = evalRasterIBL(mat, V, ibl, dttThickness, f_specular_transmission, haveTransmissionSample, diffuseOcclusion, specularOcclusion);
  if(mat.retroreflection <= 0.0f)
    return cf;

  PbrMaterial matBrdf = disableExcludedRetroLobes(mat);
  float3      cfBrdf  = evalRasterIBL(matBrdf, V, ibl, dttThickness, float3(0.0f), false, diffuseOcclusion, specularOcclusion);

  float3 Vp     = reflect(-V, mat.N);
  float3 crBrdf = evalRasterIBL(matBrdf, Vp, ibl, dttThickness, float3(0.0f), false, diffuseOcclusion, specularOcclusion);
  return (cf - cfBrdf) + lerp(cfBrdf, crBrdf, mat.retroreflection);
}
#endif

float3 getIBLVolumeRefraction(float3   n,
                              float3   v,
                              float    perceptualRoughness,
                              float3   baseColor,
                              float3   worldPos,
                              float3x3 modelMatrix3,
                              float    ior,
                              float    thickness,
                              float3   attenuationColor,
                              float    attenuationDistance,
                              float    dispersion)
{
  // Khronos uses a 4x4 model matrix; we only need column lengths for thickness scaling. We pass
  // a mat3 of the upper-left of objectToWorld which is sufficient.
  // Emulate getVolumeTransmissionRay() inline using mat3.
  // (Keeps signatures simple and avoids passing full mat4.)

  float3 modelScale;
  modelScale.x = length(modelMatrix3[0]);
  modelScale.y = length(modelMatrix3[1]);
  modelScale.z = length(modelMatrix3[2]);

  float3 transmittedLight;
  float  transmissionRayLength = 0.0;

  if(dispersion > 0.0)
  {
    // Per-channel IOR for chromatic dispersion (ibl.glsl:73-95).
    float halfSpread = (ior - 1.0) * 0.025 * dispersion;
    float iors[3]    = { ior - halfSpread, ior, ior + halfSpread };

    [unroll]
    for(int i = 0; i < 3; i++)
    {
      float3 refractionVector = refract(-v, normalize(n), 1.0 / iors[i]);
      float3 transmissionRay  = normalize(refractionVector) * thickness * modelScale;
      transmissionRayLength   = length(transmissionRay);  // overwritten by blue ray; matches reference
      float3 refractedRayExit = worldPos + transmissionRay;

      float4 ndcPos           = mul(float4(refractedRayExit, 1.0), pushConst.frameInfo.viewProjMatrix);
      float2 refractionCoords = ndcPos.xy / max(abs(ndcPos.w), 1e-6);
      refractionCoords        = refractionCoords * 0.5 + 0.5;

      transmittedLight[i] = getTransmissionSample(refractionCoords, perceptualRoughness, iors[i])[i];
    }
  }
  else
  {
    float3 refractionVector = refract(-v, normalize(n), 1.0 / ior);
    float3 transmissionRay  = normalize(refractionVector) * thickness * modelScale;
    transmissionRayLength   = length(transmissionRay);
    float3 refractedRayExit = worldPos + transmissionRay;

    float4 ndcPos           = mul(float4(refractedRayExit, 1.0), pushConst.frameInfo.viewProjMatrix);
    float2 refractionCoords = ndcPos.xy / max(abs(ndcPos.w), 1e-6);
    refractionCoords        = refractionCoords * 0.5 + 0.5;

    transmittedLight = getTransmissionSample(refractionCoords, perceptualRoughness, ior);
  }

  float3 attenuatedColor = applyVolumeAttenuation(transmittedLight, transmissionRayLength, attenuationColor, attenuationDistance);
  return attenuatedColor * baseColor;
}

// UV1 is constant across both edges of the ribbon. Give each follower
// its own smooth curve in head space, in cm. Use the same offset for
// current and previous vertices so the added fibres follow the parent.
#include "curve_offset.h.slang"

float3 followerOffset(uint vertexID, uint instanceID, float4x4 objectToWorld, out float4 detail)
{
  detail = float4(0);
  if(instanceID == 0)
    return float3(0);
  const GltfRenderPrimitive prim = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  return curveOffset(prim.vertexBuffer.texCoord1[vertexID], prim.vertexBuffer.texCoord0[vertexID].y, instanceID, objectToWorld, detail);
}

// ---------- Hair thinner than a pixel ----------
//
// A strand is thinner than a pixel from any distance people are looked at from, and a pixel meets so thin a triangle
// here and there: a row of dots, others with every frame. So one is drawn no thinner than
// SceneFrameInfo::rasterHairWidth pixels, facing the eye: an unbroken line, which DLSS follows. Far off that would make
// too much of it, so there it shows in fewer of the pixels it covers, others every frame, by what its own width fills
// of them. That counts for more than it is: a strand here stands for several of a real head's, and where few of its
// pixels are drawn at a time DLSS leaves specks of one that moves. Its last part thins out to a point, and so shows in
// ever fewer from near by as well: a lock ends in wisps, not as if cut off.
static const float kHairFills = 20.0;

struct HairRibbon
{
  float3 shift = float3(0.0);  // how far to move the vertex, in the world
  float  own   = 1.0;          // its width over the one it is drawn at
};

HairRibbon widenedHair(GltfRenderNode node, float3 pos, uint vertexID, uint instanceID)
{
  HairRibbon ribbon = {};
#if MAT_EXT_HAIR
  // Keep one continuous parent for temporal reconstruction. The extra fibres
  // may be subpixel so overlapping strands still leave fine separations.
  const float least = pushConst.frameInfo.rasterHairWidth * (instanceID == 0 ? 1.0 : 0.62);
  if(least <= 0.0)
    return ribbon;
  const float root = pushConst.gltfScene->materials[pushConst.materialID].hairRootWidth;
  const float tip  = pushConst.gltfScene->materials[pushConst.materialID].hairTipWidth;
  if(root <= 0.0)
    return ribbon;
  const GltfRenderPrimitive ribbons = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  if(ribbons.vertexBuffer.texCoord0 == nullptr || !hasVertexTangent(ribbons))
    return ribbon;

  // Across the ribbon goes UV.x, from one edge to the other, and along the strand UV.y
  const float2   uv     = ribbons.vertexBuffer.texCoord0[vertexID];
  const float    rootV  = pushConst.gltfScene->materials[pushConst.materialID].hairRootV;
  const float3   across = mul(float4(getVertexTangent(ribbons, vertexID).xyz, 0.0), node.objectToWorld).xyz;
  const float3   facing = mul(float4(getVertexNormal(ribbons, vertexID), 0.0), node.objectToWorld).xyz;
  const float4x4 view   = pushConst.frameInfo.viewProjMatrix;
  const float3   eye    = float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
  const float3   toEye  = hasFlag(pushConst.frameInfo.flags, SceneFrameInfoFlags::eSceneIsOrthographic) ?
                              mul(float4(0, 0, 1, 0), pushConst.frameInfo.viewInv).xyz :
                              eye - pos;
  const float3 side = cross(cross(facing, across), toEye);
  if(!(dot(side, side) > 1e-30))
    return ribbon;

  // a pixel's height out there, in the world
  const float depth = abs(mul(float4(pos, 1.0), view).w);
  const float pixel = 2.0 * depth / max(length(float3(view[0][1], view[1][1], view[2][1])) * pushConst.frameInfo.imageSize.y, 1e-6);
  const float along = saturate(abs(uv.y - rootV));
  const float own   = 0.5 * lerp(root, tip, along);  // half its width, in the mesh's units: as thin at each place as it is far along
  const float half_ = 0.5 * lerp(root, tip, along * along * along) * length(across);  // ... and as hair has it, in the world
  const float drawn = max(half_, 0.5 * least * pixel);
  const float edge  = uv.x < 0.5 ? -1.0 : 1.0;
  ribbon.shift      = (normalize(side) * drawn - across * own) * edge;
  ribbon.own        = half_ / max(drawn, 1e-9);
#endif
  return ribbon;
}

// Whether a strand leaves this pixel out this frame. Each piece of one by a chance of its own: two that lie over each
// other fill a pixel for what both are worth
bool hairLeftOut(float ofItself, float2 pixel, uint primitiveID)
{
  const float share = min(1.0, kHairFills * ofItself);  // of the pixels it covers, how many it shows in
  if(share >= 1.0)
    return false;
  const float own = frac(float((primitiveID >> 1) & 0xFFFF) * 0.61803399);  // (two triangles to a piece)
  return frac(rasterNoise(pixel, 61).x + own) >= share;
}

//------------------------------------------------------------------------------
// Vertex Shader
//
// SV_Position is the UN-JITTERED clip-space position with a post-projection NDC
// shift applied from frameInfo.jitter so the rasterizer samples sub-pixel offsets
// for DLAA. The shift mirrors the standard "translate viewProj in clip-space"
// trick (`clip.xy -= jitter * 2/imageSize * clip.w`)
//
// The previous clip position is where this vertex was drawn last frame: its position before the
// skin or morph moved it, under the transform its instance had (the tables the path tracer's
// motion reads too). A null table, or a primitive's null row, means it has not moved that way.
//------------------------------------------------------------------------------
[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint vertexID: SV_VertexID, uint instanceID: SV_InstanceID)
{
  GltfRenderNode renderNode = pushConst.gltfScene.renderNodes[pushConst.renderNodeID];

  float4 detail = {};
  const float3 follower = followerOffset(vertexID, instanceID, renderNode.objectToWorld, detail);
  float3 pos = mul(float4(input.position + follower, 1.0), renderNode.objectToWorld).xyz;

  const HairRibbon hair = widenedHair(renderNode, pos, vertexID, instanceID);
  pos += hair.shift;

  VertexOutput output;
  output.worldPos  = pos;
  output.hairOwn   = hair.own;
  output.fibreDetail = detail;

#ifdef HAS_DLSS_MOTION
  // DLSS path: emit unjittered clip-space positions for fragment-side MV calc, then
  // post-multiply by the per-frame jitter shift to produce the rasterizer's sample positions.
  output.currClipUnjit = mul(float4(pos, 1.0), pushConst.frameInfo.viewProjMatrix);
  float3 prevObjPos = input.position;
  if(pushConst.prevVertexPositions != nullptr)
  {
    float3* prevPositions = pushConst.prevVertexPositions[pushConst.renderPrimID];
    if(prevPositions != nullptr)
      prevObjPos = prevPositions[vertexID];
  }
  const float4x4 prevObjectToWorld = pushConst.prevRenderNodeObjectToWorld != nullptr ?
                                         pushConst.prevRenderNodeObjectToWorld[pushConst.renderNodeID] :
                                         renderNode.objectToWorld;
  // (a strand was as wide a frame ago)
  const float3 prevPos = mul(float4(prevObjPos + follower, 1.0), prevObjectToWorld).xyz + hair.shift;
  output.prevClipUnjit = mul(float4(prevPos, 1.0), pushConst.frameInfo.prevMVP);

  // Apply DLAA sub-pixel jitter as a post-projection clip-space shift. Equivalent to multiplying
  // by `translate(-jitter*(2/imgSize, 2/imgSize, 0)) * viewProj` on the host. When DLAA is
  // disabled at runtime the host writes jitter=(0,0) so output.position == currClipUnjit.
  float4 jittered = output.currClipUnjit;
  jittered.xy -= pushConst.frameInfo.jitter * (2.0 / pushConst.frameInfo.imageSize) * jittered.w;
  output.position = jittered;
#else
  // Non-DLSS build: no jitter, no MV - the standard rasterizer clip-space position is enough.
  output.position = mul(float4(pos, 1.0), pushConst.frameInfo.viewProjMatrix);
#endif

  return output;
}

//------------------------------------------------------------------------------
// Fragment/Pixel Shader
//------------------------------------------------------------------------------
// Pixel-space motion vector shared with the path tracer (dlss_util.h::calculateMotionVector).
// We pass UN-JITTERED clip-space positions before the perspective divide (interpolated across
// the triangle by the rasterizer) so the projective interpolation is correct, then the helper
// performs the /w per fragment. NGX's InMVScaleX/Y stays at 1.0, matching DLSS-RR.
PixelOutput shadePixel(VertexOutput input, uint primitiveID, float3 bary, bool curve, float4 tint)
{
  PixelOutput output;
  output.color.a  = 1.0;
  g_rasterMipBias = pushConst.frameInfo.rasterMipBias;
#ifdef HAS_DLSS_MOTION
  output.motion = calculateMotionVector(input.currClipUnjit, input.prevClipUnjit, pushConst.frameInfo.imageSize);
#endif
  // Here, before any branch: it takes screen-space derivatives
  const float2 shadowSlope = shadowReceiverSlope(input.worldPos);
  // (the prepass has left these out of the depth that this is tested against)
  if(!curve && pushConst.prepassDepth == 0 && hairLeftOut(input.hairOwn, input.position.xy, primitiveID))
    discard;

  // Setting up scene info
  GltfShadeMaterial material   = pushConst.gltfScene->materials[pushConst.materialID];      // Buffer of materials
  GltfRenderNode    renderNode = pushConst.gltfScene->renderNodes[pushConst.renderNodeID];  // Buffer of render nodes
  GltfRenderPrimitive renderPrimitive = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];  // Buffer of meshes

  float3 cameraPos =
      float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
  float3 worldRayDirection;
  if(hasFlag(pushConst.frameInfo.flags, SceneFrameInfoFlags::eSceneIsOrthographic))
  {
    worldRayDirection = normalize(mul(float4(0, 0, -1, 0), pushConst.frameInfo.viewInv).xyz);
  }
  else
  {
    worldRayDirection = normalize(input.worldPos - cameraPos);
  }

  HitState hit = getHitState(renderPrimitive, bary, renderNode.worldToObject, renderNode.objectToWorld,
                             primitiveID, worldRayDirection);
#if MAT_EXT_HAIR
  // A follower shares its parent's attributes but receives light at its own position.
  if(material.hairStrands > 0.0)
    hit.pos = input.worldPos;
#endif
  if(curve)
    hit.color = tint;
  const RasterEye eye = rasterEye(material, hit, -worldRayDirection);

  // Evaluate the material at the hit point
  MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, 0.0f);
  mesh.baseColorVertexMul = hit.color;
  mesh.masks              = hit.masks;
  PbrMaterial pbrMat      = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);
  const float eyeCoat = steadyRoughness(float2(pbrMat.clearcoatRoughness * pbrMat.clearcoatRoughness), eye.cornea).x;
  if(eye.on)
    pbrMat.Nc = eye.cornea;  // (it is smooth: the picture's bumps are the white's)
  // Skin is opaque, and the alpha of its vertices free to say how rough it is there to what its picture has: an oily nose
  if(pushConst.frameInfo.rasterPeople > 0 && isRasterSkin(material))
    pbrMat.roughness *= hit.color.a * hit.color.a;
  pbrMat.roughness = steadyRoughness(pbrMat.roughness, pbrMat.N);

  output.color.xyz = pbrMat.baseColor;
  output.color.a   = pbrMat.opacity * (1.0 - pbrMat.transmission);

  // Write ObjectID for silhouette (0 = no hit, N+1 = render node N); silhouette uses bitmask for selection
  output.selection = float4(asfloat(pushConst.renderNodeID + 1), 0, 0, 0);


  if(pushConst.frameInfo.visualization != Visualization::eRendered)
  {
    // the drawn triangle's size, from its corners in the world, for that view alone
    float triangleSize = 0.0;
    if(pushConst.frameInfo.visualization == Visualization::eTriangleSize)
    {
      const uint3  idx = getTriangleIndices(renderPrimitive, int(primitiveID));
      const float3 p0  = mul(float4(getVertexPosition(renderPrimitive, idx.x), 1.0), renderNode.objectToWorld).xyz;
      const float3 p1  = mul(float4(getVertexPosition(renderPrimitive, idx.y), 1.0), renderNode.objectToWorld).xyz;
      const float3 p2  = mul(float4(getVertexPosition(renderPrimitive, idx.z), 1.0), renderNode.objectToWorld).xyz;
      triangleSize     = sqrt(length(cross(p1 - p0, p2 - p0)));
    }
    float3              vizColor;
    VisualizationResult vizResult =
        applyVisualization(pbrMat, hit, pushConst.frameInfo.visualization, pushConst.renderPrimID, primitiveID, -1,
                           pushConst.materialID, renderNode.ownerID, triangleSize, -worldRayDirection, vizColor);
    if(vizResult == VisualizationResult::eColorOverride)
    {
      output.color.xyz = vizColor;
      output.color.a   = 1.0;
      return output;
    }
  }

  if(material.alphaMode == AlphaMode::eAlphaModeMask)
  {
    // A cutout's test, unless the prepass made it already: its depth, tested EQUAL, is the test then.
    // A transmissive cutout comes through the blend list, which the prepass doesn't draw
    if((pushConst.prepassDepth == 0 || pushConst.blendPass != int(RasterBlendPass::eRasterBlendAll)) && pbrMat.opacity < material.alphaCutoff)
      discard;
    // what it keeps is solid, whatever its opacity
    if(pushConst.blendPass == int(RasterBlendPass::eRasterBlendSheer))
      discard;
  }
  else
  {
    // A blended surface's two draws split its texels by its own opacity (RasterBlendPass)
    if(pushConst.blendPass == int(RasterBlendPass::eRasterBlendSolid) && pbrMat.opacity < RASTER_BLEND_SOLID)
      discard;
    if(pushConst.blendPass == int(RasterBlendPass::eRasterBlendSheer) && pbrMat.opacity >= RASTER_BLEND_SOLID)
      discard;
  }

#if GLTF_USE_UNLIT
  // KHR_materials_unlit: skip lighting entirely. Match Khronos pbr.frag (color = baseColor + emissive).
  if(material.unlit > 0)
  {
    float finalA = (material.alphaMode == AlphaMode::eAlphaModeBlend) ? pbrMat.opacity : 1.0;
    output.color = float4(pbrMat.baseColor + pbrMat.emissive, finalA);
    return output;
  }
#endif

  const float3 V = -worldRayDirection;

  if(pushConst.frameInfo.visualization == Visualization::eLightProbes && pushConst.giProbes != nullptr)
  {
    output.color = float4(giState(pushConst.giProbes, cameraPos, hit.pos, hit.geonrm, V), 1.0);
    return output;
  }

  // The occlusion pass's ambient occlusion and shadows. A blended surface (the prepass does not draw
  // one) traces its own where the pass has nothing; anything else takes none there: the pass covers
  // it but at the edge of a thin surface over the background, and a trace here costs ~60 ms a ray.
  RasterOcclusion occ;
  RasterBounced bounced;
  const int       cluster       = fragmentCluster(input.position.xy, hit.pos);
  const bool      haveOcclusion = rasterOcclusion(input.position.xy, hit.pos, hit.geonrm, cluster, occ, bounced)
                             || (pushConst.occlusionReady != 0 && material.alphaMode != AlphaMode::eAlphaModeBlend);

  // Hair takes none of what the pass gathered: the rays see its ribbons as solid, where real fibres pass
  // most of the light on (the path tracer's hair BSDF), so the volume went far too dark, and blotchy where
  // a texel falls on another ribbon. The surfaces under it still see the hair as an occluder.
  HairHit    hair     = hairHitZero();
  const bool isHair   = material.hairFactor > 0.0 && pushConst.frameInfo.rasterPeople > 0
                      && makeHairHit(material, hit.uv[0], hit.bitangent, hit.tangent, hit.frameSign, pbrMat.N, pbrMat.baseColor, hair);
  HairScatter scatter = {};
  float       hairOpen = 1.0;
  if(material.hairFactor > 0.0)
  {
    hairOpen        = occ.layers[0].x;  // (only how deep in the others it is)
    if(isHair && material.hairStrands > 0.0)
    {
      // Keep the cuticle direction consistent on both faces. Each follower
      // has its own reflection, with less contrast when it is subpixel.
      const float detail = smoothstep(0.01, 0.15, input.hairOwn);
      const float variation = detail * input.fibreDetail.w;
      hair.strand = normalize(hair.strand + input.fibreDetail.xyz * detail);
      hair.phiZ = normalize(cross(hair.strand, hair.phiY));
      hair.phiY = cross(hair.phiZ, hair.strand);
      // For generated fibres the opaque ribbon's vertex alpha stores rest-pose
      // exposure. Keep thin outer glints and soften reflections inside a lock.
      if(input.fibreDetail.w != 0.0)
      {
        const float open = saturate(hit.color.a);
        hairOpen *= lerp(0.65, 1.0, open);
        hair.specular = saturate(hair.specular * lerp(0.42, 1.42, open) * (1.0 + 0.44 * variation));
        hair.betaM = clamp(hair.betaM * lerp(1.04, 0.72, open) * (1.0 - 0.16 * variation), 0.08, 1.0);
      }
      // A widened ribbon covers neighbouring fibres. Light passing through a dense lock
      // travels farther in dye than on an exposed fibre. Surface reflection stays neutral.
      scatter = hairScatter(pbrMat.baseColor, hairOpen, input.hairOwn, hair, clamp(dot(V, hair.strand), -1.0, 1.0));
      const float covered = 1.0 - saturate(input.hairOwn);
      hair.sigma *= 1.0 + covered * lerp(1.0, 0.25, saturate(hairOpen));
    }
    occ.layers[0].x = 1.0;
    bounced         = rasterBouncedNone();
  }
  const RasterSkin skin = rasterSkin(material, pbrMat, hit);

  // Result
  float3 contribution = float3(0);

  // Effective IOR for transmission ray and screen-space refraction (path tracer uses ior2/ior1
  // already; we mirror that to keep raster geometry identical).
  float effectiveIor        = pbrMat.ior2 / max(pbrMat.ior1, 1e-5);
  float perceptualRoughness = sqrt(pbrMat.roughness.y);

  // Model scale (length of each objectToWorld column) is needed by the volume transmission ray
  // and by the diffuse-transmission thickness scaling. Compute once.
  float3 modelScale = float3(length(renderNode.objectToWorld[0].xyz), length(renderNode.objectToWorld[1].xyz),
                             length(renderNode.objectToWorld[2].xyz));

  // World-space thickness for KHR_materials_diffuse_transmission's volume attenuation
  // (`pbr.frag:145`). Hoisted here so it's available to the punctual evaluator regardless of
  // the env mode.
  float dttThickness = (pbrMat.thickness > 0.0) ? (pbrMat.thickness * (modelScale.x + modelScale.y + modelScale.z) / 3.0) : 0.0;

  // Pre-compute the volume transmission ray (object-space refraction direction * thickness *
  // model scale). Used by both the screen-space sample and the punctual BTDF.
  float3 transmissionRay = float3(0.0);
#if GLTF_USE_TRANSMISSION
  if(pbrMat.transmission > 0.0 && pbrMat.thickness > 0.0)
  {
    float3 refractionVector = refract(-V, normalize(pbrMat.N), 1.0 / max(effectiveIor, 1e-5));
    transmissionRay         = normalize(refractionVector) * pbrMat.thickness * modelScale;
  }
#endif

  // Screen-space transmitted radiance (KHR_materials_transmission) computed once for both
  // env-mode branches when the opaque-color framebuffer was captured this frame.
  bool   haveTransmissionSample  = false;
  float3 f_specular_transmission = float3(0.0);
#if GLTF_USE_TRANSMISSION
  if(pbrMat.transmission > 0.0 && pushConst.opaqueColorReady != 0)
  {
    float3x3 m3 = float3x3(renderNode.objectToWorld[0].xyz, renderNode.objectToWorld[1].xyz, renderNode.objectToWorld[2].xyz);
    f_specular_transmission =
        getIBLVolumeRefraction(pbrMat.N, V, perceptualRoughness, pbrMat.baseColor, hit.pos, m3, effectiveIor,
                               pbrMat.thickness, pbrMat.attenuationColor, pbrMat.attenuationDistance, pbrMat.dispersion);
    haveTransmissionSample = true;
  }
#endif

  // Indirect lighting. With probes (raster_ibl.h.slang), the light bounced about the scene and of the
  // sky what gets in; without, the whole sky's, as if outdoors.
  // Every sky type goes through the same prefiltered cubemaps: the analytic
  // skies are baked into them by EnvBaker and a loaded HDR fills them on load. This used to branch, with a hardcoded hemispherical ambient
  // plus a punctual sun standing in whenever the environment was not an HDR -- which meant raster
  // sky lighting never matched the path tracer, for any sky. There is now one path and no
  // stand-in.
  const RasterIbl ibl        = rasterIbl(hit.pos, hit.geonrm, V, bounced);
  const bool      noIndirect = hasFlag(pushConst.frameInfo.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment)
                          && pushConst.giProbes == nullptr && !ibl.gathered;
  if(noIndirect)
  {
    // No environment and no probes: no indirect lighting. Only punctual/emissive scene lights contribute.
    // Screen-space transmission is unrelated to the environment (it refracts whatever is behind
    // the surface), so transmissive materials still compose it — matching the Sky/HDR branches.
#if GLTF_USE_TRANSMISSION
    if(haveTransmissionSample)
      contribution = lerp(contribution, f_specular_transmission, pbrMat.transmission);
#endif
  }
  else
  {
    // Occlusion per lobe: the material's map times the traced occlusion, multi-bounce on the
    // diffuse lobes and specular occlusion on the glossy ones (Unreal's AOMultiBounce and
    // GetSpecularOcclusion), instead of one factor over the whole IBL.
    // (an if, not ?:, which evaluates both sides: the rays would be traced anyway)
    float traced = occ.layers[0].x;
    // (nor for what is next to nothing, as breath in the cold: its shade can't be seen)
    if(!haveOcclusion && material.hairFactor <= 0.0 && pbrMat.opacity > 0.25)
      traced = rayTracedOcclusion(hit, pbrMat.N, AO_RADIUS_SURFACE, input.position.xy, pushConst.aoRays);
    const float  ao        = pbrMat.occlusion * traced;
    // (the gathered light's rays have met what is about: only the map's finer hollows are left)
    float3 diffuseAO = aoMultiBounce(ibl.gathered ? pbrMat.occlusion : ao, pbrMat.baseColor);
    if(eye.on)
      diffuseAO = eyeShade(hit, input.position.xy);
    const float  specAO    = specularOcclusion(saturate(dot(pbrMat.N, V)), ao, pbrMat.roughness.y) * (eye.on ? eyeOpen(hit, reflect(-V, eye.cornea)) : 1.0);

    if(isHair)
      contribution += hairAbout(hair, scatter, V, ibl, hairOpen);
    else if(skin.on)
      contribution += skinAbout(pbrMat, skin, V, ibl, diffuseAO, specAO);
    else
    // Single-call Khronos split-sum evaluator (matches `pbr.frag:162-228`).
    // Handles diffuse, specular (isotropic/anisotropic), sheen, clearcoat, iridescence,
    // diffuse-transmission volume attenuation, and optional screen-space transmission mixing.
#if GLTF_USE_RETROREFLECTION
    contribution += evalRasterIBLMRM(pbrMat, V, ibl, dttThickness, f_specular_transmission, haveTransmissionSample, diffuseAO, specAO);
#else
    contribution += evalRasterIBL(pbrMat, V, ibl, dttThickness, f_specular_transmission, haveTransmissionSample, diffuseAO, specAO);
#endif

    // Keep the eye in the same coloured fill as the skin around it.
    if(eye.on)
      contribution = characterFill(contribution, float3(1.0));
    if(pushConst.frameInfo.rasterPeople > 0 && max3(pbrMat.sheenColor) > 0.0)
      contribution += clothAbout(pbrMat, V, ibl, diffuseAO);

    // KHR_materials_scatter needs no separate term here: evaluateMaterial() maps it onto the
    // diffuse-transmission / diffuse-reflection lobes for the raster pipeline (the spec's
    // thin-walled approximation of volumetric scattering), so the IBL composite above already
    // accounts for it.
  }

  // Ambient occlusion is applied to the indirect lighting only (Khronos pbr.frag), per lobe in the
  // branch above; with no indirect light, to the screen-space transmission alone.
  if(noIndirect)
    contribution *= pbrMat.occlusion;

  // Emissive under the clearcoat layer (`pbr.frag:373`).
  contribution += pbrMat.emissive * (float3(1.0) - pbrMat.clearcoat * khronosClearcoatFresnel(pbrMat, V));

  // Punctual lights — Khronos-faithful direct lighting: spec-correct KHR_lights_punctual
  // attenuation via `singleLightContribution`, then per-light layered BSDF via
  // `bsdfEvaluatePunctualKhronos` (VdotH Schlick + height-correlated Smith + Khronos composite).
  // Intensity is computed once per light at the front-surface position; only the BTDF lobe gets
  // the transmission-ray shift applied internally (intentional fix vs. `pbr.frag:316`).
  // The lights that reach the fragment's cluster (LightClusters::cmdBuild). One past the scene's when the
  // sky supplies its own sun, matching the path tracer's punctualLightCount(): makeSkySunLight()'s.
  const float3 undirected   = contribution;  // for the view of the lamps' own
  const bool   ownShadows   = eye.on && pushConst.frameInfo.rasterPeople > 1;  // (her lids' are finer than the pass's)
  if(eye.on)
    pbrMat.clearcoat = 0.0;  // the lamps' glints are eyeGlint()'s
  uint*        clusterRow   = pushConst.lightClusters + cluster * LC_STRIDE;
  const int    clusterCount = int(clusterRow[0]);
  for(int k = 0; k < clusterCount; k++)
  {
    const int i = int(clusterRow[1 + k]);
    if(i >= LC_GLOW)
    {
      // An emitter: the same surface formulas, with a lamp that stands for its box (glow_lights.h.slang)
      const GlowLight glow = pushConst.gltfScene.glowLights[i - LC_GLOW];
      if(glow.renderNodeID == uint(pushConst.renderNodeID))
        continue;
      const bool     through = pbrMat.diffuseTransmissionFactor > 0.0 || pbrMat.transmission > 0.0 || isHair;
      const float    share   = glowShare(glow, hit.pos, pushConst.frameInfo.rasterLightScale);
      if(!(share > 0.0))
        continue;
      const GlowSeen seen = glowSeen(glow, hit.pos, pbrMat.N, through);
      if(!(seen.light > 0.0))
        continue;
      const GltfLight unused = {};
      const float     lit    = lightShadow(k, i, unused, hit, hit.geonrm, input.position.xy, shadowSlope, haveOcclusion && !ownShadows, occ);
      if(eye.on)
        contribution += eyeGlint(eye, V, seen.dir, glow.radiance * (share * seen.light), eyeCoat, seen.sinAlpha)
                        * eyeGlintLit(eye, k, i, unused, hit, input.position.xy, occ, lit);
      const float3 lux = glow.radiance * (share * seen.light * lit);
      if(all(lux == 0.0))
        continue;
      const float3 toGlow = seen.dir * max(distance(glow.center, hit.pos), 1e-3);
      if(isHair)
      {
        contribution += hairLit(hair, scatter, V, seen.dir, glow.radiance * (share * seen.light), lit, input.hairOwn);
        continue;
      }
      if(skin.on)
      {
        contribution += skinLit(pbrMat, skin, V, seen.dir, lux, 1.0, 0.0, seen.sinAlpha);
        continue;
      }
#if GLTF_USE_RETROREFLECTION
      contribution += bsdfEvalPunctualKhronosMRM(pbrMat, V, toGlow, lux, transmissionRay, dttThickness, texturesHdr[HDR_SHEEN_INDEX], seen.sinAlpha);
#else
      contribution += bsdfEvaluatePunctualKhronos(pbrMat, V, toGlow, lux, transmissionRay, dttThickness, texturesHdr[HDR_SHEEN_INDEX], seen.sinAlpha);
#endif
      continue;
    }
    GltfLight light =
        (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(pushConst.frameInfo) : pushConst.gltfScene.lights[i];
    applySkySunLight(light, i, pushConst.frameInfo);  // no-op unless this is the marked sun
    if((light.litBit & renderNode.unlit) != 0u)
      continue;  // light linking: this lamp leaves the surface dark
    // singleLightContribution() drops a directional light below the normal's hemisphere. A surface
    // that lets light through is lit from behind too: hand it a normal facing the light, as the
    // path tracer does, and the BSDF's lobes decide (the reflection ones clamp N.L to 0).
    float3 cullNormal = pbrMat.N;
    if(pbrMat.diffuseTransmissionFactor > 0.0 || pbrMat.transmission > 0.0 || isHair || skin.on || eye.on)
      cullNormal = light.type == LightType::eLightTypeDirectional ? -light.direction : normalize(light.position - hit.pos);
    LightContrib contrib = singleLightContribution(light, hit.pos, cullNormal);
    contrib.intensity *= evalIesFactor(pushConst.gltfScene, light, hit.pos);  // EXT_lights_ies
    if(all(contrib.intensity == 0.0))
      continue;
    if(skin.on)
    {
      const float3 L = -contrib.incidentVector;
      float        lit, beyond;
      skinShadows(skin, k, i, light, L, hit, input.position.xy, shadowSlope, haveOcclusion, occ, lit, beyond);
      contribution += skinLit(pbrMat, skin, V, L, contrib.intensity, lit, beyond,
                              light.type == LightType::eLightTypeDirectional ? sin(0.5 * light.angularSizeOrInvRange) :
                                                                               min(light.radius / max(contrib.distance, 1e-6), 1.0));
      continue;
    }
    const float lit = isHair ? hairShadow(k, i, light, hit, input.position.xy, shadowSlope, haveOcclusion, occ) :
                               lightShadow(k, i, light, hit, hit.geonrm, input.position.xy, shadowSlope, haveOcclusion && !ownShadows, occ);
    if(eye.on)
      contribution += eyeGlint(eye, V, -contrib.incidentVector, contrib.intensity, eyeCoat,
                               light.type == LightType::eLightTypeDirectional ? sin(0.5 * light.angularSizeOrInvRange) :
                                                                                min(light.radius / max(contrib.distance, 1e-6), 1.0))
                      * eyeGlintLit(eye, k, i, light, hit, input.position.xy, occ, lit);
    if(lit <= 0.0)
      continue;
    if(isHair)
    {
      contribution += hairLit(hair, scatter, V, -contrib.incidentVector, contrib.intensity, lit, input.hairOwn);
      continue;
    }
    contrib.intensity *= lit;

    // contrib.incidentVector points from the light toward the surface (= propagation direction).
    // The evaluator wants the unnormalized surface-to-light vector (length matters for the
    // BTDF transmission-ray shift to match `pbr.frag:303`).
    // ...and the light's angular size widens its highlight (sphereLightAlpha): the sun's disc, a
    // sphere light's radius over its distance
    float3 pointToLight;
    float  lightSinAlpha;
    if(light.type == LightType::eLightTypeDirectional)
    {
      pointToLight  = -contrib.incidentVector;
      lightSinAlpha = sin(0.5 * light.angularSizeOrInvRange);
    }
    else
    {
      pointToLight  = -contrib.incidentVector * contrib.distance;
      lightSinAlpha = min(light.radius / max(contrib.distance, 1e-6), 1.0);
    }

#if GLTF_USE_RETROREFLECTION
    contribution += bsdfEvalPunctualKhronosMRM(pbrMat, V, pointToLight, contrib.intensity, transmissionRay,
                                               dttThickness, texturesHdr[HDR_SHEEN_INDEX], lightSinAlpha);
#else
    contribution += bsdfEvaluatePunctualKhronos(pbrMat, V, pointToLight, contrib.intensity, transmissionRay,
                                                dttThickness, texturesHdr[HDR_SHEEN_INDEX], lightSinAlpha);
#endif
  }

  switch(pushConst.frameInfo.visualization)
  {
    case Visualization::eLightDirect:
      output.color = float4(contribution - undirected, 1.0);
      return output;
    case Visualization::eLightBounced:
      output.color = float4(ibl.diffuse(pbrMat.N), 1.0);
      return output;
    case Visualization::eLightOcclusion:
      output.color = float4(float3(occ.layers[0].x), 1.0);
      return output;
    case Visualization::eLightHistory:
      output.color = float4(float3(bounced.colour.z / float(max(pushConst.bouncedFrames, 1))), 1.0);
      return output;
    default:
      break;
  }

  // Final alpha. Khronos pbr.frag writes a=1.0 for opaque/mask and `baseColor.a` for blend, and
  // relies on the screen-space transmission sample to make transmissive surfaces see-through.
  //
  // When the transmission framebuffer sample IS available (`haveTransmissionSample`), the
  // fragment color already contains the refracted backdrop, so alpha stays at the authored
  // opacity -- reducing it by `(1 - transmission)` would multiply SRC_ALPHA=0 and the surface
  // would vanish entirely (SRC_ALPHA blending: `0*src + 1*dst` = background kept as-is).
  //
  // When we do NOT have a sample (sky mode with no capture, or transmissive material in a
  // scene that never triggered the opaque-color pass), we fall back to alpha-based see-through
  // so the surface still lets the background show by reducing alpha by transmission.
  float finalAlpha = 1.0;
  if(material.alphaMode == AlphaMode::eAlphaModeBlend)
    finalAlpha = pbrMat.opacity;
#if GLTF_USE_TRANSMISSION
  if(pbrMat.transmission > 0.0 && !haveTransmissionSample)
    finalAlpha *= (1.0 - pbrMat.transmission);
#endif

  // Aerial perspective: the air between the eye and this fragment. The same function the path
  // tracer calls, on the same inputs, so the two paths' haze cannot drift. Unshadowed:
  // the sun lights all of the air on the way, so no light shafts form (the path tracer traces them).
  if(hasAerialPerspective(pushConst.frameInfo))
  {
    const float3 eye =
        float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
    contribution = applyAerialPerspective(contribution, hit.pos, eye, pushConst.frameInfo, g_atmosphere, g_transmittance,
                                          g_scattering, g_singleMie, g_irradiance);
  }

  output.color = float4(contribution, finalAlpha);


  return output;
}

//------------------------------------------------------------------------------
// Depth prepass (Rasterizer::renderPrepass): the opaque and cutout surfaces' final depth, cutouts
// tested here once, so the main pass draws them with EQUAL and no depth write: the GPU's early depth
// test rejects every hidden fragment (a hair's ribbons are dozens deep) before it shades. And the
// G-buffer the occlusion pass traces from: the world position and the geometric normal turned
// toward the eye, with whether the surface may let light through (what evaluateMaterial() makes diffuse
// transmission of); and where the surface was a frame before, in pixels from here, and how deep.
struct PrepassOutput
{
  uint4  surface : SV_TARGET0;
  float4 motion : SV_TARGET1;
};

[shader("fragment")]
PrepassOutput fragmentPrepassMain(VertexOutput input, uint primitiveID: SV_PrimitiveID BARYCENTRICS_INPUT)
{
  // Derivatives first, where control flow is uniform: within a triangle they lie in its plane
  const float3      n0       = cross(ddx(input.worldPos), ddy(input.worldPos));
  GltfShadeMaterial material = pushConst.gltfScene->materials[pushConst.materialID];
  if(hairLeftOut(input.hairOwn, input.position.xy, primitiveID))
    discard;
  // Blended and transmitting surfaces are the blend pass's (a cornea is in both an opaque bucket
  // and that one): their depth here would hide the iris behind them from the main pass's EQUAL test
  if(material.alphaMode == AlphaMode::eAlphaModeBlend || material.transmissionFactor > 0.0)
    discard;
  if(material.alphaMode == AlphaMode::eAlphaModeMask)
  {
    // the main pass's own evaluation of the cutout (fragmentMain), from the same mips
    g_rasterMipBias = pushConst.frameInfo.rasterMipBias;
    GltfRenderNode      renderNode      = pushConst.gltfScene->renderNodes[pushConst.renderNodeID];
    GltfRenderPrimitive renderPrimitive = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
    const float3        cameraPos =
        float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
    HitState hit = getHitState(renderPrimitive, BARYCENTRICS(), renderNode.worldToObject, renderNode.objectToWorld,
                               primitiveID, normalize(input.worldPos - cameraPos));
    MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, 0.0f);
    mesh.baseColorVertexMul = hit.color;
    mesh.masks              = hit.masks;
    PbrMaterial pbrMat      = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);
    if(pbrMat.opacity < material.alphaCutoff)
      discard;
  }
  const float3 eye = float3(pushConst.frameInfo.viewInv[3].x, pushConst.frameInfo.viewInv[3].y, pushConst.frameInfo.viewInv[3].z);
  float3       n   = dot(n0, n0) > 1e-30 ? normalize(n0) : normalize(eye - input.worldPos);
  if(dot(n, eye - input.worldPos) < 0.0)
    n = -n;
  PrepassOutput output;
  const bool through = material.diffuseTransmissionFactor > 0.0 || (material.scatterStrengthFactor > 0.0 && !isRasterSkin(material)) || material.hairFactor > 0.0;
  const bool skin    = pushConst.frameInfo.rasterPeople > 1 && isRasterSkin(material);
  const bool strand  = material.hairFactor > 0.0 && material.hairStrands > 0.0;
  const uint flags   = (through ? RASTER_GBUFFER_THROUGH : 0u) | (skin ? RASTER_GBUFFER_SKIN : 0u)
                       | (strand ? RASTER_GBUFFER_STRAND : 0u);
  output.surface     = uint4(asuint(input.worldPos), packOctNormal(n) | flags);
#ifdef HAS_DLSS_MOTION
  const float4 is_ = input.currClipUnjit;
  const float4 was = input.prevClipUnjit;
#else
  // (what moves by itself is taken as still)
  const float4 is_ = mul(float4(input.worldPos, 1.0), pushConst.frameInfo.viewProjMatrix);
  const float4 was = mul(float4(input.worldPos, 1.0), pushConst.frameInfo.prevMVP);
#endif
  output.motion = float4((was.xy / was.w - is_.xy / is_.w) * 0.5 * pushConst.frameInfo.imageSize, was.w,
                         material.hairFactor > 0.0 ? 1.0 : 0.0);  // (whether it is hair: HairBlur's mask)
  return output;
}

[shader("fragment")]
PixelOutput fragmentMain(VertexOutput input, uint primitiveID: SV_PrimitiveID BARYCENTRICS_INPUT)
{
  return shadePixel(input, primitiveID, BARYCENTRICS(), false, float4(1));
}

#ifndef USE_SOFTWARE_VULKAN
#include "curve_visibility.h.slang"
#include "groom.h.slang"

[shader("fragment")]
PixelOutput fragmentCurveColor(float4 position: SV_Position, out float depth: SV_Depth)
{
  const CurvePixel hit = curvePixel(position, false);
  depth = hit.depth;
  PixelOutput color = shadePixel(hit.v, hit.triangle, hit.bary, true, hit.tint);
  color.color.a = hit.coverage;
  return color;
}

[shader("fragment")]
PrepassOutput fragmentCurveDepth(float4 position: SV_Position, out float depth: SV_Depth)
{
  const CurvePixel hit = curvePixel(position, true);
  depth = hit.depth;
  const float3 eye = pushConst.frameInfo.viewInv[3].xyz;
  PrepassOutput output;
  output.surface = uint4(asuint(hit.v.worldPos), packOctNormal(normalize(eye - hit.v.worldPos))
                         | RASTER_GBUFFER_THROUGH | RASTER_GBUFFER_STRAND);
#ifdef HAS_DLSS_MOTION
  const float4 now = hit.v.currClipUnjit;
  const float4 was = hit.v.prevClipUnjit;
#else
  const float4 now = mul(float4(hit.v.worldPos, 1), pushConst.frameInfo.viewProjMatrix);
  const float4 was = mul(float4(hit.v.worldPos, 1), pushConst.frameInfo.prevMVP);
#endif
  output.motion = float4((was.xy / was.w - now.xy / now.w) * 0.5 * pushConst.frameInfo.imageSize, was.w, 1);
  return output;
}
#endif

//------------------------------------------------------------------------------
// Wireframe Shader
// Return a constant color for wireframe rendering. Selection/motion are zero - the
// wireframe pass is a visual debug overlay and doesn't participate in DLAA.
[shader("fragment")]
PixelOutput fragmentWireframeMain(VertexOutput input)
{
  PixelOutput output;
  output.color     = float4(0.4, 0.01, 0.01, 1);
  output.selection = float4(0.0);
#ifdef HAS_DLSS_MOTION
  output.motion = float2(0.0);
#endif
  return output;
}

//------------------------------------------------------------------------------
// Sun shadow map (Rasterizer::renderShadowMap): depth along the shadow light.
//------------------------------------------------------------------------------
struct ShadowVertexOutput
{
  float4 position : SV_Position;
#ifdef RASTER_BARYCENTRICS_FROM_POSITION
  float3 worldPos;
#endif
};

[shader("vertex")]
ShadowVertexOutput vertexShadowMain(VertexInput input)
{
  GltfRenderNode     renderNode = pushConst.gltfScene.renderNodes[pushConst.renderNodeID];
  const float3       pos        = mul(float4(input.position, 1.0), renderNode.objectToWorld).xyz;
  ShadowVertexOutput output;
  output.position = mul(float4(pos, 1.0), pushConst.frameInfo.shadowViewProj);
#ifdef RASTER_BARYCENTRICS_FROM_POSITION
  output.worldPos = pos;
#endif
  return output;
}

// Opaque surfaces only write depth. A mask material is cut at its cutoff, as it is drawn; a blended
// one is hashed against its opacity, so hair cards and lashes cast the cutout shadow their texture
// says, and a nearly clear surface (an eye's moisture layer) casts almost none. So is what transmits,
// which lowers as opaque (a cornea, glass): by what it lets through, as a traced shadow ray takes it.
[shader("fragment")]
void fragmentShadowMain(ShadowVertexOutput input, uint primitiveID: SV_PrimitiveID BARYCENTRICS_INPUT)
{
  GltfShadeMaterial material = pushConst.gltfScene->materials[pushConst.materialID];
  const bool opaque = material.alphaMode == AlphaMode::eAlphaModeOpaque;
  if(opaque && material.transmissionFactor == 0.0)
    return;

  GltfRenderNode      renderNode      = pushConst.gltfScene->renderNodes[pushConst.renderNodeID];
  GltfRenderPrimitive renderPrimitive = pushConst.gltfScene->renderPrimitives[pushConst.renderPrimID];
  const float3        rayDir          = normalize(float3(0.0, -1.0, 0.0));
  HitState hit = getHitState(renderPrimitive, BARYCENTRICS(), renderNode.worldToObject, renderNode.objectToWorld, primitiveID, rayDir);

  MeshState mesh          = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, false, 0.0f);
  mesh.baseColorVertexMul = hit.color;
  mesh.masks              = hit.masks;
  PbrMaterial pbrMat      = evaluateMaterial(material, mesh, allImages, allSamplers, pushConst.gltfScene->textureInfos);

  if(material.alphaMode == AlphaMode::eAlphaModeMask)
  {
    if(pbrMat.opacity < material.alphaCutoff)
      discard;
    return;
  }
  const float coverage = (opaque ? 1.0 : pbrMat.opacity) * (1.0 - pbrMat.transmission);
  if(coverage <= interleavedGradientNoise(input.position.xy))
    discard;
}

//------------------------------------------------------------------------------
// Ground (Rasterizer::renderGround): the infinite plane, as one fullscreen triangle.
//------------------------------------------------------------------------------
struct GroundVertexOutput
{
  float4 position : SV_Position;
};

[shader("vertex")]
GroundVertexOutput vertexGroundMain(uint vertexId: SV_VertexID)
{
  const float2       uv = float2(float((vertexId << 1) & 2), float(vertexId & 2));
  GroundVertexOutput output;
  output.position = float4(uv * 2.0 - 1.0, 0.5, 1.0);
  return output;
}

// A world-space point on the pixel's camera ray at NDC depth `z`.
float3 unprojectPixel(float2 ndc, float z)
{
  float4 v = mul(float4(ndc, z, 1.0), pushConst.frameInfo.projInv);
  v /= v.w;
  return mul(float4(v.xyz, 1.0), pushConst.frameInfo.viewInv).xyz;
}

#ifdef HAS_DLSS_MOTION
// The same triangle at the far end of the depth, where nothing has been drawn
[shader("vertex")]
GroundVertexOutput vertexFarMain(uint vertexId: SV_VertexID)
{
  const float2       uv = float2(float((vertexId << 1) & 2), float(vertexId & 2));
  GroundVertexOutput output;
  output.position = float4(uv * 2.0 - 1.0, 1.0, 1.0);
  return output;
}

struct FarOutput
{
  float2 motion : SV_TARGET2;
};

// The motion of what is endlessly far, the sky or the dark in its place: the eye's turning. Without it DLSS
// takes the backdrop for standing still on the screen, and what moves before it leaves its picture there.
[shader("fragment")]
FarOutput fragmentFarMain(GroundVertexOutput input)
{
  SceneFrameInfo* fi  = pushConst.frameInfo;
  const float2    ndc = (input.position.xy / fi.imageSize) * 2.0 - 1.0 + fi.jitter * (2.0 / fi.imageSize);
  const float4    dir = float4(normalize(unprojectPixel(ndc, 0.75) - unprojectPixel(ndc, 0.25)), 0.0);
  const float4    now = mul(dir, fi.viewProjMatrix);
  const float4    was = mul(dir, fi.prevMVP);
  FarOutput       output;
  // (behind the eye a frame ago, or no perspective: none to tell)
  output.motion = now.w * was.w > 1.0e-8 ? calculateMotionVector(now, was, fi.imageSize) : float2(0.0);
  return output;
}
#endif

struct GroundOutput
{
  float4 color : SV_TARGET0;
  float4 selection : SV_TARGET1;
#ifdef HAS_DLSS_MOTION
  float2 motion : SV_TARGET2;
#endif
  float depth : SV_Depth;
};

// Intersect the pixel's ray with the plane and draw it there, with its own depth, so the scene
// occludes it and it occludes what is under it. A floor is lit as the path tracer lights its plane
// -- image-based light plus the punctual lights, the shadow light through the shadow map -- and
// fades out at the edge of its disk; a shadow catcher draws nothing but the darkening it catches.
[shader("fragment")]
GroundOutput fragmentGroundMain(GroundVertexOutput input)
{
  SceneFrameInfo* fi = pushConst.frameInfo;
  GroundOutput    output;
  output.selection = float4(0.0);

  // The scene is drawn jittered (see vertexMain); the ray is the unjittered pixel's.
  const float2 ndc = (input.position.xy / fi.imageSize) * 2.0 - 1.0 + fi.jitter * (2.0 / fi.imageSize);

  // Two points on the ray, at depths every projection here maps to finite points, then the ray
  // through them oriented away from the camera and started at the eye's plane.
  const float3 a       = unprojectPixel(ndc, 0.25);
  const float3 b       = unprojectPixel(ndc, 0.75);
  const float3 eye     = float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z);
  const float3 forward = normalize(mul(float4(0.0, 0.0, -1.0, 0.0), fi.viewInv).xyz);
  float3       dir     = normalize(b - a);
  if(dot(dir, forward) < 0.0)
    dir = -dir;
  const float3 origin = a - dir * dot(a - eye, dir);

  const float planeY = fi.infinitePlaneDistance;
  if(origin.y <= planeY || dir.y >= -1e-6)
    discard;  // below the plane, or looking at or above the horizon
  const float  t = (planeY - origin.y) / dir.y;
  const float3 P = origin + dir * t;

  const float fade = groundFadeWeight(P, fi);
  if(fade <= 0.0)
    discard;

  const float4 clip = mul(float4(P, 1.0), fi.viewProjMatrix);
  output.depth      = clip.z / clip.w;
#ifdef HAS_DLSS_MOTION
  output.motion = calculateMotionVector(clip, mul(float4(P, 1.0), fi.prevMVP), fi.imageSize);
#endif

  const float3 up = float3(0.0, 1.0, 0.0);
  const float3 V  = -dir;

  const int lightCount = pushConst.gltfScene.numLights + (fi.rendererSunLight != 0 ? 1 : 0);

  // The occlusion pass traced the floor wherever no surface covers it. This pass runs at every
  // pixel under the horizon (its depth is its own), so where the pass has no floor texel the floor
  // is behind the figure, out of sight: it takes no occlusion and traces nothing.
  RasterOcclusion occ;
  RasterBounced bounced;
  const int       cluster       = fragmentCluster(input.position.xy, P);
  const bool      haveOcclusion = rasterOcclusion(input.position.xy, P, up, cluster, occ, bounced) || pushConst.occlusionReady != 0;

  if(hasFlag(fi.flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher))
  {
    float shadow = 1.0;
    const int i  = fi.shadowLightIndex;
    if(i >= 0 && i < lightCount)
    {
      GltfLight light = (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(fi) : pushConst.gltfScene.lights[i];
      applySkySunLight(light, i, fi);
      if(dot(up, -light.direction) > 0.0 && any(light.color * light.intensity > 0.0))
        shadow = sunShadow(P, up, -light.direction, light.angularSizeOrInvRange, input.position.xy);
    }
    const float alpha = fade * groundCatcherStrength(fi) * (1.0 - shadow);
    if(alpha <= 1.0 / 512.0)
      discard;
    output.color = float4(0.0, 0.0, 0.0, alpha);
    return output;
  }

  PbrMaterial mat = defaultPbrMaterial(fi.infinitePlaneBaseColor, fi.infinitePlaneMetallic, fi.infinitePlaneRoughness, up, up);

  float3          contribution = float3(0.0);
  const RasterIbl ibl          = rasterIbl(P, up, V, bounced);
  if(!hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment) || pushConst.giProbes != nullptr || ibl.gathered)
  {
    // the figure's contact shadow: the floor's environment light occluded within a metre
    HitState floorHit;
    floorHit.pos            = P;
    floorHit.nrm            = up;
    floorHit.geonrm         = up;
    floorHit.shadowPos      = P;
    floorHit.offsetDistance = 1e-6 * max(1.0, max(abs(P.x), max(abs(P.y), abs(P.z))));
    float ao = occ.layers[0].x;
    if(!haveOcclusion)
      ao = rayTracedOcclusion(floorHit, up, AO_RADIUS_FLOOR, input.position.xy, pushConst.aoRays);
    contribution += evalRasterIBL(mat, V, ibl, 0.0, float3(0.0), false, ibl.gathered ? float3(1.0) : aoMultiBounce(ao, mat.baseColor),
                                  specularOcclusion(saturate(dot(up, V)), ao, mat.roughness.y));
  }

  // the floor as a hit for the traced shadows: flat, its rounding bound a float's at that distance
  HitState groundHit;
  groundHit.pos            = P;
  groundHit.nrm            = up;
  groundHit.geonrm         = up;
  groundHit.shadowPos      = P;
  groundHit.offsetDistance = 1e-6 * max(1.0, max(abs(P.x), max(abs(P.y), abs(P.z))));
  uint*     clusterRow   = pushConst.lightClusters + cluster * LC_STRIDE;
  const int clusterCount = int(clusterRow[0]);
  for(int k = 0; k < clusterCount; k++)
  {
    const int i = int(clusterRow[1 + k]);
    if(i >= LC_GLOW)
    {
      const GlowLight glow = pushConst.gltfScene.glowLights[i - LC_GLOW];
      const float     share = glowShare(glow, P, fi.rasterLightScale);
      if(!(share > 0.0))
        continue;
      const GlowSeen seen = glowSeen(glow, P, up, false);
      if(!(seen.light > 0.0))
        continue;
      const GltfLight unused = {};
      const float3    lux    = glow.radiance * (share * seen.light * lightShadow(k, i, unused, groundHit, up, input.position.xy, float2(0.0), haveOcclusion, occ));
      contribution += bsdfEvaluatePunctualKhronos(mat, V, seen.dir * max(distance(glow.center, P), 1e-3), lux, float3(0.0), 0.0,
                                                  texturesHdr[HDR_SHEEN_INDEX], seen.sinAlpha);
      continue;
    }
    GltfLight light = (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(fi) : pushConst.gltfScene.lights[i];
    applySkySunLight(light, i, fi);
    LightContrib contrib = singleLightContribution(light, P, up);
    contrib.intensity *= evalIesFactor(pushConst.gltfScene, light, P);
    if(all(contrib.intensity == 0.0))
      continue;
    contrib.intensity *= lightShadow(k, i, light, groundHit, up, input.position.xy, float2(0.0), haveOcclusion, occ);
    if(all(contrib.intensity == 0.0))
      continue;
    const float3 pointToLight =
        (light.type == LightType::eLightTypeDirectional) ? -contrib.incidentVector : -contrib.incidentVector * contrib.distance;
    contribution += bsdfEvaluatePunctualKhronos(mat, V, pointToLight, contrib.intensity, float3(0.0), 0.0, texturesHdr[HDR_SHEEN_INDEX]);
  }

  if(hasAerialPerspective(fi))
    contribution = applyAerialPerspective(contribution, P, eye, fi, g_atmosphere, g_transmittance,
                                          g_scattering, g_singleMie, g_irradiance);

  output.color = float4(contribution, fade);
  return output;
}
