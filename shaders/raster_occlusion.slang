/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// The real-time view's traced light, once per half-resolution texel (Rasterizer::traceOcclusion): the
// shadows of the lights the shadow map does not cover (the ones that reach the texel's cluster:
// light_clusters.h.slang), the light bounced off the surfaces about, and the ambient occlusion.
//
// Traced in the raster's fragment shader they cost about 60 ms per ray at 4K: every overdrawn
// fragment traced, and the uber-shader hid the rays' latency poorly. Here a depth prepass has
// already found each pixel's visible surface (the G-buffer), and a lean shader traces from it.
//
//  - traceMain sends a few rays a texel, others every frame.
//  - accumulateMain adds them to what the same surface had in the frames before, which it finds by the
//    prepass's motion; and lets go of what no longer holds: a shadow that has moved on, a lamp gone out.
//  - filterMain, twice, takes the mean over the texels of the same surface, wide where a texel has added up
//    little, and not across an edge its shadows have.
//
// The raster's fragments read the result with an upsample that keeps to their surface (rasterOcclusion).

#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
#include "gltf_material_eval.h.slang"
#include "shaderio.h"
#include "nvshaders/functions.h.slang"
#include "nvshaders/random.h.slang"
#include "nvshaders/light_contrib.h.slang"
#include "nvshaders/ray_utils.h.slang"  // pointOffset, for get_hit.h.slang
#include "nvshaders/pbr_ibl_eval.h.slang"
#include "sky_background.h.slang"  // makeSkySunLight, applySkySunLight
#include "ground.h.slang"
#include "common.h.slang"
#include "gltf_light_ies.h.slang"
#include "light_pick.h.slang"  // for light_tree.h.slang
#include "light_tree.h.slang"

// clang-format off
[[vk::push_constant]]                                            ConstantBuffer<RasterOcclusionPushConstant> pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]                     Texture2D                       allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]                     SamplerState                    allSamplers[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]                 SamplerCube                     texturesCube[];
[[vk::binding(RasterOcclusionBindings::eRasterOccTlas, 1)]]      RaytracingAccelerationStructure g_tlas;
[[vk::binding(RasterOcclusionBindings::eRasterOccGbuffer, 1)]]   RWTexture2D<uint4>              g_gbuffer;
[[vk::binding(RasterOcclusionBindings::eRasterOccMotion, 1)]]    RWTexture2D<float4>             g_motion;
[[vk::binding(RasterOcclusionBindings::eRasterOccHistory, 1)]]   RWTexture2DArray<float4>        g_history;
[[vk::binding(RasterOcclusionBindings::eRasterOccOldNormal, 1)]] RWTexture2D<uint>               g_oldNormal;
[[vk::binding(RasterOcclusionBindings::eRasterOccSum, 1)]]       RWTexture2DArray<float4>        g_sum;
[[vk::binding(RasterOcclusionBindings::eRasterOccNormal, 1)]]    RWTexture2D<uint>               g_normal;
[[vk::binding(RasterOcclusionBindings::eRasterOccFrom, 1)]]      RWTexture2DArray<float4>        g_from;
[[vk::binding(RasterOcclusionBindings::eRasterOccTo, 1)]]        RWTexture2DArray<float4>        g_to;
// clang-format on

#include "surface_opacity.h.slang"
#include "raster_rays.h.slang"
#include "gi_rays.h.slang"

// A world-space point on the pixel's camera ray at NDC depth `z` (fragmentGroundMain's)
float3 unprojectPixel(float2 ndc, float z)
{
  float4 v = mul(float4(ndc, z, 1.0), pushConst.frameInfo.projInv);
  v /= v.w;
  return mul(float4(v.xyz, 1.0), pushConst.frameInfo.viewInv).xyz;
}

// Where pixel `pixel`'s ray meets the floor, as the ground pass draws it; false where it draws none
bool groundPoint(float2 pixel, out float3 P)
{
  SceneFrameInfo* fi  = pushConst.frameInfo;
  const float2    ndc = ((pixel + 0.5) / fi.imageSize) * 2.0 - 1.0 + fi.jitter * (2.0 / fi.imageSize);
  const float3    a   = unprojectPixel(ndc, 0.25);
  const float3    b   = unprojectPixel(ndc, 0.75);
  const float3    eye = float3(fi.viewInv[3].x, fi.viewInv[3].y, fi.viewInv[3].z);
  const float3    fwd = normalize(mul(float4(0.0, 0.0, -1.0, 0.0), fi.viewInv).xyz);
  float3          dir = normalize(b - a);
  if(dot(dir, fwd) < 0.0)
    dir = -dir;
  const float3 origin = a - dir * dot(a - eye, dir);
  P                   = origin;
  const float planeY  = fi.infinitePlaneDistance;
  if(origin.y <= planeY || dir.y >= -1e-6)
    return false;
  P = origin + dir * ((planeY - origin.y) / dir.y);
  return groundFadeWeight(P, fi) > 0.0;
}

// What a texel stands for: the surface at the top-left pixel of its 2x2 block
struct TexelSurface
{
  float2 pixel;
  float3 P;
  float3 N;
  bool   floor_;   // the infinite plane, which the prepass does not draw
  bool   through;  // it may be lit from behind
  bool   skin;
};

// False where the texel has none
bool texelSurface(int2 texel, out TexelSurface s)
{
  const uint2 pixel = min(uint2(texel) * 2u, uint2(pushConst.frameInfo.imageSize) - 1u);
  const uint4 g     = g_gbuffer[pixel];
  s.pixel           = float2(pixel);
  s.P               = asfloat(g.xyz);
  s.N               = float3(0.0, 1.0, 0.0);
  s.floor_          = g.w == RASTER_GBUFFER_EMPTY;
  s.skin            = !s.floor_ && (g.w & RASTER_GBUFFER_SKIN) != 0;
  s.through         = !s.floor_ && (g.w & RASTER_GBUFFER_THROUGH) != 0;
  if(s.floor_)
    return pushConst.groundOn != 0 && groundPoint(s.pixel, s.P);
  s.N = unpackOctNormal(g.w);
  return true;
}

bool outside(uint3 tid)
{
  uint3 size;
  g_to.GetDimensions(size.x, size.y, size.z);
  return tid.x >= size.x || tid.y >= size.y;
}

RasterOcclusion texelOf(RWTexture2DArray<float4> image, int2 q)
{
  RasterOcclusion o;
  for(int i = 0; i < RASTER_SHADOW_LAYERS; i++)
    o.layers[i] = image[uint3(q, i)];
  return o;
}

RasterBounced bouncedOf(RWTexture2DArray<float4> image, int2 q)
{
  return {image[uint3(q, RASTER_LAYER_LIGHT)], image[uint3(q, RASTER_LAYER_COLOUR)]};
}

void setTexel(RWTexture2DArray<float4> image, int2 q, RasterOcclusion o, RasterBounced b)
{
  for(int i = 0; i < RASTER_SHADOW_LAYERS; i++)
    image[uint3(q, i)] = o.layers[i];
  image[uint3(q, RASTER_LAYER_LIGHT)]  = b.light;
  image[uint3(q, RASTER_LAYER_COLOUR)] = b.colour;
}

RasterOcclusion noSurface()
{
  RasterOcclusion o = rasterOcclusionNone();
  o.layers[0].y     = 0.0;
  return o;
}

// Light as a texel keeps it
float3 storedLight(float3 light)
{
  return giFinite(light) ? toYCoCg(light * pushConst.frameInfo.rasterLightScale) : float3(0.0);
}

// The most a texel keeps of it: a half float holds little more
static const float MOST_LIGHT = 6.0e4;

// A texel's bounced light, no more than that in it
RasterBounced boundLight(float4 light, float4 colour)
{
  const float most = light.x > MOST_LIGHT ? MOST_LIGHT / light.x : 1.0;
  return {light * most, float4(colour.xy * most, colour.z, min(colour.w, MOST_LIGHT))};
}

// The bounced light the probes have for a texel (gi_probes.h.slang), as the texel keeps its own; false
// where they have none
bool probeLight(TexelSurface s, out RasterBounced b)
{
  b = rasterBouncedNone();
  if(pushConst.probes == nullptr)
    return false;
  const GiAround about = giAround(pushConst.probes, pushConst.eye, s.P, s.N, normalize(pushConst.eye - s.P));
  if(!(about.light.weight > 1.0e-3) || about.outside > 0.5)
    return false;
  const float3 c = storedLight(giIrradiance(about.light, s.N));
  b              = {float4(c.x, s.N * (c.x * 2.0 / 3.0)), float4(c.yz, 0.0, c.x)};
  return true;
}

// The most a ray brings back, against what the probes have there: a rare bright one would be a speck for
// as long as the texel remembers it
static const float GI_BRIGHTEST = 64.0;

// The shadow rays see only the sparse proxy ribbons. Follow the lamp direction
// across the visible strands as well for soft contact with the skin. Test each
// sample in metres so hair far in front of the receiver cannot shadow it.
float strandContact(TexelSurface s, float3 L, float distanceToLight)
{
  SceneFrameInfo* fi = pushConst.frameInfo;
  if(!s.skin || dot(s.N, L) <= 0.0)
    return 1.0;
  const float4 start = mul(float4(s.P, 1.0), fi.viewProjMatrix);
  const float near = 1.0 - smoothstep(1.8, 3.2, start.w);
  if(near <= 0.0)
    return 1.0;
  const float4 step = mul(float4(L, 0.0), fi.viewProjMatrix);
  const float offset = rasterNoise(s.pixel, 19).x;
  float cover = 0.0;
  for(int j = 0; j < 7; ++j)
  {
    const float t = (float(j) + offset) * 0.018;
    const float4 p = start + step * t;
    if(p.w <= 0.0 || t >= distanceToLight)
      break;
    const float2 at = (p.xy / p.w * 0.5 + 0.5) * fi.imageSize - fi.jitter;
    if(any(at < 0.0) || any(at >= fi.imageSize))
      break;
    const uint4 sample = g_gbuffer[uint2(at)];
    if(sample.w == RASTER_GBUFFER_EMPTY || (sample.w & RASTER_GBUFFER_STRAND) == 0)
      continue;
    const float3 delta = asfloat(sample.xyz) - s.P;
    const float along = dot(delta, L);
    if(along <= 0.0 || along >= distanceToLight)
      continue;
    const float gap = length(delta - L * along);
    const float width = 0.022 + 0.32 * t;
    cover = max(cover, (1.0 - smoothstep(0.005, width, gap)) * (1.0 - smoothstep(0.065, 0.135, along)));
  }
  return 1.0 - 0.88 * near * cover;
}

[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void traceMain(uint3 tid: SV_DispatchThreadID)
{
  if(outside(tid))
    return;
  TexelSurface s;
  if(!texelSurface(int2(tid.xy), s))
  {
    setTexel(g_to, int2(tid.xy), noSurface(), rasterBouncedNone());
    return;
  }
  const float3 P  = s.P;
  const float3 N  = s.N;
  const float2 fp = s.pixel;

  // The surface as a hit: flat at the pixel, its rounding bound a float's at that distance, and
  // stepped off it no less than the raster's interpolated position can be off the BLAS's triangle
  HitState hit;
  hit.pos            = P;
  hit.nrm            = N;
  hit.geonrm         = N;
  hit.shadowPos      = P;
  hit.offsetDistance = max(2e-6 * max(1.0, max(abs(P.x), max(abs(P.y), abs(P.z)))), 2e-5);

  RasterOcclusion o             = noSurface();
  RasterBounced   bounced       = rasterBouncedNone();
  o.layers[0].x                 = 1.0;
  o.layers[0].y                 = occlusionDepth(P);
  const float radius            = s.floor_ ? AO_RADIUS_FLOOR : AO_RADIUS_SURFACE;
  if(pushConst.giRays > 0)
  {
    // The light bounced about, and how open the surface is by the same rays
    uint            seed  = xxhash32(uint3(uint2(fp), uint(pushConst.frameInfo.rasterFrame)));
    const float     off   = max(2.0 * hit.offsetDistance, 1e-5);
    const float2    noise = rasterNoise(fp, 0);
    RasterBounced   known;
    const float     most  = probeLight(s, known) ? GI_BRIGHTEST * known.light.x : 0.0;
    float3          t, b;
    orthonormalBasis(N, t, b);
    float3 sum  = float3(0.0);
    float3 from = float3(0.0);
    float  open = 0.0;
    for(int i = 0; i < pushConst.giRays; i++)
    {
      const float2 d   = diskPoint(i, pushConst.giRays, noise);
      const float3 dir = normalize(d.x * t + d.y * b + sqrt(saturate(1.0 - dot(d, d))) * N);
      const float4 r   = giTrace(P + N * off, dir, 0.4, true, seed);
      float3       c   = storedLight(r.xyz);
      if(most > 0.0 && c.x > most)
        c *= most / c.x;
      sum += c;
      from += c.x * dir;
      open += smoothstep(0.0, radius, abs(r.w));
    }
    sum /= float(pushConst.giRays);
    from /= float(pushConst.giRays);
    // ... and what they leave out: the emitters, or what of them the frame's lights do not have, and the
    // lamps' bright spots
    GiSample glow;
    if(pushConst.frameInfo.rasterGlow == 0)
      glow = giGlowLight(P, N, off, seed);
    else
    {
      glow = giGlowRest(P + N * off, 0.0, seed);
      glow.light *= saturate(dot(N, glow.dir)) * M_1_PI;
    }
    GiSample       spot;
    spot.light = giSpotLight(giLampSpot(P, N, seed), P + N * off, 0.0, spot.dir);
    spot.light *= saturate(dot(N, spot.dir)) * M_1_PI;
    const GiSample picked[2] = {glow, spot};
    for(int i = 0; i < 2; i++)
    {
      const float3 c = storedLight(picked[i].light);
      sum += c;
      from += c.x * picked[i].dir;
    }
    o.layers[0].x = open / float(pushConst.giRays);
    bounced       = boundLight(float4(sum.x, from), float4(sum.yz, 1.0, sum.x));
  }
  else
    o.layers[0].x = rayTracedOcclusion(hit, N, radius, fp, pushConst.aoRays);

  if(pushConst.shadowRays > 0)
  {
    SceneFrameInfo* fi    = pushConst.frameInfo;
    uint*           row   = pushConst.lightClusters + occlusionCluster(int2(tid.xy), o.layers[0].y) * LC_STRIDE;
    const int       count = int(row[0]);

    // The lights past the slots share one shadow: the part of their light together that arrives. A
    // ray each to `REST_RAYS` of them, picked by what each would bring here (a reservoir a ray, each
    // reusing the one random number it began with), so its cost is the same for ten lamps or fifty.
    static const int REST_RAYS = 4;
    float            restSum   = 0.0;
    int              restPick[REST_RAYS];
    float            restU[REST_RAYS];
    for(int r = 0; r < REST_RAYS; r++)
    {
      restPick[r] = -1;
      restU[r]    = (float(r) + rasterNoise(fp, 1).x) / float(REST_RAYS);
    }

    for(int k = 0; k < count; k++)
    {
      const int i = int(row[1 + k]);
      float3    toLight;
      float3    intensity;
      if(i >= LC_GLOW)
      {
        const GlowLight glow = pushConst.gltfScene.glowLights[i - LC_GLOW];
        const float     share = glowShare(glow, P, fi.rasterLightScale);
        if(!(share > 0.0))
          continue;
        const GlowSeen seen = glowSeen(glow, P, N, s.through);
        if(!(seen.light > 0.0))
        {
          if(k < LC_SHADOW_SLOTS)
            setRasterOcclusionShadow(o, k, 0.0);
          continue;
        }
        toLight   = seen.dir;
        intensity = glow.radiance * (share * seen.light);
        if(k < LC_SHADOW_SLOTS)
        {
          float lit = rayTracedGlowShadow(i & 255, glow, hit, N, fp, pushConst.shadowRays);
          if(s.skin && lit > 0.0)
            lit *= strandContact(s, toLight, length(glow.center - P));
          setRasterOcclusionShadow(o, k, lit);
          continue;
        }
      }
      else
      {
        GltfLight light = (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(fi) : pushConst.gltfScene.lights[i];
        applySkySunLight(light, i, fi);
        if(i == fi.shadowLightIndex && light.type == LightType::eLightTypeDirectional)
          continue;  // the shadow map's
        // out of the light's reach (range, cone, no intensity): nothing to shadow
        toLight   = light.type == LightType::eLightTypeDirectional ? -light.direction : normalize(light.position - P);
        intensity = singleLightContribution(light, P, toLight).intensity;
        if(all(intensity == 0.0))
          continue;
        // all of it behind a surface that lets none through: in its own shadow, which takes no ray to know
        const float behind = light.type == LightType::eLightTypeDirectional ?
                                 dot(N, toLight) + sin(0.5 * light.angularSizeOrInvRange) :
                                 dot(N, light.position - P) + light.radius;
        if(!s.through && behind <= 0.0)
        {
          if(k < LC_SHADOW_SLOTS)
            setRasterOcclusionShadow(o, k, 0.0);
          continue;
        }
        if(k < LC_SHADOW_SLOTS)
        {
          float lit = rayTracedShadow(i, light, hit, N, fp, pushConst.shadowRays);
          if(s.skin && lit > 0.0)
            lit *= strandContact(s, toLight, light.type == LightType::eLightTypeDirectional ? 1e30 : length(light.position - P));
          setRasterOcclusionShadow(o, k, lit);
          continue;
        }
        intensity *= evalIesFactor(pushConst.gltfScene, light, P);
      }
      // what it would bring: a surface facing away keeps a little, for one that lets light through
      const float w = max(intensity.x, max(intensity.y, intensity.z)) * max(dot(N, toLight), 0.05);
      if(!(w > 0.0))
        continue;
      restSum += w;
      const float p = w / restSum;
      for(int r = 0; r < REST_RAYS; r++)
      {
        if(restU[r] < p)
        {
          restPick[r] = i;
          restU[r]    = restU[r] / p;
        }
        else
          restU[r] = (restU[r] - p) / max(1.0 - p, 1e-6);
      }
    }
    if(restSum > 0.0)
    {
      float lit = 0.0;
      for(int r = 0; r < REST_RAYS; r++)
      {
        const int    i  = restPick[r];
        const float2 at = fp + float2(0.0, 13.0 * float(r));
        if(i >= LC_GLOW)
        {
          lit += rayTracedGlowShadow(i & 255, pushConst.gltfScene.glowLights[i - LC_GLOW], hit, N, at, 1);
          continue;
        }
        GltfLight light = (i >= pushConst.gltfScene.numLights) ? makeSkySunLight(fi) : pushConst.gltfScene.lights[max(i, 0)];
        applySkySunLight(light, i, fi);
        lit += rayTracedShadow(i, light, hit, N, at, 1);
      }
      setRasterOcclusionShadow(o, RASTER_OCCLUSION_REST, lit / float(REST_RAYS));
    }
  }

  setTexel(g_to, int2(tid.xy), o, bounced);
}

// How far a texel of the frame before may be from where the surface was and count as its history, by its
// depth, and how much more by the slant it is seen at: a texel's width of it
float historyTolerance(float depth, float3 P, float3 N)
{
  const float texel = 4.0 * abs(pushConst.frameInfo.projInv[1][1]) / pushConst.frameInfo.imageSize.y;
  const float slant = abs(dot(N, normalize(pushConst.eye - P)));
  return depth * (0.01 + 1.5 * texel / max(slant, 0.05));
}

// Where a texel's surface was in the frame before: between which texels, how deep, and how far off that a
// texel may be and count as it
struct SeenBefore
{
  float2 at;
  float  depth;
  float  tolerance;
};

// The `i`-th of the four texels about it, and what it counts for; 0 where that is another surface's
float texelBefore(SeenBefore b, float3 N, int2 size, int i, out int2 q)
{
  const int2   o = int2(i & 1, i >> 1);
  const float2 f = b.at - floor(b.at);
  const float  w = (o.x != 0 ? f.x : 1.0 - f.x) * (o.y != 0 ? f.y : 1.0 - f.y);
  q              = int2(floor(b.at)) + o;
  if(pushConst.historyOn == 0 || w < 1.0e-3 || any(q < 0) || any(q >= size))
    return 0.0;
  const float d = g_history[uint3(q, 0)].y;
  return d > 0.0 && abs(d - b.depth) <= b.tolerance && dot(unpackOctNormal(g_oldNormal[uint2(q)]), N) >= 0.5 ? w : 0.0;
}

// The bounced light has loops of its own in the passes from here on, and is stored before the shadows are
// begun, though both go over the same texels: with a texel's light held across the code that matches the
// shadows of two clusters (occlusionInCluster), an NVIDIA driver (RTX 4080, December 2026) overwrote one
// number of it, and whole clusters turned green.

// A texel's bounced light with the frame's added to it, and for how many frames it has added up. Too uneven
// to be held against the frame's rays as a shadow is, it is held against its own latest frames, over the
// texels about.
void accumulateLight(int2 texel, TexelSurface s, SeenBefore before, int2 size)
{
  RasterBounced old    = rasterBouncedNone();
  float         weight = 0.0;
  for(int i = 0; i < 4; i++)
  {
    int2        q;
    const float w = texelBefore(before, s.N, size, i, q);
    if(!(w > 0.0))
      continue;
    const RasterBounced b = bouncedOf(g_history, q);
    if(!giFinite(b.light) || !giFinite(b.colour))
      continue;
    old.light += w * b.light;
    old.colour += w * b.colour;
    weight += w;
  }
  // (a sliver of a match is none)
  const bool had   = weight > 0.1;
  float      age   = 0.0;
  bool       begun = false;
  if(had)
  {
    old.light *= pushConst.oldLight / weight;
    old.colour *= float4(pushConst.oldLight, pushConst.oldLight, 1.0, pushConst.oldLight) / weight;
    age = old.colour.z;
  }
  if(pushConst.giRays <= 0)
  {
    g_sum[uint3(texel, RASTER_LAYER_LIGHT)]  = float4(0.0);
    g_sum[uint3(texel, RASTER_LAYER_COLOUR)] = float4(0.0, 0.0, min(age + 1.0, float(pushConst.history)), 0.0);
    return;
  }
  // a surface that has just come in sight begins with the probes' light, as if some frames' worth
  if(!had)
    begun = probeLight(s, old);

  // the light added up about it; its latest frames' less that; that squared; how many
  float4     lately = float4(0.0);
  const int2 oldAt  = int2(round(before.at));
  for(int i = 0; i < 25 && had; i++)
  {
    const int2 p = oldAt + int2(i % 5, i / 5) - 2;
    if(any(p < 0) || any(p >= size) || abs(g_history[uint3(p, 0)].y - before.depth) >= 4.0 * before.tolerance)
      continue;
    const float2 l = float2(g_history[uint3(p, RASTER_LAYER_LIGHT)].x, g_history[uint3(p, RASTER_LAYER_COLOUR)].w);
    if(!giFinite(l.x) || !giFinite(l.y))
      continue;
    const float d = l.y - l.x;
    lately += float4(l.x, d, d * d, 1.0);
  }
  // The light has changed where its latest frames are off by more than the texels about differ in it, as a
  // mean of so many may by chance: what has added up then counts for little, and is soon gone
  float kept = age;
  if(lately.w > 4.0)
  {
    const float3 mean   = lately.xyz / lately.w;
    const float  chance = sqrt(max(mean.z - mean.y * mean.y, 0.0) / lately.w);
    const float  most   = max(mean.x, mean.x + mean.y);
    const float  much   = smoothstep(2.0, 4.0, abs(mean.y) / (chance + 1.0e-6)) * smoothstep(0.1, 0.3, abs(mean.y) / max(most, 1.0e-6));
    kept                = lerp(age, min(age, 4.0), much);
  }
  // the probes' light a new texel begins with counts for some frames
  const float         frames = had ? kept : (begun ? 4.0 : 0.0);
  const float         share  = 1.0 / min(frames + 1.0, float(pushConst.history));
  const RasterBounced now    = bouncedOf(g_from, texel);
  const RasterBounced sum    = boundLight(lerp(old.light, now.light, share),
                                          float4(lerp(old.colour.xy, now.colour.xy, share), min((had ? kept : 0.0) + 1.0, float(pushConst.history)),
                                                 lerp(old.colour.w, now.light.x, max(share, 0.2))));
  g_sum[uint3(texel, RASTER_LAYER_LIGHT)]  = sum.light;
  g_sum[uint3(texel, RASTER_LAYER_COLOUR)] = sum.colour;
}

// The frame's rays added to what the surface had. A shadow is held against the rays about it now: where
// they say otherwise it has moved, and is taken from them.
[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void accumulateMain(uint3 tid: SV_DispatchThreadID)
{
  if(outside(tid))
    return;
  const int2   texel = int2(tid.xy);
  const float  depth = g_from[uint3(texel, 0)].y;
  TexelSurface s;
  if(depth <= 0.0 || !texelSurface(texel, s))
  {
    g_normal[tid.xy] = RASTER_GBUFFER_EMPTY;
    setTexel(g_sum, texel, noSurface(), rasterBouncedNone());
    return;
  }
  g_normal[tid.xy] = packOctNormal(s.N);

  SceneFrameInfo* fi      = pushConst.frameInfo;
  const int       cluster = occlusionCluster(texel, depth);
  uint3           size;
  g_from.GetDimensions(size.x, size.y, size.z);

  // Where it was, and how deep
  float3 motion = g_motion[uint2(s.pixel)].xyz;
  if(s.floor_)
  {
    const float4 was = mul(float4(s.P, 1.0), fi.prevMVP);
    const float4 is_ = mul(float4(s.P, 1.0), fi.viewProjMatrix);
    motion           = float3((was.xy / was.w - is_.xy / is_.w) * 0.5 * fi.imageSize, was.w);
  }
  const SeenBefore before = {(s.pixel + fi.jitter + motion.xy - pushConst.oldJitter) * 0.5, motion.z, historyTolerance(motion.z, s.P, s.N)};
  accumulateLight(texel, s, before, int2(size.xy));

  const RasterOcclusion now = texelOf(g_from, texel);
  RasterOcclusion       old = noSurface();
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    old.layers[l] = float4(0.0);
  float weight = 0.0;
  float age    = 0.0;
  for(int i = 0; i < 4; i++)
  {
    int2        q;
    const float w = texelBefore(before, s.N, int2(size.xy), i, q);
    if(!(w > 0.0))
      continue;
    const RasterOcclusion t = texelOf(g_history, q);
    const RasterOcclusion h = occlusionInCluster(t, pushConst.oldClusters, occlusionCluster(q, t.layers[0].y), cluster, now);
    for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
      old.layers[l] += w * h.layers[l];
    age += w * g_history[uint3(q, RASTER_LAYER_COLOUR)].z;
    weight += w;
  }
  const bool had = weight > 0.1;
  if(had)
  {
    for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
      old.layers[l] /= weight;
    age /= weight;
  }
  else
  {
    old = now;
    age = 0.0;
  }

  // What the texels of the same surface about have now
  const SeenPlane plane = seenPlane(s.P, s.N);
  float4          mean[RASTER_SHADOW_LAYERS];
  float           total = 0.0;
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    mean[l] = float4(0.0);
  for(int i = 0; i < 25 && had; i++)
  {
    const int2 q = texel + int2(i % 5, i / 5) - 2;
    if(any(q < 0) || any(q >= int2(size.xy)))
      continue;
    const float d = g_from[uint3(q, 0)].y;
    const float w = samePlane(plane, q, d);
    if(!(w > 0.0))
      continue;
    const RasterOcclusion o = occlusionInCluster(texelOf(g_from, q), pushConst.lightClusters, occlusionCluster(q, d), cluster, now);
    for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
      mean[l] += w * o.layers[l];
    total += w;
  }

  const float     rate = 1.0 / min(age + 1.0, float(pushConst.history));
  RasterOcclusion o;
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
  {
    float4 h = old.layers[l];
    if(total > 0.0)
    {
      const float4 m     = mean[l] / total;
      const float4 moved = smoothstep(float4(0.3), float4(0.75), abs(m - h));
      h                  = lerp(h, m, moved);
    }
    o.layers[l] = lerp(h, now.layers[l], rate);
  }
  o.layers[0] = float4(lerp(old.layers[0].x, now.layers[0].x, rate), depth, o.layers[0].zw);  // (the occlusion turns with no lamp)
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    g_sum[uint3(texel, l)] = o.layers[l];
}

// The texel at `x`, `y` of the filter's kernel about `texel`, and what it counts for; 0 off the surface
float filterTexel(int2 texel, TexelSurface s, SeenPlane plane, int2 size, int x, int y, out int2 q)
{
  q = texel + int2(x, y) * pushConst.stride;
  if(any(q < 0) || any(q >= size))
    return 0.0;
  const float w = samePlane(plane, q, g_from[uint3(q, 0)].y) * exp(-0.35 * float(x * x + y * y));
  if(!(w > 0.0))
    return 0.0;
  const float facing = saturate(dot(unpackOctNormal(g_normal[uint2(q)]), s.N));
  const float f      = w * facing * facing * facing * facing;
  return f > 1.0e-4 ? f : 0.0;
}

// The filter's step for the bounced light, over all the texels of the surface
void filterLight(int2 texel, TexelSurface s, SeenPlane plane, int2 size)
{
  const RasterBounced own = bouncedOf(g_from, texel);
  RasterBounced       sum = own;
  if(pushConst.giRays > 0)
  {
    // How far apart two texels' light may be, in shares of what the two have between them. Of the texel's own
    // it would not do: a dark one would turn the bright away and a bright one take the dark, and what is but
    // noise would come out darker than its mean (a hall by 7%).
    const float spread = 0.5 * (0.5 + 4.0 / sqrt(max(own.colour.z, 1.0)));
    float       weight = 0.0;
    sum                = rasterBouncedNone();
    for(int i = 0; i < 25; i++)
    {
      int2        q;
      const float w = filterTexel(texel, s, plane, size, i % 5 - 2, i / 5 - 2, q);
      if(!(w > 0.0))
        continue;
      const RasterBounced b    = bouncedOf(g_from, q);
      const float         each = w * exp(-abs(b.light.x - own.light.x) / (spread * (own.light.x + b.light.x) + 1.0e-6));
      sum.light += each * b.light;
      sum.colour += each * b.colour;
      weight += each;
    }
    sum.light /= max(weight, 1.0e-6);
    sum.colour /= max(weight, 1.0e-6);
    sum.colour.z = own.colour.z;  // the texel's own: for how long it has added up
  }
  g_to[uint3(texel, RASTER_LAYER_LIGHT)]  = sum.light;
  g_to[uint3(texel, RASTER_LAYER_COLOUR)] = sum.colour;
}

// A step of the filter: a 5x5 kernel, its samples `stride` texels apart, over the texels of the same
// surface. The bounced light is taken over all of them; a shadow over those that differ from the texel's
// by no more than the few rays it has added up leave uncertain, so its edge stays as sharp as it is.
[shader("compute")]
[numthreads(WORKGROUP_SIZE, WORKGROUP_SIZE, 1)]
void filterMain(uint3 tid: SV_DispatchThreadID)
{
  if(outside(tid))
    return;
  const int2   texel = int2(tid.xy);
  const float  depth = g_from[uint3(texel, 0)].y;
  TexelSurface s;
  if(depth <= 0.0 || !texelSurface(texel, s))
  {
    setTexel(g_to, texel, texelOf(g_from, texel), bouncedOf(g_from, texel));
    return;
  }
  uint3 size;
  g_from.GetDimensions(size.x, size.y, size.z);
  const SeenPlane plane = seenPlane(s.P, s.N);
  filterLight(texel, s, plane, int2(size.xy));

  // How uncertain a shadow of `lit` still is: the spread of a mean of that many yes and no answers
  const RasterOcclusion own     = texelOf(g_from, texel);
  const int             cluster = occlusionCluster(texel, depth);
  const float           rays    = max(g_from[uint3(texel, RASTER_LAYER_COLOUR)].z, 1.0) * float(max(pushConst.shadowRays, 1));
  float4                uncertain[RASTER_SHADOW_LAYERS];
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
  {
    const float4 lit = (saturate(own.layers[l]) * rays + 0.5) / (rays + 1.0);
    uncertain[l]     = 1.0 / (2.5 * sqrt(lit * (1.0 - lit) / rays) + 1.0e-3);
  }
  uncertain[0].x = 1.0;  // the occlusion's own

  RasterOcclusion sum = noSurface();
  float4          weights[RASTER_SHADOW_LAYERS];
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
  {
    sum.layers[l] = float4(0.0);
    weights[l]    = float4(0.0);
  }
  for(int i = 0; i < 25; i++)
  {
    int2        q;
    const float w = filterTexel(texel, s, plane, int2(size.xy), i % 5 - 2, i / 5 - 2, q);
    if(!(w > 0.0))
      continue;
    const RasterOcclusion t = texelOf(g_from, q);
    const RasterOcclusion o = occlusionInCluster(t, pushConst.lightClusters, occlusionCluster(q, t.layers[0].y), cluster, own);
    for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    {
      const float4 each = w * exp(-abs(o.layers[l] - own.layers[l]) * uncertain[l]);
      sum.layers[l] += each * o.layers[l];
      weights[l] += each;
    }
  }
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    sum.layers[l] /= max(weights[l], float4(1.0e-6));
  sum.layers[0] = float4(sum.layers[0].x, depth, sum.layers[0].zw);  // its own depth, for the raster's upsample
  for(int l = 0; l < RASTER_SHADOW_LAYERS; l++)
    g_to[uint3(texel, l)] = sum.layers[l];
}
