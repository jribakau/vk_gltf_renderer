/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// The puffs pass (src/puffs.hpp): smoke, dust, chips and sparks, each a sprite turned to the eye, drawn
// over the image the tone mapper takes and hidden by the scene's depth. The light on each is worked out
// once a frame at its middle, from the probes and from every lamp with a shadow ray, and not at its
// pixels, of which smoke near the eye has many layers.

#include "gltf_scene_io.h.slang"
#include "gltf_vertex_access.h.slang"
#include "gltf_material_eval.h.slang"
#include "shaderio.h"
#include "puffs_io.h.slang"
#include "nvshaders/functions.h.slang"
#include "nvshaders/light_contrib.h.slang"
#include "nvshaders/ray_utils.h.slang"  // pointOffset, for get_hit.h.slang
#include "nvshaders/pbr_ibl_eval.h.slang"
#include "get_hit.h.slang"
#include "sky_background.h.slang"  // makeSkySunLight, applySkySunLight
#include "common.h.slang"
#include "gltf_light_ies.h.slang"
#include "gi_probes.h.slang"

// clang-format off
[[vk::push_constant]]                                ConstantBuffer<PuffsPush>       pushConst;
[[vk::binding(BindingPoints::eTextures, 0)]]         Texture2D                       allImages[];
[[vk::binding(BindingPoints::eSamplers, 0)]]         SamplerState                    allSamplers[];
[[vk::binding(BindingPoints::eTexturesCube, 0)]]     SamplerCube                     texturesCube[];
[[vk::binding(PuffsBindings::ePuffsIn, 1)]]          Sampler2D<float4>               u_in;
[[vk::binding(PuffsBindings::ePuffsOut, 1)]]         RWTexture2D<float4>             u_out;
[[vk::binding(PuffsBindings::ePuffsDepth, 1)]]       Sampler2D<float>                u_depth;
[[vk::binding(PuffsBindings::ePuffsTlas, 1)]]        RaytracingAccelerationStructure g_tlas;
// clang-format on

#include "surface_opacity.h.slang"
#include "scene_rays.h.slang"

// ---- the light on each ----------------------------------------------------------------------------

// Of the light falling on it, what goes on toward any one side: a cloud of dust sends it everywhere
static const float PUFF_SPREAD = 0.45F * M_1_PI;

[shader("compute")]
[numthreads(PUFFS_LIGHT_GROUP, 1, 1)]
void puffsLight(uint3 id: SV_DispatchThreadID)
{
  PuffsFrame* f = pushConst.frame;
  if(int(id.x) >= f->count)
    return;
  const Puff      puff  = f->puffs[id.x];
  SceneFrameInfo* fi    = pushConst.frameInfo;
  GltfScene*      scene = pushConst.gltfScene;
  const float3    eye   = normalize(f->eye - puff.at);

  // what comes from all about it
  GiAround about;
  about.light   = giNone();
  about.outside = 1.0F;
  if(f->probes != nullptr)
    about = giAround(f->probes, f->eye, puff.at, float3(0.0F, 1.0F, 0.0F), eye);
  float3 mean = about.light.mean * (1.0F - about.outside);
  float3 side = float3(dot(about.light.x, float3(0.33F)), dot(about.light.y, float3(0.33F)), dot(about.light.z, float3(0.33F))) * (2.0F * (1.0F - about.outside));
  if(about.outside > 0.0F && !hasFlag(fi.flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
  {
    const float3 above = getIBLDiffuse(texturesCube[HDR_DIFFUSE_INDEX], float3(0.0F, 1.0F, 0.0F), fi.envRotation, fi.envIntensity);
    const float3 below = getIBLDiffuse(texturesCube[HDR_DIFFUSE_INDEX], float3(0.0F, -1.0F, 0.0F), fi.envRotation, fi.envIntensity);
    mean += 0.5F * (above + below) * about.outside;
    side.y += dot(above - below, float3(0.166F)) * about.outside;
  }

  // the lamps and the sun
  const int numLights = scene.numLights + (fi.rendererSunLight != 0 ? 1 : 0);
  for(int i = 0; i < numLights; i++)
  {
    GltfLight light = (i >= scene.numLights) ? makeSkySunLight(fi) : scene.lights[i];
    applySkySunLight(light, i, fi);
    float3 toLight = -light.direction;
    float  far     = 1.0e3F;
    float3 falls   = light.color * light.intensity;
    if(light.type != LightType::eLightTypeDirectional)
    {
      const float3 d    = light.position - puff.at;
      const float  dist = max(length(d), 1.0e-3F);
      toLight           = d / dist;
      far               = max(dist - light.radius, 0.0F);
      const float range = dist * light.angularSizeOrInvRange;
      // (a lamp in the middle of it, as a gun's flash is, is not endlessly near)
      falls *= saturate(1.0F - square(square(range))) / (dist * dist + puff.radius * puff.radius + 0.02F);
      if(light.type == LightType::eLightTypeSpot)
        falls *= getSpotAttenuation(d, light.direction, cos(light.outerAngle), cos(light.innerAngle));
      falls *= evalIesFactor(scene, light, puff.at);
    }
    const float bright = max(falls.x, max(falls.y, falls.z));
    if(!(bright > 1.0e-3F * max(mean.x, max(mean.y, mean.z)) + 1.0e-9F))
      continue;
    falls *= rayVisibility(puff.at, toLight, far, light.shadowMask & uint(SHADOW_RAY_INSTANCES)) * PUFF_SPREAD;
    mean += falls;
    side += toLight * (0.8F * dot(falls, float3(0.33F)));
  }
  // as a share of the light there, so that the side it comes from is brighter and the other darker
  const float whole = max(dot(mean, float3(0.33F)), 1.0e-12F);
  side /= whole;
  const float most = length(side);
  PuffLight   lit;
  lit.mean  = mean * f->scale;
  lit._pad0 = 0.0F;
  lit.side  = most > 0.75F ? side * (0.75F / most) : side;
  lit._pad1 = 0.0F;
  f->lights[id.x] = lit;
}

// ---- the image -------------------------------------------------------------------------------------

[shader("compute")]
[numthreads(PUFFS_WORKGROUP_SIZE, PUFFS_WORKGROUP_SIZE, 1)]
void puffsCopy(uint3 id: SV_DispatchThreadID)
{
  const int2 p = int2(id.xy);
  if(p.x < pushConst.size.x && p.y < pushConst.size.y)
    u_out[p] = u_in.Load(int3(p, 0));
}

// ---- the puffs -------------------------------------------------------------------------------------

struct PuffOut
{
  float4                 position : SV_Position;
  noperspective float2   on : TEXCOORD0;        // on it, in its radius: along it, and across
  nointerpolation float  length_ : TEXCOORD1;   // how far it is drawn out, in its radius
  nointerpolation float4 colour : TEXCOORD2;    // what it sends to the eye evenly lit, and how much it covers
  nointerpolation float3 glow : TEXCOORD3;
  nointerpolation float3 side : TEXCOORD4;      // the light's side: along it, across, and toward the eye
  nointerpolation float4 of : TEXCOORD5;        // hard, seed, churn, and its distance from the eye's plane
  nointerpolation float  soft : TEXCOORD6;      // metres over which a surface fades it
};

[shader("vertex")]
PuffOut puffsVertex(uint vertexId: SV_VertexID, uint instanceId: SV_InstanceID)
{
  PuffsFrame*     f     = pushConst.frame;
  const Puff      puff  = f->puffs[instanceId];
  const PuffLight lit   = f->lights[instanceId];
  const float4    clip  = mul(float4(puff.at, 1.0F), f->viewProj);
  const float     depth = max(clip.w, 1.0e-3F);

  // along what it is drawn out by, as seen from here, or turned on the screen
  float2      way  = float2(dot(puff.along, f->right), dot(puff.along, f->up));
  const float drawn = length(way);
  way               = drawn > 1.0e-5F ? way / drawn : float2(cos(puff.turn), sin(puff.turn));
  // never thinner than a pixel, but fainter for it
  const float pixels = puff.radius * f->focal / depth;
  const float wider  = max(0.7F / max(pixels, 1.0e-4F), 1.0F);
  const float radius = puff.radius * wider;

  const uint   c      = vertexId % 6u;
  const float2 corner = float2(c == 1u || c == 4u || c == 5u ? 1.0F : -1.0F, c == 2u || c == 3u || c == 5u ? 1.0F : -1.0F);
  const float2 on     = float2(corner.x * (radius + drawn), corner.y * radius);
  const float3 x      = f->right * way.x + f->up * way.y;
  const float3 y      = f->up * way.x - f->right * way.y;
  const float3 toEye  = normalize(f->eye - puff.at);

  PuffOut o;
  o.position = mul(float4(puff.at + x * on.x + y * on.y, 1.0F), f->viewProj);
  if(clip.w < 0.05F)
    o.position = float4(2.0F, 2.0F, 2.0F, 1.0F);
  o.on      = on / radius;
  o.length_ = drawn / radius;
  // smoke right before the eye would fill the picture
  const float near = puff.hard > 0.5F ? 1.0F : saturate((depth - 0.25F) / 0.6F);
  o.colour  = float4(puff.colour * lit.mean, puff.opacity * near / wider);
  o.glow    = puff.glow * f->scale;
  o.side    = float3(dot(lit.side, x), dot(lit.side, y), dot(lit.side, toEye));
  o.of      = float4(puff.hard, puff.seed, puff.churn, depth);
  o.soft    = max(puff.radius * 0.7F, 0.02F);
  return o;
}

float puffHash(float2 p)
{
  return frac(sin(dot(p, float2(127.1F, 311.7F))) * 43758.547F);
}

float puffNoise(float2 p)
{
  const float2 i = floor(p), t = p - i, s = t * t * (3.0F - 2.0F * t);
  return lerp(lerp(puffHash(i), puffHash(i + float2(1.0F, 0.0F)), s.x), lerp(puffHash(i + float2(0.0F, 1.0F)), puffHash(i + float2(1.0F, 1.0F)), s.x), s.y);
}

[shader("fragment")]
float4 puffsFragment(PuffOut i) : SV_Target0
{
  PuffsFrame* f     = pushConst.frame;
  const float hard  = i.of.x;
  const float seed  = i.of.y;
  // how far in front of the scene it is there; the picture's depth was drawn a little beside it
  const int2  texel = clamp(int2(i.position.xy * (f->depthSize / f->viewport) - f->jitter), int2(0), int2(f->depthSize) - 1);
  const float room  = abs(f->depthB) / max(abs(u_depth.Load(int3(texel, 0)) + f->depthA), 1.0e-9F) - i.of.w;
  float       a     = i.colour.a;

  const float2 from = float2(max(abs(i.on.x) - i.length_, 0.0F), i.on.y);
  const float  out_ = length(from);
  float3       n;
  if(hard > 0.5F)
  {
    if(room < 0.0F)
      discard;
    // a chip: some corners, its own for each
    const float angle = atan2(from.y, i.on.x) + seed;
    const float edge  = i.length_ > 0.3F ? 0.9F : 0.68F + 0.16F * sin(angle * 3.0F + seed * 5.0F) + 0.12F * sin(angle * 5.0F + seed * 11.0F);
    a *= saturate((edge - out_) / max(fwidth(out_), 0.05F) + 0.5F);
    n = float3(sin(seed * 7.0F), cos(seed * 9.0F), 0.6F);
  }
  else
  {
    // smoke: thick in the middle, frayed by a noise that turns over as it spreads
    const float2 at    = i.on * 1.7F + float2(seed * 17.3F, seed * 9.1F) + i.of.z;
    const float  noise = puffNoise(at) * 0.55F + puffNoise(at * 2.3F - i.of.z * 1.7F) * 0.3F + puffNoise(at * 5.1F) * 0.15F;
    const bool   burns = i.glow.x > 0.0F;  // (a flame is smoother, and what is behind it shows through)
    const float  thick = saturate(1.0F - out_) + (noise - 0.5F) * (burns ? 0.45F : 1.1F);
    a *= smoothstep(0.05F, 0.75F, thick) * smoothstep(1.0F, 0.7F, out_);
    a *= saturate(room / i.soft);
    if(burns)
      return a > 1.0e-4F ? float4(i.glow * (a * a), a * 0.25F) : float4(0.0F);
    n = float3(from.x * sign(i.on.x), from.y, sqrt(saturate(1.0F - out_ * out_))) + (noise - 0.5F) * 0.8F;
  }
  if(!(a > 1.0e-4F))
    discard;
  const float  side  = 1.0F + dot(n, i.side);
  const float3 light = i.colour.rgb * max(side, 0.15F) + i.glow;
  return float4(light * a, a);
}
