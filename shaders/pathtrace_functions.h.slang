/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef PATHTRACE_FUNCTIONS_H
#define PATHTRACE_FUNCTIONS_H 1

#include "gltf_eval_config.h"
#include "gltf_light_ies.h.slang"
#include "camera_ray.h.slang"
#include "sky_background.h.slang"
#include "ground.h.slang"
#include "world_sea.h.slang"
#include "world_ground.h.slang"
#include "light_pick.h.slang"
#include "medium_stack.h.slang"

// A medium inside another (medium_stack.h.slang): the path keeps the medium around the one it is in.
// Compiled in only for a scene with a clear solid, a medium that only absorbs (the host's
// VariantKey::nestedMedia, from SceneFeatureSet::eNestedMedia): in every kernel, that one number of
// state cost a frame 3% in scenes with no medium inside another (1TEST, 2026-11-10).
#ifndef USE_NESTED_MEDIA
#define USE_NESTED_MEDIA 0
#endif
#include "light_ris.h.slang"
#include "walk_guide.h.slang"
#include "light_tree.h.slang"
#include "mirror_image.h.slang"
#include "clear_crossing.h.slang"
#include "smooth_vertex.h.slang"
#include "dlss_specular_guide.h.slang"
#include "haze.h.slang"
#include "rain.h.slang"  // rainShelterTexel: where the rain lands

//-----------------------------------------------------------------------
// The material a mesh hit is drawn with: its own, or, for a planet's ground with maps, the one of
// its layers' that the place is (world_ground.h.slang), the hit then given its place in that
// layer's maps and the frame they are read in. `footprint`: metres across what the hit stands for.
// `texGradScale`: the frame's footprint scale for its maps' mips (ptTexGradScale), 1 where the layer is
// laid larger for the distance (worldGroundTexGradScale)
//-----------------------------------------------------------------------
int worldGroundMaterial(int material, inout HitState hit, float footprint, SceneFrameInfo* frameInfo, inout float texGradScale)
{
  if(!worldGroundIs(frameInfo, material))
    return material;
  // (the shares of its layers past the fourth are its texture coordinates)
  const WorldGroundHit ground = worldGroundAt(frameInfo, hit.pos, hit.nrm, hit.masks, float4(hit.uv[0], hit.uv[1]), footprint);
  if(!ground.mapped)
    return material;
  hit.uv[0]        = ground.uv;
  hit.tangent      = ground.tangent;
  hit.bitangent    = ground.bitangent;
  hit.texelDensity = ground.texelDensity;
  texGradScale     = worldGroundTexGradScale(ground.farStep, texGradScale);
  return ground.material;
}

//-----------------------------------------------------------------------
// Types and tuning constants
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// Direct light structure
//-----------------------------------------------------------------------
//-----------------------------------------------------------------------
// Light pick probabilities at a shading vertex (light_pick.h.slang)
//-----------------------------------------------------------------------
// The share of next-event estimation's samples that went, at one vertex, to each light a BSDF ray
// can also reach. They depend on the vertex, and that vertex's BSDF ray is weighed against them on
// the next bounce, so the path carries them (PathTracerState::lightPick).
struct LightPick
{
  float env;       // the environment
  float sun;       // the sky's sun (0 without one, or below this vertex's horizon)
  float emissive;  // the emissive triangles together
  // Where the pick was made, for a sized light's share there (sizedLightNeePdf): the vertex, and the
  // normal it culled lights by (0: lit from both sides, nothing culled)
  float3 pos;
  float3 normal;
  // The vertex left every light its BSDF ray can reach to that ray (a smooth vertex, smoothVertex): a
  // light the ray meets weighs 1 (bsdfHitMisWeight). Every hit-side weight reads it before the shares
  // above, which the tree's and the sized lights' weights rebuild from `pos` and `normal`.
  bool bsdfOnly;
};

struct DirectLight
{
  float3    direction;        // Direction to the light
  float3    radianceOverPdf;  // Radiance over pdf
  float     distance;         // Distance to the light
  float     pdf;              // Probability of sampling this light
  bool      punctual;         // A lamp or the sun (a place or a direction), not the environment or an emitting surface
  uint      group;            // Its light group (LIGHT_GROUP_*)
  uint      shadowMask;       // The instances that shadow it: all, or a linked lamp's own (GltfLight::shadowMask)
  LightPick pick;             // What the pick gave each light at this vertex, for the BSDF side's MIS
  // What the sample was, as a pixel's record keeps it from frame to frame (light_ris.h.slang): the
  // emissive triangle and the point's barycentrics, or the environment's direction; LIGHT_REUSE_NONE
  // for a punctual light. `toMeasure` turns the solid-angle pdf into the record's measure (the emitter's
  // area: its cosine over the squared distance; 1 for a direction)
#if USE_LIGHT_RIS
  uint   reuseKind;
  uint   reuseIndex;
  float2 reuseUv;
  float  toMeasure;
#endif
};

static const float MIN_TRANSMISSION = 0.01f;  // Minimum shadow transmission factor for transparent materials
static const float ANTIALIASING_STANDARD_DEVIATION = 0.4246609f;  // Standard deviation for antialiasing
static const float VOLUME_RAND_FLOOR               = 1.0e-10f;    // Minimum random floor for volume rendering
static const float VOLUME_RAND_CEIL = 1.0f - 1.0e-7f;  // rand() can return exactly 1.0; keep u in the half-open [0,1) the bucket remap assumes
static const float RR_PCONT_FLOOR = 0.001f;  // Minimum probability for Russian Roulette
// In-volume Russian Roulette, then a hard stop. A walk has no bounce limit, so its scattering is
// bounded by an event budget. A dense, high-albedo medium keeps the throughput near 1, so a capped
// continuation probability (the 0.95 the surface loop once used) culls 5% of the fully energetic
// paths at every scatter and the medium renders far too dark. Following the throughput (cap 0.999)
// leaves those paths alone until VOLUME_HARD_CAP ends the walk.
// Without that stop an unbounded walk in a non-absorbing medium does not terminate (measured:
// device loss, not merely a slow frame). Both count the events of one walk: entering a medium starts
// the count again, so a path's second walk is not cut short by its first.
static const int   VOLUME_FREE_BUDGET  = 64;      // Scatter events of a walk before Russian Roulette starts culling it
static const int   VOLUME_HARD_CAP     = 256;     // Scatter events at which the walk is ended outright
static const float RR_PCONT_CAP_VOLUME = 0.999f;  // Maximum Russian Roulette probability inside a volume

//-----------------------------------------------------------------------
// Denoiser guide buffers (DLSS-RR's, on moving frames and the still)
//
// Guide-buffer scratch (GuideOutput / GuideScratch + the helpers further down + the
// per-bounce captures in pathTraceOneBounce) only exists when USE_GUIDE_SHADER is
// defined (set by CMake when USE_DLSS is ON, or by the runtime
// scene-aware variant rebuild). When it's off we drop those scratch fields from
// PathTracerState and SampleResult to shrink per-thread live state.
//
// Two-tier split inside the guide block:
//   USE_GUIDE_SHADER : albedo + normalRoughness (+ motion/depth), present whenever any
//                      denoiser guide is required.
//   USE_DLSS_SHADER  : specularAlbedo + specularHitDist (+ their per-bounce capture), on the
//                      frames DLSS renders and those of DLSS-RR's still; compiled out of the
//                      no-denoiser variant to shrink live state further.
//
// Exception: hitPosition is promoted OUT of the guide-gated block because it is
// also consumed by the always-on NDC depth output (used for selection/picking on
// the first frame). Keeping it gated would break picking when DLSS is off.
//-----------------------------------------------------------------------
#if USE_GUIDE_SHADER
struct GuideOutput
{
  float16_t4 albedo          = float16_t4(0);
  float16_t4 normalRoughness = float16_t4(0);
#if USE_DLSS_SHADER
  float16_t3 specularAlbedo  = float16_t3(0);
  float      specularHitDist = 0.0f;  // Distance to reflected surface (0=no reflection, 65504=sky reflection)
  float16_t3 specularDelta   = float16_t3(0);  // How its image moves: previous position less current (mirrorImageDelta)
  float16_t4 nrMask          = float16_t4(1, 1, 1, 1);
  float16_t  responsivity    = float16_t(0);  // RR's responsivity mask (eDlssResponsivity)
  bool       psrValid        = false;      // The primary hit is clear glass with a surface behind it
  float3     psrPos          = float3(0);  // Virtual position of that surface (DLSS depth + motion)
#endif                                     // USE_DLSS_SHADER
};

//-----------------------------------------------------------------------
// DLSS guide temps accumulated during pathTrace (written to SampleResult at end).
//-----------------------------------------------------------------------
struct GuideScratch
{
  float16_t3 albedo          = float16_t3(0);
  float16_t4 normalRoughness = float16_t4(0);
#if USE_DLSS_SHADER
  float16_t3 specularAlbedo     = float16_t3(0);
  float16_t  specularHitDist    = float16_t(0);
  float16_t3 specularDelta      = float16_t3(0);  // See GuideOutput
  bool       captureSpecularHit = false;
  float16_t4 nrMask             = float16_t4(1, 1, 1, 1);
  float16_t  responsivity       = float16_t(0);  // See GuideOutput
  bool       psrValid           = false;      // See GuideOutput
  float3     psrPos             = float3(0);  // See GuideOutput
#endif                                        // USE_DLSS_SHADER
};
#endif  // USE_GUIDE_SHADER

//-----------------------------------------------------------------------
// This is the result of sampling a pixel
//-----------------------------------------------------------------------
struct SampleResult
{
  float4 radiance    = float4(0, 0, 0, 0);
#if USE_LIGHT_GROUPS
  float3 share = float3(0.0F);  // what of `radiance` the sample's light group gave (PathTracerState::share)
#endif
  float3 hitPosition = 1e34f;  // World-space first-hit position; always present (drives NDC depth + DLSS motion).
#if USE_GUIDE_SHADER
#if USE_DLSS_SHADER
  float3 hitPositionPrev = 1e34f;  // Previous-frame world-space position of the first-hit point (DLSS motion).
#endif
  GuideOutput guideOutput = {};
#endif
};

//-----------------------------------------------------------------------
// Ray-cone footprint (Akenine-Moller et al. 2019).
//-----------------------------------------------------------------------
struct RayCone
{
  float width       = 0.0f;
  float spreadAngle = 0.0f;
};

// VolumeMedium and its helpers only exist when KHR_materials_volume is in use.
// When GLTF_USE_VOLUME=0 (the scene has no volume materials in optimal mode) the medium
// struct, the bounce-loop in-volume tracking, and the corresponding fields on
// PathTracerState are dropped entirely (reduces per-thread live registers).
#if GLTF_USE_VOLUME
// Stored as absorption + scattering rather than extinction + scattering. The two forms are
// equivalent in exact arithmetic, but a dense, high-albedo medium has sigma_a as a tiny
// difference of two large numbers (sigma_t = 2712, sigma_s = 2711.6), and recovering it by
// subtracting stored values destroys it under limited precision. Keeping sigma_a as its own
// field gives every derived quantity -- sigma_t and, more importantly, the single-scatter
// albedo -- full precision, with no cancellation. That matters here: a medium authored with
// multiscatterColor near white has an albedo like 0.9999, and recovering it as sigma_s / sigma_t
// from two lower-precision values can quantize it straight to 1.0 (originally observed with
// float16 storage; kept as float32 headroom against the same failure mode at higher albedos).
struct VolumeMedium
{
  float32_t3 absorption;          // sigma_a
  float32_t3 scatterCoefficient;  // sigma_s
  float32_t  scatterAnisotropy;   // g
};

VolumeMedium makeVolumeMedium(PbrMaterial pbrMat)
{
  // sigma_t is the total extinction (KHR_materials_volume) and sigma_s the scattering part of it
  // (KHR_materials_scatter), so the difference is the absorption. Done in full precision here.
  float3       sigmaT = volumeExtinctionCoefficient(pbrMat);
  float3       sigmaS = min(pbrMat.scatterCoefficient, sigmaT);
  VolumeMedium medium;
  medium.absorption         = float32_t3(sigmaT - sigmaS);
  medium.scatterCoefficient = float32_t3(sigmaS);
  medium.scatterAnisotropy  = float32_t(pbrMat.scatterAnisotropy);
  return medium;
}

float3 volumeExtinction(VolumeMedium medium)
{
  return float3(medium.absorption) + float3(medium.scatterCoefficient);
}

bool hasVolumeMedium(VolumeMedium medium)
{
  float3 extinction = volumeExtinction(medium);
  return max(max(extinction.x, extinction.y), extinction.z) > 0.0F;
}
#endif  // GLTF_USE_VOLUME


//-----------------------------------------------------------------------
// Ray utilities
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// The next float above / below `v` (PBRT's NextFloatUp / NextFloatDown).
//-----------------------------------------------------------------------
float nextFloatUp(float v)
{
  if(isinf(v) && v > 0.0F)
    return v;
  v = (v == 0.0F) ? 0.0F : v;  // -0 steps up like +0
  return asfloat(v >= 0.0F ? asuint(v) + 1u : asuint(v) - 1u);
}

float nextFloatDown(float v)
{
  if(isinf(v) && v < 0.0F)
    return v;
  v = (v == 0.0F) ? -0.0F : v;  // +0 steps down like -0
  return asfloat(v > 0.0F ? asuint(v) - 1u : asuint(v) + 1u);
}

//-----------------------------------------------------------------------
// Self-intersection offset (PBRT 6.8.6, OffsetRayOrigin). `offsetDistance` covers the rounding errors
// between the computed hit point and the surface, and the hardware's test of the next ray against it
// (HitState::offsetDistance); `offsetDirection` is the geometric normal, turned to the side the ray
// leaves on. Stepping that far puts the surface behind the ray, and rounding the result one float
// further away keeps the step from being lost to the addition's own rounding.
//-----------------------------------------------------------------------
float3 safeOffsetRay(float3 worldPosition, float3 offsetDirection, float offsetDistance)
{
  const float3 offset = offsetDistance * offsetDirection;
  float3       origin = worldPosition + offset;
  [unroll]
  for(int i = 0; i < 3; i++)
  {
    if(offset[i] > 0.0F)
      origin[i] = nextFloatUp(origin[i]);
    else if(offset[i] < 0.0F)
      origin[i] = nextFloatDown(origin[i]);
  }
  return origin;
}


//-----------------------------------------------------------------------
// Ray-cone footprint
//-----------------------------------------------------------------------

float rayConeWorldFootprint(RayCone cone, float hitT, float3 N, float3 V)
{
  float w = cone.width + cone.spreadAngle * hitT;
  return w / max(abs(dot(N, V)), 1e-3);
}


//-----------------------------------------------------------------------
// Alpha testing
//-----------------------------------------------------------------------

#include "surface_opacity.h.slang"  // getOpacity, shared with the raster's shadow rays

// The width of the ray cone where the ray being traced starts, metres (PathTracerState::cone's at the
// vertex it leaves; 0 for a camera ray): what a far cut-out's cell is worked out from
// (cutoutFootprint). The path sets it before it traces from a vertex, the camera's ray and the
// shadow rays alike; the any-hit shader takes it in its payload (HitPayload::coneWidth).
static float g_traceConeWidth = 0.0F;

// The footprint a cut-out met `t` along a ray whose cone is `atOrigin` metres across where it starts
// is read by (getOpacity, cutoutCellUv): while DLSS denoises the frame, the pixel's cone there times
// SceneFrameInfo::cutoutCell. 0 on every other frame, whose samples a still averages over the pixel
// as they are, and with the cells off.
float cutoutFootprint(float atOrigin, float t)
{
#if USE_DLSS_SHADER
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss))
    return (atOrigin + pushConst.pixelAngle * t) * pushConst.frameInfo->cutoutCell;
#endif
  return 0.0F;
}

// Cells across one barycentric axis. A fixed grid, so the decision is a property of the
// triangle: a dolly does not reshuffle it, and motion vectors can follow it. On a card a few
// hundred pixels wide a cell is several pixels, wider than DLSS's half-pixel jitter except at a
// cell border. Finer bins flicker under that jitter; coarser bins clump a soft ramp.
//
// Tried and dropped (2026-10-22): hashed alpha testing (Wyman and McGuire 2017) with object-space
// cells one pixel wide, plus BLEND alpha sampled at the pixel's mip. Filtering turned the hair
// maps' crisp 0/1 strands into partial opacity, and pixel-sized cells turned that into per-pixel
// dither that Ray Reconstruction kept as grain; hair looked frizzy when still and shimmered no less
// in motion. Point-sampled hair texels are mostly 0 or 1, which the hash does not touch.
static const uint ALPHA_HASH_BINS = 64;

// Largest float below 1.
static const float ALPHA_U_MAX = 0.99999994f;

// Every alpha test keeps a hit when u < opacity, with u in [0, 1). An opaque or mask-on texel
// (opacity 1) is then always kept and a cut-out texel (opacity 0) never is, whichever ray asks.

// Hash of the hit in [0, 1): render node, triangle, and the two independent barycentrics
// (barycentrics.y and .z; .x is 1 - y - z) quantized onto ALPHA_HASH_BINS. Raw barycentric bits
// avalanche when jitter moves the hit by a fraction of a pixel, so they are quantized first. The
// render node, not the shared render primitive, so instances of one mesh cut independently. The
// top 24 bits are exact in a float, so the value never rounds up to 1 (rand() can).
float alphaHashU(uint renderNodeID, uint triangleID, float3 barycentrics)
{
  uint bx = min(uint(saturate(barycentrics.y) * float(ALPHA_HASH_BINS)), ALPHA_HASH_BINS - 1);
  uint by = min(uint(saturate(barycentrics.z) * float(ALPHA_HASH_BINS)), ALPHA_HASH_BINS - 1);
  uint h  = xxhash32(uint3(renderNodeID, triangleID, bx * ALPHA_HASH_BINS + by));
  return float(h >> 8) * (1.F / 16777216.F);
}

// Uniform in [0, 1) for the stochastic alpha test.
//
// While DLSS denoises this frame the value is alphaHashU and the path seed is left alone. That
// seed is xxhash32(pixel, frameCount), and with DLSS frameCount is the Halton index, so drawing
// from it re-rolls the edge every frame. Ray Reconstruction holds a decision that sticks to the
// card.
//
// Every other frame draws from the path seed, which advances it. A frozen hash averages to 0 or
// 1 across accumulated frames, never to the soft opacity. USE_DLSS_SHADER stays on for every
// frame while DLSS is enabled, including the frames of DLSS-RR's still, so ePtUseDlss — set only
// when DLSS denoises this frame — is the gate.
float stochasticOpacityU(uint renderNodeID, uint triangleID, float3 barycentrics, inout uint seed)
{
#if USE_DLSS_SHADER
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss))
    return alphaHashU(renderNodeID, triangleID, barycentrics);
#endif
  return min(rand(seed), ALPHA_U_MAX);
}

// A film's hit (GltfShadeMaterial::opacityFilm: a sheet's cutout, glass painted half open or sheer
// cloth, not a hair card's strands), which a traversal keeps whatever the cell says while DLSS
// denoises the frame. The cells are a fraction of the triangle, and a window's pane is two triangles:
// each cell came out centimetres wide, half of them the pane's dark face and half the room behind
// (XI Street of Santorini's shop glass, a flat 0.48). Kept, the pane is the surface DLSS's guides describe, the same every frame, and the path
// goes on through it by its open share, drawn afresh each frame (pathTraceOneBounce): the two
// average as the still's samples do. A texel fully open or closed is no film's: the test above
// decides those alike on every frame. With the glass's budget, which the crossings spend.
bool opacityFilmKept(GltfRenderNode renderNode, float opacity)
{
#if USE_DLSS_SHADER && GLTF_USE_TRANSMISSION
  return opacity > 0.0F && opacity < 1.0F && hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss)
         && pushConst.gltfScene->materials[max(0, renderNode.materialID)].opacityFilm != 0;
#else
  return false;
#endif
}

// Whether a path ray keeps a candidate hit on a surface that is not opaque: by the opacity there,
// stochastically, or as a film's cover whatever it is (opacityFilmKept). The ray query's traversal
// (RayQueryRaytracer::Trace) and the any-hit shader (rahitMain) both ask it.
// `footprint`: a far cut-out's cell there (cutoutFootprint).
bool pathCandidateKept(uint instanceID, uint renderPrimID, uint triangleID, float3 barycentrics, float3 objectRayDirection, inout uint seed,
                       float footprint)
{
  const GltfRenderNode      renderNode = pushConst.gltfScene->renderNodes[instanceID];
  const GltfRenderPrimitive renderPrim = pushConst.gltfScene->renderPrimitives[renderPrimID];
  const float               opacity    = getOpacity(renderNode, renderPrim, int(triangleID), barycentrics, objectRayDirection, footprint);
  return stochasticOpacityU(instanceID, triangleID, barycentrics, seed) < opacity || opacityFilmKept(renderNode, opacity);
}

//-----------------------------------------------------------------------
// Shadow transmission
//-----------------------------------------------------------------------

//-----------------------------------------------------------------------
// Sample a material texture at a shadow-ray hit (LOD 0: a shadow ray carries no footprint)
//-----------------------------------------------------------------------
float4 sampleShadowTexture(GltfRenderPrimitive renderPrim, GltfTextureInfo texInfo, uint3 indices, float3 barycentrics)
{
  float2 uv = getInterpolatedVertexTexCoord(renderPrim, texInfo.texCoord, indices, barycentrics);
  uv        = applyTextureTransform(texInfo, uv);
  return allImages[NonUniformResourceIndex(texInfo.index)].SampleLevel(allSamplers[NonUniformResourceIndex(texInfo.samplerIndex)],
                                                                       uv, 0.0f);
}

// A surface's roughness factor and metallic factor times its texture's, at a point of its triangle
// `indices`: what decides whether it is a clear crossing (CLEAR_CROSSING_ROUGHNESS). Read as shadow
// rays read textures (sampleShadowTexture, the top level), for the shadow ray and the path's vertex
// alike, so the two decide the same texel by texel and the light behind is counted once.
float2 crossingRoughnessMetallic(GltfShadeMaterial mat, GltfRenderPrimitive renderPrim, uint3 indices, float3 barycentrics)
{
  float2 roughnessMetallic = float2(mat.pbrRoughnessFactor, mat.pbrMetallicFactor);
  if(isTexturePresent(mat.pbrMetallicRoughnessTexture))
    roughnessMetallic *= sampleShadowTexture(renderPrim, pushConst.gltfScene->textureInfos[mat.pbrMetallicRoughnessTexture], indices, barycentrics).gb;
  return roughnessMetallic;
}

// A triangle's geometric normal in world space, unit: what a straight-through crossing's angle is read
// against (getShadowTransmission, dlssPaneTint)
float3 triangleWorldNormal(GltfRenderPrimitive renderPrim, uint3 indices, float4x3 worldToObject)
{
  float3 v0     = getVertexPosition(renderPrim, indices.x);
  float3 v1     = getVertexPosition(renderPrim, indices.y);
  float3 v2     = getVertexPosition(renderPrim, indices.z);
  float3 normal = normalize(cross(v1 - v0, v2 - v0));
  return normalize(float3(mul(worldToObject, normal).xyz));
}

//-----------------------------------------------------------------------
// Calculate the transmission of a ray through a surface. The medium behind the surface is the
// caller's to apply (shadowMediumTransmittance); crossing a volume boundary flips `isInside`, and
// entering one sets `extinction` to the medium the ray travels through next.
//-----------------------------------------------------------------------
float3 getShadowTransmission(GltfRenderNode      renderNode,
                             GltfRenderPrimitive renderPrim,
                             int                 triangleID,
                             float3              barycentrics,
                             float4x3            worldToObject,
                             float3              rayDirection,
                             inout bool          isInside,
                             inout float3        extinction)
{
#if !GLTF_USE_TRANSMISSION
  return float3(0.0);
#else
  // Straight-through shadow transmission ignores refraction: exact through a thin-walled smooth
  // surface, an approximation through a thick one. The path's own ray crosses the same surfaces as a
  // null event for MIS, so the light behind them is counted once. When disabled the surface is
  // opaque to shadow rays; stochastic alpha in the callers is unaffected.
  if(!hasFlag(pushConst.flags, PathtracerFlags::ePtShadowTransmission))
    return float3(0.0);

  uint               matIndex  = max(0, renderNode.materialID);
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  GltfShadeMaterial  mat       = materials[matIndex];
  GltfTextureInfo*   texInfos  = pushConst.gltfScene->textureInfos;

  // Textures only scale the factors down, so a low factor is final without sampling.
  float tFactor = mat.transmissionFactor;
  if(tFactor <= MIN_TRANSMISSION)
  {
    return float3(0.0);
  }

  uint3 indices = getTriangleIndices(renderPrim, triangleID);

  // From here on, follow evaluateMaterial texel by texel, so the shadow ray agrees with the surface.
  if(isTexturePresent(mat.transmissionTexture))
    tFactor *= sampleShadowTexture(renderPrim, texInfos[mat.transmissionTexture], indices, barycentrics).r;

  // thicknessFactor alone selects thin-walled vs. volume; the thickness texture is a rasterizer
  // stand-in for the path length, which a traced ray measures (hitT).
  float thickness = 0.0;
#if GLTF_USE_VOLUME
  thickness = mat.thicknessFactor;
#endif

#if GLTF_USE_SCATTER
  // The preview flag shades a volumetric scatter material as thin-walled, so its shadow must too:
  // Beer-Lambert through the measured medium would blacken a lobe the camera path never enters.
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtScatterAsThin) && mat.scatterStrengthFactor > 0.0)
    thickness = 0.0;
  // Volumetric scatter is not a window. A shadow ray that hits the shell from outside stops; one
  // already in the medium (the walk's next-event connection) leaves it carrying only the
  // Beer-Lambert the caller applied over its segment: tinting it by the base colour, Fresnel and
  // roughness was a second colour on top of the walk.
  if(thickness > 0.0 && mat.scatterStrengthFactor > 0.0)
  {
    if(!isInside)
      return float3(0.0);
    isInside = false;
    return float3(1.0);
  }
  // Thin-walled KHR_materials_scatter turns `scatterStrength` of the transmission into a diffuse
  // lobe (see evaluateMaterial), which a straight-through shadow ray must not pass. Nor its specular
  // rest: a path's ray through such a surface is a real vertex (no clear crossing), so light behind
  // it is the BSDF ray's.
  if(thickness <= 0.0 && mat.scatterStrengthFactor > 0.0)
    return float3(0.0);
#endif

  if(tFactor <= MIN_TRANSMISSION)
  {
    return float3(0.0);
  }

  // Only a smooth surface is straight-through (CLEAR_CROSSING_ROUGHNESS), and only what is not metal
  const float2 roughnessMetallic = crossingRoughnessMetallic(mat, renderPrim, indices, barycentrics);
  if(!isClearCrossing(roughnessMetallic.x))
    return float3(0.0);
  const float metallic = roughnessMetallic.y;

  const float3 normal = triangleWorldNormal(renderPrim, indices, worldToObject);

  float cosTheta = abs(dot(rayDirection, normal));
#if GLTF_USE_IOR
  const float ior = mat.ior;
#else
  const float ior = 1.5F;
#endif
  // A pane reflects at both its faces (FV_materials_pane), as its BSDF does (plate_fresnel)
  float fresnel = (mat.plate > 0.0F && thickness <= 0.0) ? plate_fresnel(ior, cosTheta) : schlickFresnel(ior, cosTheta);
  // What the surface reflects, as the BSDF has it: KHR_materials_specular weighs Fresnel (a cornea
  // under the eye's tear film reflects none), and a clearcoat and second lobe reflect their shares over that.
#if GLTF_USE_SPECULAR
  fresnel *= saturate(mat.specularFactor * max(mat.specularColorFactor.x, max(mat.specularColorFactor.y, mat.specularColorFactor.z)));
#endif
#if GLTF_USE_CLEARCOAT
  fresnel = 1.0F - (1.0F - fresnel) * (1.0F - mat.clearcoatFactor * schlickFresnel(1.5F, cosTheta)) * (1.0F - mat.specular2Factor * schlickFresnel(1.5F, cosTheta));
#endif

  // a pane's colour deepens at a slant, as its BSDF's does (bsdfThinTintAtSlant)
  const float3 colour = thickness <= 0.0 ? bsdfThinTintAtSlant(mat.pbrBaseColorFactor.rgb, ior, cosTheta) : mat.pbrBaseColorFactor.rgb;
  float3 currentTransmission = tFactor * (1.0F - metallic) * colour;
  currentTransmission *= (1.0F - fresnel);

#if GLTF_USE_VOLUME
  if(thickness > 0.0)
  {
    if(!isInside)
    {
      // The TOTAL extinction sigma_t = sigma_a + sigma_s: the out-scattering portion is already
      // included, so the scatter coefficient must not be added on top (that would double-count it
      // and over-darken the ray). The same call as the path's medium (makeVolumeMedium), so the
      // shadow ray sees the medium the random walk does. CPU sanitizes attenuationDistance to
      // FLT_MAX for the spec-invalid value 0; dividing by FLT_MAX gives ~0 (= no attenuation).
      extinction = volumeExtinctionCoefficient(mat.attenuationColor, mat.attenuationDistance);
    }
    isInside = !isInside;
  }
#endif

  return currentTransmission;
#endif
}

// FV_materials_eye: where a ray goes on through a tear film it just crossed. Entering through the
// front face it bends into the eye's chamber, which is what shows the iris where it appears to be.
// The surface stays thin-walled for everything else, and the eye has no medium to track: a ray leaving
// through the back face, and the shadow rays, go straight (getShadowTransmission). So no light is lost
// to total internal reflection or gained without radiance's n^2, and a lit iris is as bright as its
// map says; what that leaves out is the caustic a bare cornea focuses on the far side of the iris.
float3 rayIntoEyeChamber(float3 dir, float3 N, HitState hit, GltfShadeMaterial* material)
{
#if GLTF_USE_TRANSMISSION
  if(hit.frontFace && material.chamberIor > 0.0F)
  {
    const float3 bent = refract(dir, dot(N, dir) < 0.0F ? N : -N, 1.0F / material.chamberIor);
    // A shading normal can lean past a grazing ray: it has to stay on the far side of the surface
    if(dot(bent, hit.geonrm) * dot(dir, hit.geonrm) > 0.0F)
      return bent;
  }
#endif
  return dir;
}

#if GLTF_USE_VOLUME
// Whether a surface of `material` bounds a medium a path crosses into (the pt.isInside toggle): a
// thickness, and a transmission this shader evaluates (as in evaluateMaterial). The factors decide, not
// their textured values at a hit: a texel with no transmission (a logo on glass) is still the medium's
// wall, and passing it would take the far wall, met from behind, for the inside (upstream 10f2de0).
bool surfaceBoundsMedium(GltfShadeMaterial* material)
{
  bool transmissive = false;
#if GLTF_USE_TRANSMISSION
  transmissive = transmissive || material.transmissionFactor > 0.0F;
#endif
#if GLTF_USE_DIFFUSE_TRANSMISSION
  transmissive = transmissive || material.diffuseTransmissionFactor > 0.0F;
#endif
  return material.thicknessFactor > 0.0F && transmissive;
}
#endif

// Beer-Lambert transmittance of a shadow-ray segment: every segment travelled inside a medium,
// whatever ends it -- a boundary, another surface, or the light itself.
float3 shadowMediumTransmittance(bool isInside, float3 extinction, float segmentLength)
{
  return isInside ? exp(-segmentLength * extinction) : float3(1.0);
}

// The last segment, from the last boundary (or the origin) to the end of a shadow ray that ends
// inside a medium: a light in a fog, or a surface and its light in the same medium. A ray to
// infinity cannot end inside a closed medium; one that thinks it does crossed an open mesh, and is
// left unattenuated rather than black.
float3 shadowTailTransmittance(RayDesc ray, bool isInside, float3 extinction, float lastHitT)
{
  return shadowMediumTransmittance(isInside && ray.TMax < INFINITE, extinction, ray.TMax - lastHitT);
}

// Whether a shadow ray crossing this surface enters or leaves a medium (getShadowTransmission's
// thickness test): the rest of the ray then travels through something else.
bool shadowSurfaceBoundsMedium(GltfRenderNode renderNode)
{
#if GLTF_USE_TRANSMISSION && GLTF_USE_VOLUME
  if(!hasFlag(pushConst.flags, PathtracerFlags::ePtShadowTransmission))
    return false;
  GltfShadeMaterial* materials = pushConst.gltfScene->materials;
  const uint         matIndex  = max(0, renderNode.materialID);
#if GLTF_USE_SCATTER
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtScatterAsThin) && materials[matIndex].scatterStrengthFactor > 0.0)
    return false;
#endif
  return materials[matIndex].thicknessFactor > 0.0;
#else
  return false;
#endif
}

// Below this a shadow ray's transmission is rouletted rather than carried on
static const float SHADOW_ROULETTE_BELOW = 0.05F;

// One surface a shadow ray meets: the medium segment before it, then what the surface lets
// through. A surface that only filters the light (alpha, thin glass) passes its expected
// transmission, (1 - opacity) + opacity * T, exact and noise-free: the stochastic test made lash
// and hair-card shadows noisy in stills and froze them into a stipple on DLSS frames (alphaHashU).
// One that bounds a medium is either crossed or not, as the rest of the ray depends on it, so it
// keeps the stochastic test. Returns false once the ray is blocked.
bool shadowCrossSurface(GltfRenderNode      renderNode,
                        GltfRenderPrimitive renderPrim,
                        uint                instanceID,
                        int                 triangleID,
                        float3              barycentrics,
                        float4x3            worldToObject,
                        float3              rayDirection,
                        float               hitT,
                        inout float3        transmission,
                        inout bool          isInside,
                        inout float3        extinction,
                        inout float         prevHitT,
                        inout uint          seed)
{
  // A planet's lake or river: its surface is the water's, crossed where the ray leaves the water the
  // path is in (waterShadowTransmittance), not here
  if(worldWaterIs(pushConst.frameInfo, renderNode.materialID))
    return true;
  const float opacity = getOpacity(renderNode, renderPrim, triangleID, barycentrics, mul(float4(rayDirection, 0.0F), worldToObject).xyz,
                                   cutoutFootprint(g_traceConeWidth, hitT));
  if(opacity <= 0.0F)
    return true;
  const bool boundsMedium = shadowSurfaceBoundsMedium(renderNode);
  if(boundsMedium && stochasticOpacityU(instanceID, uint(triangleID), barycentrics, seed) >= opacity)
    return true;

  // The medium changes only at a boundary, so the segment travelled in it is charged there, from
  // the boundary before. Candidates are not guaranteed to arrive in spatial order: abs() keeps one
  // that comes back out of order from zeroing the segment (exact for a single convex crossing), and
  // charging only at boundaries keeps that approximation off the surfaces in between. A lash card
  // met before the skin's exit would otherwise charge the skin's extinction past the exit.
  if(boundsMedium)
  {
    transmission *= shadowMediumTransmittance(isInside, extinction, abs(hitT - prevHitT));
    prevHitT = hitT;
  }
  const float3 surface =
      getShadowTransmission(renderNode, renderPrim, triangleID, barycentrics, worldToObject, rayDirection, isInside, extinction);
  transmission *= boundsMedium ? surface : (1.0F - opacity) + opacity * surface;

  // Russian roulette instead of a cut: a ray through many faint layers is still unbiased
  const float largest = max(transmission.x, max(transmission.y, transmission.z));
  if(largest >= SHADOW_ROULETTE_BELOW)
    return true;
  if(largest <= 0.0F || rand(seed) * SHADOW_ROULETTE_BELOW >= largest)
  {
    transmission = float3(0.0F);
    return false;
  }
  transmission *= SHADOW_ROULETTE_BELOW / largest;
  return true;
}


//-----------------------------------------------------------------------
// Raytracer interface
//-----------------------------------------------------------------------

#include "raytracer_interface.h.slang"


//-----------------------------------------------------------------------
// Direct lighting and environment
//-----------------------------------------------------------------------

// ---- the other bodies of a planet's sky as lights (src/fv_world_light.hpp) --------------------------
//
// After the scene's lights and the sky's own sun, one a body, so the pick weighs a giant's light against
// the sun's and the lamps' as it does theirs. Scored as the sphere it is (a sphere light's estimate: a
// wide body half under a surface's horizon still lights it), sampled evenly over the cone it fills from
// the point, the sample taking the face there as it is drawn (worldBodyRadiance): a crescent's light
// comes from its lit edge and its shadows fall from there. A body the host found too dim to matter
// (SceneFrameInfo::worldBodyShine 0) has no strength, so the pick passes it over and a ray that meets it
// gathers nothing of it.

// The first of them among the punctual lights, and how many: none without a planet's sky
int worldBodyLightBase()
{
  return pushConst.gltfScene.numLights + (pushConst.frameInfo->rendererSunLight != 0 ? 1 : 0);
}

int worldBodyLightCount()
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  return (frameInfo->worldBodyCount > 0 && skyHasWorld(frameInfo)) ? min(frameInfo->worldBodyCount, WORLD_BODY_MAX) : 0;
}

// What the clouds leave of a body's light: their mean share of the sky's (no pattern of their shade)
float worldBodyCloudShare(SceneFrameInfo* frameInfo)
{
  return frameInfo->sunDisk != nullptr ? frameInfo->sunDisk->cloudSkyShare : 1.0F;
}

// Body `i` as a light at `pos` for the pick: a sphere light where it stands, its strength what it gives
// a surface facing it there (SceneFrameInfo::worldBodyShine, through the air over the point toward it
// and the clouds' share), carried as a sphere's (an illuminance E is a sphere light's colour
// E r^2 / (2 (1 - cos))). `at`: through the air at `pos`; without it, above the air.
GltfLight worldBodyAsLight(int i, float3 pos)
{
  SceneFrameInfo* frameInfo   = pushConst.frameInfo;
  const float4    place       = frameInfo->worldBodyPlace[i];
  GltfLight       light       = {};
  light.litBit                = 0u;     // the sky's: it lights everything,
  light.shadowMask            = 0xFFu;  // and everything shadows it
  light.group                 = uint(LIGHT_GROUP_SKY);
  light.type                  = LightType::eLightTypePoint;
  light.direction             = -frameInfo->worldBodyToward[i].xyz;
  light.position              = place.xyz;
  light.radius                = place.w;
  light.angularSizeOrInvRange = 0.0F;  // no range
  light.innerAngle            = 0.0F;
  light.outerAngle            = 0.0F;
  light.iesProfile            = -1;
  light.intensity             = 1.0F;
  const float3 toCentre       = place.xyz - pos;
  const float  d              = length(toCentre);
  float3       e              = frameInfo->worldBodyShine[i].xyz * worldBodySunlight(frameInfo) * frameInfo->envIntensity;
  e *= worldSunThrough(g_atmosphere, g_transmittance, skyWorldPoint(frameInfo, pos), toCentre / max(d, 1e-6F)) * worldBodyCloudShare(frameInfo);
  light.color = e * (place.w * place.w / (2.0F * max(worldBodyOneMinusCos(d, place.w), 1e-12F)));
  return light;
}

// Body `i`'s light along `dir` from `origin`, where the ray meets it `t` along: its face as drawn,
// through the air over `origin` toward it and the clouds' share, in the scene's units. What a light
// sample of it and a ray that meets it both take, so the two are one light.
float3 worldBodyLightRadiance(int i, float3 origin, float3 dir, float t)
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  return worldBodyRadiance(i, origin, dir, t, frameInfo) * frameInfo->envIntensity
         * worldSunThrough(g_atmosphere, g_transmittance, skyWorldPoint(frameInfo, origin), dir) * worldBodyCloudShare(frameInfo);
}

// Punctual lights the sampler can choose from: the scene's, plus the sky's own sun when the
// renderer is supplying one, plus a planet's other bodies. Every count and every index has to agree
// with this, or the selection pdf stops matching what was actually sampled.
int punctualLightCount()
{
  return worldBodyLightBase() + worldBodyLightCount();
}

// Light linking: the lamps that leave the surface now shaded dark, a bit each (GltfRenderNode::unlit
// of the path's last hit; 0 off a mesh: the floor, the water, the air's haze, the camera). Such a lamp
// is none to that surface: getPunctualLight gives it no strength, so the pick gives it no share, its
// sample no light, and a ray leaving the surface meets nothing of it (sizedLightHits).
static uint g_unlitLamps = 0u;

// Index into that set. The scene's lights come first, so the sky's sun is the last one.
// (a planet's bodies, past worldBodyLightBase, are lit at a point: getPunctualLightAt)
GltfLight getPunctualLight(int index)
{
  if(index >= pushConst.gltfScene.numLights)
    return makeSkySunLight(pushConst.frameInfo);

  GltfLight light = pushConst.gltfScene.lights[index];
  applySkySunLight(light, index, pushConst.frameInfo);  // no-op unless this is the marked sun
  if((light.litBit & g_unlitLamps) != 0u)
    light.intensity = 0.0F;
  return light;
}

// Index of the sky's sun in that set, or -1: the renderer's own, else the scene's marked one. It is
// the one punctual light a BSDF ray can also reach, because its disk is drawn in the sky.
int skySunPunctualIndex()
{
  if(pushConst.frameInfo->rendererSunLight != 0)
    return pushConst.gltfScene.numLights;
  return pushConst.frameInfo->sunLightIndex;
}

// A light of that set as it lights `pos`: the sky's sun past the clouds over where its light lands
// (cloudSunShare), every other light as it is. What a light sample at `pos` takes, and what its
// pick is weighed by.
GltfLight getPunctualLightAt(int index, float3 pos)
{
  if(index >= worldBodyLightBase())
    return worldBodyAsLight(index - worldBodyLightBase(), pos);
  GltfLight light = getPunctualLight(index);
  if(index == skySunPunctualIndex())
  {
    const float share = cloudSunShare(pos, pushConst.frameInfo);
    light.color *= share;
    // on a planet in the scene, through the air over the point itself (sky_world.h.slang)
    if(skyHasWorld(pushConst.frameInfo))
      light.color = worldSunLightColor(pos, pushConst.frameInfo) * share;
  }
  return light;
}

// The environment's pick estimate (light_pick.h.slang) at `pos`, 0 where there is none to sample.
// On a planet in the scene the sky's light is the place's (worldSkyLight's scale): next to nothing
// on its night side, where the pick is the moon's and the lamps'.
// `skyScale`: that scale, 1 off a planet.
float environmentPickEstimate(float3 pos, out float3 skyScale)
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  skyScale                  = float3(1.0F);
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
    return 0.0F;
  const float estimate = max(frameInfo->envPickEstimate * frameInfo->envIntensity, 0.0F);
  if(estimate > 0.0F && skyHasWorld(frameInfo))
  {
    skyScale = worldSkyLightAt(pos, frameInfo).scale;
    return estimate * max(skyScale.x, max(skyScale.y, skyScale.z));
  }
  return estimate;
}

float punctualPickEstimate(GltfLight light, float3 pos, float3 normal, bool cull)
{
  const bool directional = light.type == LightType::eLightTypeDirectional;
  return punctualLightPickEstimate(directional, light.type == LightType::eLightTypeSpot, light.position, light.direction,
                                   light.radius, max(light.color.x, max(light.color.y, light.color.z)) * light.intensity,
                                   directional ? 0.0F : light.angularSizeOrInvRange, light.innerAngle, light.outerAngle,
                                   pos, normal, cull);
}

// What a node of the light tree's cut (EmissiveGroup) gives a point (emissiveNodeEstimate)
float emissiveGroupPickEstimate(int group, float3 pos, float3 normal, bool cull)
{
  return emissiveNodeEstimate(pushConst.gltfScene.emissiveGroups[group], pos, normal, cull);
}

// What next-event estimation picks from at one vertex: the environment, the punctual lights and
// the light tree's cut (GltfScene::numEmissiveGroups) split it by their estimates. Without a tree,
// or past LIGHT_PICK_MAX_LIGHTS punctual lights, the emissive triangles take a fixed share by power
// instead (they have one estimate for all of them and no distance to put it at).
struct LightPickSet
{
  LightPick pick;
  float     restShare;    // 1 - pick.emissive: the environment's, the punctual lights' and the groups' together
  float     envEstimate;  // 0: no environment to pick
  float     total;        // the candidates' estimates summed
  int       candidates;   // the environment, the lights and the emissive groups that can light the vertex
  int       lights;       // of those, punctual lights
  bool      uniform;      // over LIGHT_PICK_MAX_LIGHTS lights: half to the environment, the lights evenly, none culled
  bool      groups;       // the light tree's cut nodes are candidates (not uniform, and emissiveTreeOn)
  // What the scoring found at the point, for the draw there (sampleLightDraw, lightDrawOf), which
  // would work it out again: on a planet, the sky's light against the origin's (worldSkyLightAt's
  // scale), where the environment has an estimate; the sky's sun's colour, where not uniform
  // (punctualLightOfPick)
  float3    skyScale;
  float3    sunColor;
};

// The punctual light `index` at the point `set` was scored at (getPunctualLightAt), the sky's sun's
// colour there as the scoring took it (cloudSunShare, worldSunLightColor: the cloud images and the air)
GltfLight punctualLightOfPick(LightPickSet set, int index, float3 pos)
{
  if(index != skySunPunctualIndex() || set.uniform)
    return getPunctualLightAt(index, pos);
  GltfLight light = getPunctualLight(index);
  light.color     = set.sunColor;
  return light;
}

// `cull`: drop the lights below the plane of `normal` (not for a vertex lit from both sides).
LightPickSet lightPickSet(float3 pos, float3 normal, bool cull)
{
  uint      noSeed = 0u;  // no number is drawn
  LightDraw none;
  return lightPickScore(pos, normal, cull, /*draw=*/false, noSeed, none);
}

// Whether next-event estimation drops the directional light `light` at a vertex that culls by `normal`:
// singleLightContribution's rule, its whole disk below the plane. The even pick (LightPickSet::uniform)
// still draws it, for nothing, so the BSDF's side must not weigh against it (sizedLightNeePdf, pick.sun).
bool directionalLightCulled(GltfLight light, float3 normal)
{
  return light.type == LightType::eLightTypeDirectional && dot(normal, -light.direction) <= -sin(0.5F * light.angularSizeOrInvRange);
}

// A light's share of the rest at this vertex, `estimate` its pick estimate there.
float punctualPickShare(LightPickSet s, float estimate)
{
  if(s.uniform)
    return (s.envEstimate > 0.0F ? 0.5F : 1.0F) / float(s.lights);
  return lightPickProbability(estimate, s.total, s.candidates);
}

//-----------------------------------------------------------------------
// Emissive-mesh area lights (next-event estimation)
//
// Emissive triangles are sampled directly and MIS-combined with BSDF sampling, mirroring the
// environment-light MIS. Selection is POWER-WEIGHTED: triangle i is chosen with probability
// proportional to (world area * selection_i), in O(1) via a Vose alias table, where selection_i
// (EmissiveTriangle::selection) is the host's weight over the area: the triangle's luminance, with
// its emitter's mean pulled toward the scene's (nvvkgltf::buildEmissiveTable). The world area
// cancels in the solid-angle pdf:
//     pdf(i) = P(select i) * dist^2 / (area_i * cos) = selection_i * dist^2 / (W * cos)
// so both MIS sides read the triangle's record and nothing else of the host's weighting. Triangles
// are stored as references, so vertices/transforms are read live here.
//-----------------------------------------------------------------------

struct EmissiveSample
{
  float3 direction;  // from the shading point toward the sampled point on the emitter
  float  distance;   // shadow-ray TMax (stops just short of the emitter surface)
  float3 radiance;   // emitted radiance at the sampled point (a textured emitter's texel)
  float  pdf;        // solid-angle pdf of the sample; 0 when the sample is invalid
#if USE_LIGHT_RIS
  float2 bary;    // the point's barycentrics b1, b2 (b0 = 1 - b1 - b2)
  float  toArea;  // the emitter's cosine over the squared distance: solid angle to area
#endif
};

// Select an emissive triangle of [first, first + n) proportional to its selection weight in O(1) via
// that range's Vose alias table. One uniform picks a bin; its fractional part chooses between that bin
// and its alias.
int selectEmissiveTriangleIn(int first, int n, float u01)
{
  float            scaled = u01 * float(n);
  int              bin    = min(int(scaled), n - 1);
  float            uf     = scaled - float(bin);  // reuse the fractional part as the second uniform
  EmissiveTriangle et     = pushConst.gltfScene.emissiveTriangles[first + bin];
  return (uf < et.aliasProb) ? first + bin : int(et.aliasIndex);
}

// Select an emissive triangle proportional to its selection weight among all of them: the one table,
// or with the light tree, a cut node by its weight, a leaf below it by weight, and then a triangle in
// it (the same distribution)
int selectEmissiveTriangle(float u01)
{
  const int groups = pushConst.gltfScene.numEmissiveGroups;
  if(groups <= 0)
    return selectEmissiveTriangleIn(0, pushConst.gltfScene.numEmissiveTriangles, u01);
  float     target = u01 * pushConst.gltfScene.emissiveTotalWeight;
  float     before = 0.0F;
  int       cut    = 0;
  for(int i = 0; i < groups; i++)
  {
    cut = i;
    if(target < before + pushConst.gltfScene.emissiveGroups[i].weight || i == groups - 1)
      break;
    before += pushConst.gltfScene.emissiveGroups[i].weight;
  }
  const float            u    = saturate((target - before) / max(pushConst.gltfScene.emissiveGroups[cut].weight, 1e-20F)) * 0.99999994F;
  const EmissiveTreeStep step = emissiveTreeDescendByWeight(pushConst.gltfScene.emissiveGroups, cut, u);
  const EmissiveGroup    leaf = pushConst.gltfScene.emissiveGroups[step.leaf];
  return selectEmissiveTriangleIn(int(leaf.first), int(leaf.count), step.u);
}

// The light tree's leaf drawn by render node `renderNodeID`; -1 for none
int emissiveLeafOf(uint renderNodeID)
{
  if(renderNodeID >= uint(pushConst.gltfScene.numEmissiveLeafOfNode))
    return -1;
  return pushConst.gltfScene.emissiveLeafOfNode[renderNodeID];
}

// The weight triangle `primitiveID` of render node `renderNodeID` is picked with among the emitters
// (EmissiveTriangle::weight), read from the emissive table the light samples were drawn from: an
// emitter's triangles sit there in order from its leaf's first. Never the material row, which a
// texture landing since may have changed before the table followed it; the two MIS sides must weigh
// with the same number. 0: not in the table, or never sampled there, so only BSDF rays reach it.
float emitterWeight(uint renderNodeID, uint primitiveID)
{
  const int leaf = emissiveLeafOf(renderNodeID);
  if(leaf < 0 || primitiveID >= pushConst.gltfScene.emissiveGroups[leaf].count)
    return 0.0F;
  return pushConst.gltfScene.emissiveTriangles[pushConst.gltfScene.emissiveGroups[leaf].first + primitiveID].weight;
}

// A triangle's area in world space, from its vertices as they are now (a skin's, a morph's): half
// the cross product sampleEmissiveTriangle normalises for its normal, so a light sample's pdf and a
// BSDF hit's are of the same area
float triangleWorldArea(GltfRenderPrimitive prim, int triangleID, float4x4 objectToWorld)
{
  const uint3  idx = getTriangleIndices(prim, triangleID);
  const float3 o0  = getVertexPosition(prim, idx.x);
  const float3 we1 = mul(float4(getVertexPosition(prim, idx.y) - o0, 0.0), objectToWorld).xyz;
  const float3 we2 = mul(float4(getVertexPosition(prim, idx.z) - o0, 0.0), objectToWorld).xyz;
  return 0.5F * length(cross(we1, we2));
}

// The light tree is a candidate in the light pick (ePtLightTree, and the scene has one); otherwise
// the emissive triangles take the one table's fixed share by power
bool emissiveTreeOn()
{
  return hasFlag(pushConst.flags, PathtracerFlags::ePtLightTree) && pushConst.gltfScene.numEmissiveGroups > 0;
}

// Power-weighted sample of emissive triangle `emissiveIndex` as seen from `shadingPos`, at the
// uniform point `u`. `totalWeight`: the weight of the triangles it was picked among (all of them,
// or its group's). `pointOnly`: where the sample lands and its pdf, not what it emits (no radiance:
// the material, its emission and opacity textures are not read), for the haze's guide.
// What a material row's own dielectric specular reflects on average, for its coat's darkening
// (bsdfCoatBaseSpecular): its factors alone, as a light sample reads no textures but the emission's.
float coatBaseSpecularOfRow(GltfShadeMaterial mat)
{
#if MAT_EXT_SPECULAR
  const float specular = mat.specularFactor;
#else
  const float specular = 1.0F;
#endif
#if MAT_EXT_IOR
  const float ior = mat.ior;
#else
  const float ior = 1.5F;
#endif
  return bsdfCoatBaseSpecular(specular, ior);
}

// -1 for an instance whose transform mirrors (negative determinant), else 1: what turns the cross
// product of a triangle's world edges back to its object normal's side, which getHitState's geometric
// normal (the inverse transpose) keeps and a hit's front face is judged by
float emitterMirror(float4x4 objectToWorld)
{
  return determinant((float3x3)objectToWorld) < 0.0F ? -1.0F : 1.0F;
}

EmissiveSample sampleEmissiveTriangle(int emissiveIndex, float3 shadingPos, float2 u, float totalWeight, bool pointOnly = false)
{
#if USE_LIGHT_RIS
  EmissiveSample es = {float3(0, 0, 1), 0.0, float3(0), 0.0, float2(0.0), 0.0};
#else
  EmissiveSample es = {float3(0, 0, 1), 0.0, float3(0), 0.0};
#endif

  EmissiveTriangle    et   = pushConst.gltfScene.emissiveTriangles[emissiveIndex];
  GltfRenderNode      node = pushConst.gltfScene.renderNodes[et.renderNodeID];
  GltfRenderPrimitive prim = pushConst.gltfScene.renderPrimitives[et.renderPrimID];
  uint3               idx  = getTriangleIndices(prim, int(et.triangleID));
  const float3        o0   = getVertexPosition(prim, idx.x);
  const float3        o1   = getVertexPosition(prim, idx.y);
  const float3        o2   = getVertexPosition(prim, idx.z);

  // Uniform barycentric sample over the triangle area, placed as getHitState places a hit
  const float  su0      = sqrt(u.x);
  const float  b1       = 1.0 - su0;
  const float  b2       = u.y * su0;
  const float3 bary     = float3(1.0 - b1 - b2, b1, b2);
  const float3 lightPos = mul(float4(o0 * bary.x + o1 * bary.y + o2 * bary.z, 1.0), node.objectToWorld).xyz;

  float3 toLight = lightPos - shadingPos;
  float  dist2   = dot(toLight, toLight);
  if(dist2 <= 1e-12)
    return es;
  float  dist = sqrt(dist2);
  float3 dir  = toLight / dist;

  const float3 we1     = mul(float4(o1 - o0, 0.0), node.objectToWorld).xyz;
  const float3 we2     = mul(float4(o2 - o0, 0.0), node.objectToWorld).xyz;
  // the side it emits from is its object normal's, carried as getHitState carries a hit's: a
  // mirroring instance turns the cross product of its world edges the other way
  float3       ng      = cross(we1, we2) * emitterMirror(node.objectToWorld);
  float        twoArea = length(ng);
  if(twoArea <= 1e-12)
    return es;  // degenerate triangle
  float3 lightN = ng / twoArea;

  float cosLight = dot(lightN, -dir);
  if(et.doubleSided != 0)
    cosLight = abs(cosLight);
  if(cosLight <= 1e-6)
    return es;  // one-sided emitter facing away, or grazing

  float wtot = totalWeight;
  if(wtot <= 0.0)
    return es;

  es.direction = dir;
#if USE_LIGHT_RIS
  es.bary   = float2(b1, b2);
  es.toArea = cosLight / dist2;
#endif
  // Stop short of the emitter by no more than the rounding of the sampled point (as a hit's offset,
  // HitState::offsetDistance) and of the shadow ray's end, shadingPos + dir * distance, so the ray
  // does not hit the emitter itself. The fixed centimetre it stopped short by let light through an
  // occluder that close: a lamp's housing, a panel's backing. Half the way for a grazing emitter.
  const float3 we3          = we2 - we1;
  const float  triangleSize = sqrt(max(dot(we1, we1), max(dot(we2, we2), dot(we3, we3))));
  const float  surfaceError = triangleOffsetDistance(o0, o1, o2, bary, node.objectToWorld, lightN, triangleSize)
                             + roundingGamma(8) * (dot(abs(lightN), abs(shadingPos)) + dist);
  es.distance = max(dist - surfaceError / cosLight, 0.5F * dist);
  if(pointOnly)
  {
    es.pdf = emissiveTrianglePdf(et.weight, wtot, 0.5F * twoArea, dist2, cosLight);  // as below
    return es;
  }
  es.radiance = et.radiance;
  // A textured emitter emits its texel there; it was picked by its mean (et.radiance), which the pdf keeps
  GltfShadeMaterial* materials   = pushConst.gltfScene->materials;
  const int          materialID = max(0, node.materialID);
  if(isTexturePresent(materials[materialID].emissiveTexture))
  {
    const GltfTextureInfo texInfo = pushConst.gltfScene->textureInfos[materials[materialID].emissiveTexture];
    es.radiance = max(materials[materialID].emissiveFactor, float3(0.0F)) * sampleShadowTexture(prim, texInfo, idx, bary).rgb;
  }
  es.radiance *= bsdfCoatEmission(materials[materialID].clearcoatFactor, materials[materialID].clearcoatRoughness,
                                  materials[materialID].pbrBaseColorFactor.rgb, materials[materialID].pbrMetallicFactor,
                                  coatBaseSpecularOfRow(materials[materialID]),
                                  materials[materialID].scatterStrengthFactor > 0.0F ? 0.0F : materials[materialID].transmissionFactor,
                                  materials[materialID].pbrRoughnessFactor * materials[materialID].pbrRoughnessFactor, cosLight);
  // A ray meets a see-through surface with the probability of its opacity there (the any-hit's
  // stochastic test), and so does what a light sample takes from it. A cutout's holes (a candle
  // flame's card, a lamp's pattern) emitted to light samples alone, so a masked panel lit a floor
  // 1.9x a panel with the same holes cut (tests/render/emitter_cutout.py).
  es.radiance *= getOpacity(node, prim, int(et.triangleID), bary, mul(float4(dir, 0.0F), node.worldToObject).xyz);
  // Picked by the table's weight, then even over the triangle as it is here
  es.pdf = emissiveTrianglePdf(et.weight, wtot, 0.5F * twoArea, dist2, cosLight);
  return es;
}

// NEE solid-angle pdf (within the light technique) of sampling the hit emissive triangle in the hit
// direction: its weight in the table (EmissiveTriangle::weight), its area as it is now (`area`,
// triangleWorldArea), the geometric normal, and the weight it was picked among (`totalWeight`: all of
// them, or its group's). 0 if not a valid emitter dir.
float emitterHitSolidAnglePdf(float weight, float area, float3 geoNormal, float3 rayDir, float hitDist, float totalWeight)
{
  float wtot = totalWeight;
  if(pushConst.gltfScene.numEmissiveTriangles <= 0 || wtot <= 0.0 || !(area > 0.0))
    return 0.0;
  // No sidedness gate needed: the caller counts a one-sided emitter's front faces only (emitsThisWay),
  // exactly the side the sampler samples. abs() gives the right cosine magnitude for both one-sided
  // (front) and double-sided (either face, sampler also uses abs) emitters.
  float cosLight = abs(dot(geoNormal, rayDir));  // geonrm is pre-flipped toward the ray
  if(cosLight <= 1e-6)
    return 0.0;
  return emissiveTrianglePdf(weight, wtot, area, hitDist * hitDist, cosLight);
}

// MIS weight for a BSDF ray that landed on an emissive triangle, weighted against the emissive-NEE
// technique. Mirrors computeEnvHitMisWeight; the competing NEE pdf is the emissive triangles' pick
// at the vertex the ray left (`pick`) times the emitter's solid-angle pdf. With the light tree, the
// share of the cut node above the leaf drawn by `renderNodeID` there, as sizedLightNeePdf recovers a
// sized light's, times the walk's probability from it down to that leaf (emissiveTreeClimb).
// `weight`: the hit triangle's (emitterWeight), not its texel; 0: it is not in the light list,
// or never sampled there, and only BSDF rays reach it. 1 after a vertex that left it to its BSDF ray
// (LightPick::bsdfOnly), before the tree's share is rebuilt from the pick's point. The triangle is
// `primitiveID` of `prim` under `objectToWorld`, for its area (read only where a weight is owed).
float computeEmitterHitMisWeight(float lastSamplePdf, LightPick pick, float weight, float3 geoNormal, float3 rayDir, float hitDist,
                                 uint renderNodeID, GltfRenderPrimitive prim, int primitiveID, float4x4 objectToWorld,
                                 uint unlitOfPick)
{
  if(lastSamplePdf == DIRAC || pick.bsdfOnly || !(weight > 0.0f))
    return 1.0f;
  const float area    = triangleWorldArea(prim, primitiveID, objectToWorld);
  float emitterNeePdf = pick.emissive * emitterHitSolidAnglePdf(weight, area, geoNormal, rayDir, hitDist, pushConst.gltfScene.emissiveTotalWeight);
  if(emissiveTreeOn() && punctualLightCount() <= LIGHT_PICK_MAX_LIGHTS)
  {
    const int leaf = emissiveLeafOf(renderNodeID);
    if(leaf < 0)
      return 1.0f;
    const bool             cull  = any(pick.normal != float3(0.0F));
    const EmissiveTreeWalk climb = emissiveTreeClimb(pushConst.gltfScene.emissiveGroups, leaf, pick.pos, pick.normal, cull);
    // the pick as that vertex made it: among its lamps (light linking), not those of the emitter met here
    const uint             unlitHere = g_unlitLamps;
    g_unlitLamps                     = unlitOfPick;
    const LightPickSet     set       = lightPickSet(pick.pos, pick.normal, cull);
    g_unlitLamps                     = unlitHere;
    const float            share = set.restShare * climb.prob
                        * lightPickProbability(emissiveGroupPickEstimate(climb.leaf, pick.pos, pick.normal, cull), set.total, set.candidates);
    emitterNeePdf = share
                    * emitterHitSolidAnglePdf(weight, area, geoNormal, rayDir, hitDist, pushConst.gltfScene.emissiveGroups[leaf].weight);
  }
  return misBsdfWeight(lastSamplePdf, emitterNeePdf, pushConst.frameInfo->estimator);
}

// A light sample that is none: pdf 0, nothing to add
DirectLight noDirectLight()
{
  DirectLight directLight;
  directLight.direction       = float3(0.0f, 0.0f, 1.0f);
  directLight.pdf             = 0.0f;
  directLight.distance        = INFINITE;
  directLight.radianceOverPdf = float3(0.0f);
  directLight.punctual        = false;
  directLight.group           = uint(LIGHT_GROUP_SKY);
  directLight.shadowMask      = 0xFFu;
  directLight.pick            = {0.0F, 0.0F, 0.0F, float3(0.0F), float3(0.0F), false};
#if USE_LIGHT_RIS
  directLight.reuseKind  = LIGHT_REUSE_NONE;
  directLight.reuseIndex = 0u;
  directLight.reuseUv    = float2(0.0F);
  directLight.toMeasure  = 1.0F;
#endif
  return directLight;
}

// Where a draw `u` of the light pick lands (lightDrawOf): which kind of light, and which one
static const int LIGHT_DRAW_NONE     = 0;  // nothing can light the point
static const int LIGHT_DRAW_EMISSIVE = 1;  // the emissive triangles' table (no light tree)
static const int LIGHT_DRAW_ENV      = 2;
static const int LIGHT_DRAW_PUNCTUAL = 3;
static const int LIGHT_DRAW_GROUP    = 4;  // a node of the light tree's cut

struct LightDraw
{
  int   kind;
  int   index;  // the punctual light, or the cut's node
  float share;  // its share of the rest (LightPickSet::restShare)
  float rest;   // a node's: what is left of `u` in its share, in [0, 1), for the walk down the tree
};

// The walk over the punctual lights' and the cut's shares, kept between draws so that draws of
// rising `u` from one pick (the haze's candidates, hazeCameraSegment) walk the lights once between
// them: each goes on from where the last stopped. A fresh one for every draw that is on its own.
struct LightDrawWalk
{
  float end;         // where the last light or node walked past ends, over the rest
  float lastShare;   // the last light's share
  float groupShare;  // the last node's
  float groupStart;  // where the last node starts
  int   light;       // the next punctual light to walk
  int   group;       // the next node
  int   lastLight;   // the last light walked past that can light the point; -1: none
  int   lastGroup;   // likewise of the nodes
};

LightDrawWalk lightDrawWalk(LightPickSet set)
{
  LightDrawWalk w;
  w.end        = set.restShare > 0.0F ? set.pick.env / set.restShare : 0.0F;  // past the environment's share
  w.lastShare  = 0.0F;
  w.groupShare = 0.0F;
  w.groupStart = 0.0F;
  w.light      = 0;
  w.group      = 0;
  w.lastLight  = -1;
  w.lastGroup  = -1;
  return w;
}

LightDraw lightDraw(int kind, int index, float share, float rest)
{
  LightDraw d;
  d.kind  = kind;
  d.index = index;
  d.share = share;
  d.rest  = rest;
  return d;
}

// Where `u` in [0, 1) lands in the pick `set` scored at `pos` (lightPickSet), the walk going on from
// `walk`: `u` no lower than the last draw's on it.
LightDraw lightDrawOf(LightPickSet set, float3 pos, float3 normal, bool bothSides, float u, inout LightDrawWalk walk)
{
  if(set.pick.emissive > 0.0f && (u < set.pick.emissive || set.candidates == 0))
    return lightDraw(LIGHT_DRAW_EMISSIVE, -1, 0.0F, 0.0F);
  u = min((u - set.pick.emissive) / set.restShare, 0.99999994f);  // the rest, stretched back over [0, 1)
  if(u < set.pick.env / set.restShare)
    return lightDraw(LIGHT_DRAW_ENV, -1, 0.0F, 0.0F);

  // A punctual light: walk the lights' shares past the environment's to the one `u` falls in. The
  // last light that can light the point catches what rounding leaves over.
  if(walk.lastGroup < 0)
  {
    if(walk.lastLight >= 0 && u < walk.end)
      return lightDraw(LIGHT_DRAW_PUNCTUAL, walk.lastLight, walk.lastShare, 0.0F);  // the last draw's light
    const int numPunctual = punctualLightCount();
    for(; walk.light < numPunctual; walk.light++)
    {
      const float p = punctualPickShare(set, set.uniform ? 1.0f : punctualPickEstimate(punctualLightOfPick(set, walk.light, pos), pos, normal, !bothSides));
      if(p <= 0.0f)
        continue;
      walk.lastLight = walk.light;
      walk.lastShare = p;
      walk.end += p;
      if(u < walk.end)
      {
        walk.light++;
        return lightDraw(LIGHT_DRAW_PUNCTUAL, walk.lastLight, p, 0.0F);
      }
    }
  }
  // A node of the light tree's cut past the lights (the last that can light the point catches what
  // rounding leaves over), and what is left of `u` for the walk down from it
  if(set.groups)
  {
    if(walk.lastGroup < 0 || !(u < walk.end))
      for(; walk.group < pushConst.gltfScene.numEmissiveGroups; walk.group++)
      {
        const float p = lightPickProbability(emissiveGroupPickEstimate(walk.group, pos, normal, !bothSides), set.total, set.candidates);
        if(p <= 0.0f)
          continue;
        walk.lastGroup  = walk.group;
        walk.groupShare = p;
        walk.groupStart = walk.end;
        walk.end += p;
        if(u < walk.end)
        {
          walk.group++;
          break;
        }
      }
    if(walk.lastGroup >= 0)
      return lightDraw(LIGHT_DRAW_GROUP, walk.lastGroup, walk.groupShare,
                       saturate((u - walk.groupStart) / walk.groupShare) * 0.99999994F);
  }
  if(walk.lastLight >= 0)
    return lightDraw(LIGHT_DRAW_PUNCTUAL, walk.lastLight, walk.lastShare, 0.0F);
  return lightDraw(LIGHT_DRAW_NONE, -1, 0.0F, 0.0F);
}

// lightPickSet and, with `draw`, one draw of it in a single pass over the lights, for a draw on its
// own of random numbers from `seed` (sampleLights' on DLSS frames and where a still's tree is on, the
// haze's guide, and its scatter point's one candidate): while it scores, two reservoirs keep a
// candidate, one with the chance of its estimate, one evenly, and the
// pick's defensive mixture takes one of the two (LIGHT_PICK_DEFENSIVE evenly), so each light is
// drawn with exactly its lightPickProbability, as lightDrawOf draws it. Without lightDrawOf's walk:
// a second pass over the lights, which a warp pays to the end for the thread that walks furthest (on
// 7TEST's 64 cut nodes ~10 ms of the haze's 27 at 4K). Other numbers than lightDrawOf's, so other
// noise of the same kind. Over LIGHT_PICK_MAX_LIGHTS lights (the even pick) it walks as lightDrawOf.
// Without `draw` it is lightPickSet: the same scoring, no number drawn, `drawn` none. One body for
// both, so a caller that does either (sampleLights, the haze's candidates) has the pass over the
// lights inlined once: the driver inlines every call, and the path tracer's build is most of its
// time in such copies (2026-11-07).
LightPickSet lightPickScore(float3 pos, float3 normal, bool cull, bool draw, inout uint seed, out LightDraw drawn)
{
  LightPickSet s;
  const int numPunctual = punctualLightCount();
  const int sunIndex    = skySunPunctualIndex();
  s.envEstimate         = environmentPickEstimate(pos, s.skyScale);
  s.sunColor            = float3(0.0F);
  s.uniform             = numPunctual > LIGHT_PICK_MAX_LIGHTS;
  s.total               = s.envEstimate;
  s.lights              = 0;
  float sunEstimate     = 0.0F;
  s.groups              = !s.uniform && emissiveTreeOn();
  int emitters          = 0;
  // the draw's reservoirs (PickReservoirs), over the candidates as they are scored: ids are the
  // punctual lights' indices, the cut's nodes' past them, the environment's -2
  PickReservoirs drawing = pickReservoirs();
  if(draw && s.envEstimate > 0.0F)
    drawing = pickReservoirsTake(drawing, -2, s.envEstimate, 0.0F);
  if(s.uniform)
    s.lights = numPunctual;
  else
  {
    for(int i = 0; i < numPunctual; i++)
    {
      const GltfLight light = getPunctualLightAt(i, pos);
      const float     e     = punctualPickEstimate(light, pos, normal, cull);
      if(e > 0.0F)
      {
        s.total += e;
        s.lights++;
        if(draw)
          drawing = pickReservoirsTake(drawing, i, e, min(rand(seed), 0.99999994F));
      }
      if(i == sunIndex)
      {
        sunEstimate = e;
        s.sunColor  = light.color;
      }
    }
  }
  if(s.groups)
    for(int g = 0; g < pushConst.gltfScene.numEmissiveGroups; g++)
    {
      const float e = emissiveGroupPickEstimate(g, pos, normal, cull);
      if(e > 0.0F)
      {
        s.total += e;
        emitters++;
        if(draw)
          drawing = pickReservoirsTake(drawing, numPunctual + g, e, min(rand(seed), 0.99999994F));
      }
    }
  const bool hasEnv = s.envEstimate > 0.0F;
  s.candidates      = s.lights + emitters + (hasEnv ? 1 : 0);

  // Each kind present gets as much as the emissive triangles: a half beside one, a third beside both
  const int kinds = (hasEnv ? 1 : 0) + (s.lights > 0 ? 1 : 0);
  s.pick.emissive = (!s.groups && pushConst.gltfScene.numEmissiveTriangles > 0) ? 1.0F / float(1 + kinds) : 0.0F;
  s.restShare     = 1.0F - s.pick.emissive;
  s.pick.pos      = pos;
  s.pick.normal   = cull ? normal : float3(0.0F);
  s.pick.bsdfOnly = false;

  if(s.uniform)
  {
    const float envShare = hasEnv ? 0.5F : 0.0F;
    s.pick.env           = s.restShare * envShare;
    // (a sun below the plane is drawn but gives nothing: no share for the BSDF's side to weigh against)
    const bool sunCulled = sunIndex >= 0 && cull && directionalLightCulled(getPunctualLight(sunIndex), normal);
    s.pick.sun           = (sunIndex >= 0 && !sunCulled) ? s.restShare * (1.0F - envShare) / float(numPunctual) : 0.0F;
  }
  else
  {
    s.pick.env = s.restShare * lightPickProbability(s.envEstimate, s.total, s.candidates);
    s.pick.sun = s.restShare * lightPickProbability(sunEstimate, s.total, s.candidates);
  }

  drawn = lightDraw(LIGHT_DRAW_NONE, -1, 0.0F, 0.0F);
  if(!draw || (s.pick.emissive <= 0.0F && s.candidates == 0))
    return s;  // no draw asked for, or nothing can light this point
  const float u = min(rand(seed), 0.99999994F);
  if(s.uniform)
  {
    LightDrawWalk walk = lightDrawWalk(s);
    drawn              = lightDrawOf(s, pos, normal, !cull, u, walk);
    return s;
  }
  if(s.pick.emissive > 0.0F && (u < s.pick.emissive || s.candidates == 0))
  {
    drawn = lightDraw(LIGHT_DRAW_EMISSIVE, -1, 0.0F, 0.0F);
    return s;
  }
  const bool  even  = rand(seed) < LIGHT_PICK_DEFENSIVE;
  const int   id    = pickReservoirsDrawn(drawing, even);
  const float share = lightPickProbability(pickReservoirsDrawnEstimate(drawing, even), s.total, s.candidates);
  if(id == -2)
    drawn = lightDraw(LIGHT_DRAW_ENV, -1, share, 0.0F);
  else if(id >= numPunctual)
    drawn = lightDraw(LIGHT_DRAW_GROUP, id - numPunctual, share, min(rand(seed), 0.99999994F));  // and the walk down from it
  else if(id >= 0)
    drawn = lightDraw(LIGHT_DRAW_PUNCTUAL, id, share, 0.0F);
  return s;
}

// A light sample of body `i` from `pos`, picked with `selectionPdf`: a direction even over the cone the
// body fills, its light the face's there (worldBodyLightRadiance), nothing where another body stands
// before it or the direction is under a one-sided surface. Its pdf is the pick's over the cone's solid
// angle, which a ray that meets the body is weighed against (sizedLightHits); at a volume scatter none
// (DIRAC), as for every light there.
void sampleWorldBodyLight(int i, float3 pos, float3 normal, bool bothSides, bool isVolumeSample, float selectionPdf, float2 u,
                          inout DirectLight directLight)
{
  SceneFrameInfo* frameInfo = pushConst.frameInfo;
  const float4    place     = frameInfo->worldBodyPlace[i];
  const float3    toCentre  = place.xyz - pos;
  const float     d         = length(toCentre);
  const float3    w         = toCentre / max(d, 1e-6F);
  const float     omc       = worldBodyOneMinusCos(d, place.w);
  const float     down      = u.x * omc;  // 1 - cos, even over the cap
  const float     sinT      = sqrt(max(down * (2.0F - down), 0.0F));
  const float     phi       = M_TWO_PI * u.y;
  const float3    tu        = normalize(abs(w.x) < 0.9F ? cross(w, float3(1.0F, 0.0F, 0.0F)) : cross(w, float3(0.0F, 0.0F, 1.0F)));
  const float3    tv        = cross(w, tu);
  const float3    dir       = normalize(tu * (sinT * cos(phi)) + tv * (sinT * sin(phi)) + w * (1.0F - down));
  const float     solidAngle = M_TWO_PI * omc;
  directLight.direction       = dir;
  directLight.distance        = INFINITE;
  directLight.punctual        = true;  // a direction: the cornea bends it as the sun's
  directLight.group           = uint(LIGHT_GROUP_SKY);
  directLight.shadowMask      = 0xFFu;
  directLight.pdf             = isVolumeSample ? DIRAC : selectionPdf / solidAngle;
  directLight.radianceOverPdf = float3(0.0F);
  if(!bothSides && dot(dir, normal) <= 0.0F)
    return;
  float     t     = INFINITE;
  const int first = worldBodyAlong(pos, dir, INFINITE, frameInfo, t);
  if(first != i)
    return;  // another body before it, or past its edge by a rounding
  directLight.radianceOverPdf = worldBodyLightRadiance(i, pos, dir, t) * (solidAngle / selectionPdf);
}

// sampleLights' sample of the light `draw` landed on (lightDrawOf), from the pick `set` scored at
// `pos`; the sample's numbers come from `xi` or `seed` as there. `directLight` is filled in from
// noDirectLight() and set.pick. `pointOnly`: its direction, distance and pdf, not its light
// (radianceOverPdf stays 0), with the numbers drawn as for the whole sample; a light at infinity
// is left with pdf 0 (sampleLights).
void sampleLightDraw(LightPickSet set, LightDraw draw, float3 pos, float3 normal, inout uint seed, inout DirectLight directLight,
                     bool isVolumeSample, bool bothSides, bool compensatedEnv, float4 xi, bool pointOnly = false)
{
  const bool given = xi.x >= 0.0F;

  if(draw.kind == LIGHT_DRAW_EMISSIVE)
  {
    // Emissive triangle (area light): power-weighted selection, then divide by the solid-angle pdf.
    int            tri    = selectEmissiveTriangle(given ? xi.w : rand(seed));
    float2         uTri   = given ? xi.yz : float2(0.0F);
    if(!given)
    {
      uTri.x = rand(seed);
      uTri.y = rand(seed);
    }
    EmissiveSample es     = sampleEmissiveTriangle(tri, pos, uTri, pushConst.gltfScene.emissiveTotalWeight, pointOnly);
    directLight.direction = es.direction;
    directLight.distance  = es.distance;
    if(es.pdf > 0.0)
    {
      // es.pdf already includes the power-weighted selection; fold in the emissive share.
      directLight.pdf             = set.pick.emissive * es.pdf;  // left as 0 otherwise -> caller skips NEE
      directLight.radianceOverPdf = es.radiance / directLight.pdf;
      directLight.group           = uint(LIGHT_GROUP_GLOW);
#if USE_LIGHT_RIS
      directLight.reuseKind  = LIGHT_REUSE_EMISSIVE;
      directLight.reuseIndex = uint(tri);
      directLight.reuseUv    = es.bary;
      directLight.toMeasure  = es.toArea;
#endif
    }
    return;
  }

  if(draw.kind == LIGHT_DRAW_ENV)
  {
    // One environment representation, whatever the sky is. Every EnvSystem that reaches this point
    // is a lat-long image by now: the HDR file is one, and the analytic skies are baked into one
    // (see GltfRenderer::isBakedEnvironment). eNone has no estimate and is never picked.
    float3 rand_val = given ? xi.yzw : float3(rand(seed), rand(seed), rand(seed));
    if(pointOnly)
      return;  // no point: the environment is at infinity
    // The alias table may be coarser than the image (a baked sky), so sample on its own grid.
    const uint2 samplingGrid = uint2(pushConst.frameInfo->envSamplingGridWidth, pushConst.frameInfo->envSamplingGridHeight);
    float4 radiance_pdf;
    // A Sobol point inverts the table's CDF, which keeps the points stratified over the environment;
    // the alias method's O(1) pick scatters them, fine for the independent samples of DLSS frames
    if(compensatedEnv && given)
      radiance_pdf.xyz = environmentSampleCompensatedStratified(texturesHdr[HDR_IMAGE_INDEX], envSamplingCompensated, samplingGrid,
                                                                rand_val, directLight.direction, radiance_pdf.w);
    else if(compensatedEnv)
      radiance_pdf.xyz = environmentSampleCompensated(texturesHdr[HDR_IMAGE_INDEX], envSamplingCompensated, samplingGrid,
                                                      rand_val, directLight.direction, radiance_pdf.w);
    else
      radiance_pdf = environmentSample(texturesHdr[HDR_IMAGE_INDEX], envSamplingData, samplingGrid, rand_val, directLight.direction);
    const float envPdf = radiance_pdf.w;
    if(envPdf > 0.0)
    {
      // The pdf the caller weighs against the BSDF: computeEnvHitMisWeight's on the BSDF side
      directLight.pdf             = set.pick.env * envPdf;  // left as 0 otherwise -> caller skips NEE
      directLight.radianceOverPdf = radiance_pdf.xyz * pushConst.frameInfo->envIntensity / directLight.pdf;
      directLight.direction       = quatRotate(pushConst.frameInfo->envRotation, directLight.direction);
      // On a planet in the scene the field is the origin's sky: its direction as this place's, and
      // its light scaled to the sky's here (sky_world.h.slang). A turn of the frame: the pdf stands.
      // Its scale is the scoring's (an environment drawn had an estimate, so the scoring took it).
      if(skyHasWorld(pushConst.frameInfo))
      {
        const WorldSkyLight sky   = worldSkyFrame(skyWorldPoint(pushConst.frameInfo, pos), pushConst.frameInfo->sunDirection);
        directLight.direction     = worldSkyFromField(sky, directLight.direction);
        directLight.radianceOverPdf *= set.skyScale;
      }
#if USE_LIGHT_RIS
      directLight.reuseKind = LIGHT_REUSE_ENVIRONMENT;
      directLight.reuseUv   = lightReuseOctEncode(directLight.direction);
#endif
    }
    return;
  }

  if(draw.kind == LIGHT_DRAW_GROUP)
  {
    const EmissiveTreeWalk walk = emissiveTreeDescend(pushConst.gltfScene.emissiveGroups, draw.index, pos, normal, !bothSides, draw.rest);
    if(walk.leaf < 0)
      return;  // no leaf below the cut node can light the point: this sample takes nothing
    const EmissiveGroup grp  = pushConst.gltfScene.emissiveGroups[walk.leaf];
    const int           tri  = selectEmissiveTriangleIn(int(grp.first), int(grp.count), given ? xi.w : rand(seed));
    float2              uTri = given ? xi.yz : float2(0.0F);
    if(!given)
    {
      uTri.x = rand(seed);
      uTri.y = rand(seed);
    }
    EmissiveSample es     = sampleEmissiveTriangle(tri, pos, uTri, grp.weight, pointOnly);
    directLight.direction = es.direction;
    directLight.distance  = es.distance;
    if(es.pdf > 0.0)
    {
      directLight.pdf             = set.restShare * draw.share * walk.prob * es.pdf;
      directLight.radianceOverPdf = es.radiance / directLight.pdf;
      directLight.group           = uint(LIGHT_GROUP_GLOW);
#if USE_LIGHT_RIS
      directLight.reuseKind  = LIGHT_REUSE_EMISSIVE;
      directLight.reuseIndex = uint(tri);
      directLight.reuseUv    = es.bary;
      directLight.toMeasure  = es.toArea;
#endif
    }
    return;
  }
  if(draw.kind != LIGHT_DRAW_PUNCTUAL)
    return;
  const int   lightIndex   = draw.index;
  const float selectionPdf = set.restShare * draw.share;
  if(lightIndex >= worldBodyLightBase())
  {
    sampleWorldBodyLight(lightIndex - worldBodyLightBase(), pos, normal, bothSides, isVolumeSample, selectionPdf,
                         given ? xi.yz : float2(rand(seed), rand(seed)), directLight);
    return;
  }
  const GltfLight light = punctualLightOfPick(set, lightIndex, pos);

  // singleLightContribution() drops any punctual light below the hemisphere of the normal it
  // is given. When the shading point is lit from both sides, hand it a normal pointing at the
  // light so nothing is rejected; the BSDF (or phase function) decides what the light does.
  float3 cullNormal = normal;
  if(bothSides)
  {
    cullNormal = (light.type == LightType::eLightTypeDirectional) ? -light.direction : normalize(light.position - pos);
  }
  LightContrib contrib = singleLightContribution(light, pos, cullNormal, given ? xi.yz : float2(rand(seed), rand(seed)));
  if(!pointOnly)
    contrib.intensity *= evalIesFactor(pushConst.gltfScene, light, pos);  // EXT_lights_ies

  directLight.direction       = -contrib.incidentVector;
  directLight.distance        = contrib.distance;
  directLight.radianceOverPdf = contrib.intensity / selectionPdf;
  directLight.punctual        = true;
  directLight.group           = light.group;
  directLight.shadowMask      = light.shadowMask;
  // A sphere's sample ends on the sphere: the cone reaches its silhouette, where the centre's
  // distance runs past the light into whatever is behind it
  if(light.type != LightType::eLightTypeDirectional && light.radius > 0.0F)
    directLight.distance = sphereLightSampleDistance(pos, directLight.direction, light.position, light.radius);

  // A sized light's cone sample carries its pdf: a BSDF ray can hit the light too (sizedLightHits),
  // weighed against this with sizedLightNeePdf. The sky's sun is the sky's disk, which a BSDF ray
  // sees on escape: skySunNeePdf() gives computeSkySunHitMisWeight() the same pdf from `pick.sun`.
  // A point is DIRAC: no BSDF ray reaches it, so this is its only technique, of weight 1. So is
  // every light at a volume scatter, whose phase-sampled ray gathers no light (sizedLightHits), and a
  // sphere light at a point inside it, which no BSDF ray can enter (sphereLightHitDistance).
  const float sunSolidAngle = (lightIndex == skySunPunctualIndex()) ? skySunSolidAngle(pushConst.frameInfo) : 0.0F;
  const float3 toLight      = light.position - pos;
  const bool   insideSphere = light.type != LightType::eLightTypeDirectional && light.radius > 0.0F
                            && dot(toLight, toLight) <= light.radius * light.radius;
  if(sunSolidAngle > 0.0F)
    directLight.pdf = selectionPdf / sunSolidAngle;
  else if(contrib.pdf != DIRAC && !isVolumeSample && !insideSphere)
    directLight.pdf = selectionPdf * contrib.pdf;
  else
    directLight.pdf = DIRAC;
}


// `normal` is used to reject punctual lights that sit below the surface's hemisphere: the pick
// gives them nothing (lightPickSet), so their share goes to the lights that can reach the point.
// `lightsFromBothSides` disables that rejection for shading points that receive light from the
// back hemisphere as well: volume scattering events, and surfaces with a diffuse transmission
// lobe (KHR_materials_diffuse_transmission, and the thin-walled mode of KHR_materials_scatter --
// a backlit leaf or sheet of paper is exactly the case those describe).
//
// `directLight.pick` is what the pick gave each light a BSDF ray can also reach, which that ray's MIS
// weight needs on the next bounce.
//
// `compensatedEnv`: a BSDF sample of this vertex is traced and weighed against this one, so the
// environment is sampled from the MIS-compensated table (EnvCompensatedCell): its bright part, the
// even rest left to the BSDF sample. Every other caller -- the last vertex, a volume scatter, the
// shadow catcher -- has no such partner and samples the whole environment.
//
// `pointOnly`: where the sample lands and nothing of its light (sampleLightDraw), the same light and
// point as the whole sample for the same numbers: the haze's guide (hazeCameraSegment).
//
// A DLSS frame's draw of numbers from `seed` picks its light as the pick is scored
// (lightPickScore drawing), with each light's own probability, so without lightDrawOf's second pass over
// the lights, and so does a still's where the light tree is on (ePtStillPickAsScored), its `xi` then
// placing the sample on the light but not picking it. The walk inverts the pick's sum, so a Sobol
// `xi.x` stays spread over the lights; on 7TEST that spread was worth less than the pass (2026-11-07:
// a still sample 21.7 -> 16.5 ms, its noise 2-11% higher, 13-16% less at equal time). With no tree,
// or past LIGHT_PICK_MAX_LIGHTS punctual lights, a still keeps the walk.
//
// Either way the light is placed by one call of sampleLightDraw: the driver inlines it whole (the
// emitters, the environment's tables, the tree's descent, the punctual lights) at every call, and a
// call in each branch made the path tracer's build some 6 s longer (2026-11-07).
//
// `set`: the pick it scored, for more draws at the same vertex (a surface's light candidates).
void sampleLightsScored(in float3        pos,
                        float3           normal,
                        in float3        worldRayDirection,
                        inout uint       seed,
                        out DirectLight  directLight,
                        out LightPickSet set,
                        in bool          isVolumeSample      = false,
                        in bool          lightsFromBothSides = false,
                        in bool          compensatedEnv      = false,
                        in float4        xi                  = float4(-1.0F),
                        in bool          pointOnly           = false)
{
  // `xi`: the sample's random numbers (x picks the light, yz place the sample, w is the
  // environment's third and the emitter triangle's pick), e.g. a Sobol point; negative: drawn from
  // `seed`, in the order they are used
  const bool given = xi.x >= 0.0F;
  directLight      = noDirectLight();

  const bool bothSides = isVolumeSample || lightsFromBothSides;
  const bool dlss      = hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss);
  const bool asScored  = dlss ? !given
                              : (hasFlag(pushConst.flags, PathtracerFlags::ePtStillPickAsScored) && emissiveTreeOn()
                                 && punctualLightCount() <= LIGHT_PICK_MAX_LIGHTS);
  LightDraw drawn;
  set              = lightPickScore(pos, normal, /*cull=*/!bothSides, /*draw=*/asScored, seed, drawn);
  directLight.pick = set.pick;
  if(set.pick.emissive <= 0.0f && set.candidates == 0)
    return;  // nothing can light this point
  if(!asScored)
  {
    // rand() can return exactly 1.0; the walk below wants [0, 1)
    float u = min(given ? xi.x : rand(seed), 0.99999994f);
    LightDrawWalk walk = lightDrawWalk(set);
    drawn              = lightDrawOf(set, pos, normal, bothSides, u, walk);
  }
  sampleLightDraw(set, drawn, pos, normal, seed, directLight, isVolumeSample, bothSides, compensatedEnv, xi, pointOnly);
}

void sampleLights(in float3       pos,
                  float3          normal,
                  in float3       worldRayDirection,
                  inout uint      seed,
                  out DirectLight directLight,
                  in bool         isVolumeSample      = false,
                  in bool         lightsFromBothSides = false,
                  in bool         compensatedEnv      = false,
                  in float4       xi                  = float4(-1.0F),
                  in bool         pointOnly           = false)
{
  LightPickSet set = {};
  sampleLightsScored(pos, normal, worldRayDirection, seed, directLight, set, isVolumeSample, lightsFromBothSides, compensatedEnv, xi, pointOnly);
}

// The pdf with which sampleLights(), at the vertex `pick` was made at, draws a direction in the
// cone of sized light `light`, of `oneMinusCos` from there: its share of the pick over the cone's
// solid angle. 0 where that vertex's pick gave it nothing.
float sizedLightNeePdf(LightPick pick, GltfLight light, float oneMinusCos)
{
  const bool         cull  = any(pick.normal != float3(0.0F));
  const LightPickSet set   = lightPickSet(pick.pos, pick.normal, cull);
  if(set.uniform && cull && directionalLightCulled(light, pick.normal))
    return 0.0F;  // the even pick draws it, but its sample gives nothing: the BSDF's ray is its only way
  const float share = punctualPickShare(set, set.uniform ? 1.0F : punctualPickEstimate(light, pick.pos, pick.normal, cull));
  return set.restShare * share / (M_TWO_PI * max(oneMinusCos, 1e-10F));
}

void sampleEnvironment(float3 direction, SceneFrameInfo* frameInfo, out float3 envColor, out float envPdf)
{
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
  {
    // No environment: contributes no radiance and cannot be importance-sampled.
    envColor = float3(0.0f);
    envPdf   = 0.0f;
    return;
  }

  // Same as the sampling branch above: by the time a ray escapes, every sky is a lat-long image.
  float3 dir = quatRotateInverse(frameInfo->envRotation, direction);
  float2 uv  = getSphericalUv(dir);
  float4 env = texturesHdr[HDR_IMAGE_INDEX].SampleLevel(uv, 0);
  envColor   = env.rgb * frameInfo->envIntensity;
  envPdf     = env.w;
}

// MIS weight for a BSDF ray that escaped to the environment, against the environment sample the
// vertex it left drew with probability `pick.env`.
// The compensated table's pdf (sampleLights' `compensatedEnv`) of world direction `direction`.
float environmentCompensatedPdfAt(float3 direction, SceneFrameInfo* frameInfo)
{
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseNoEnvironment))
    return 0.0F;
  const uint2 samplingGrid = uint2(frameInfo->envSamplingGridWidth, frameInfo->envSamplingGridHeight);
  return environmentCompensatedPdf(envSamplingCompensated, samplingGrid, quatRotateInverse(frameInfo->envRotation, direction));
}

float computeEnvHitMisWeight(float lastSamplePdf, float envPdf, LightPick pick)
{
  if(lastSamplePdf == DIRAC)
    return 1.0f;
  return bsdfHitMisWeight(lastSamplePdf, pick.env * envPdf, pick.bsdfOnly, pushConst.frameInfo->estimator);
}

// Solid-angle pdf with which sampleLights() lands on the sky's sun at a vertex that picked it with
// probability `pick.sun`: that over the disk's solid angle, exactly as it computes it. Only called
// where the disk exists, so the solid angle is not zero.
float skySunNeePdf(LightPick pick)
{
  return pick.sun / skySunSolidAngle(pushConst.frameInfo);
}

// MIS weight for a BSDF ray that escaped onto the sky's sun disk, against the sun's NEE sample.
// Never called after a delta bounce: the caller adds the disk unweighted there.
float computeSkySunHitMisWeight(float lastSamplePdf, LightPick pick)
{
  return bsdfHitMisWeight(lastSamplePdf, skySunNeePdf(pick), pick.bsdfOnly, pushConst.frameInfo->estimator);
}

#if USE_LIGHT_RIS
// The solid-angle pdf with which sampleLights, at the vertex `pick` was made at, draws a point of
// emissive triangle `et` that it sees at `cosLight` and `dist2`: its cut node's share and the walk
// down to its leaf (or the one table's share), its weight among its leaf's (or all), over the solid
// angle of the point's area. computeEmitterHitMisWeight's pdf, for a point it did not hit.
// `area`: the triangle's in world space, as it is now.
float emissiveTriangleNeePdf(LightPick pick, EmissiveTriangle et, float area, float cosLight, float dist2)
{
  if(!(cosLight > 1e-6F) || !(area > 0.0F))
    return 0.0F;
  if(emissiveTreeOn() && punctualLightCount() <= LIGHT_PICK_MAX_LIGHTS)
  {
    const int leaf = emissiveLeafOf(et.renderNodeID);
    if(leaf < 0)
      return 0.0F;
    const bool             cull  = any(pick.normal != float3(0.0F));
    const EmissiveTreeWalk climb = emissiveTreeClimb(pushConst.gltfScene.emissiveGroups, leaf, pick.pos, pick.normal, cull);
    const LightPickSet     set   = lightPickSet(pick.pos, pick.normal, cull);
    const float            share = set.restShare * climb.prob
                        * lightPickProbability(emissiveGroupPickEstimate(climb.leaf, pick.pos, pick.normal, cull), set.total, set.candidates);
    const float weight = pushConst.gltfScene.emissiveGroups[leaf].weight;
    return (weight > 0.0F) ? share * emissiveTrianglePdf(et.weight, weight, area, dist2, cosLight) : 0.0F;
  }
  const float total = pushConst.gltfScene.emissiveTotalWeight;
  return (total > 0.0F) ? pick.emissive * emissiveTrianglePdf(et.weight, total, area, dist2, cosLight) : 0.0F;
}

// A pixel's record of last frame (light_ris.h.slang) as a light sample at this vertex: the direction
// and the shadow ray's length to it, what it sends in the record's measure (radiance times the
// emitter's cosine over the squared distance for a point of an emitter, radiance for a direction), and
// the solid-angle pdf sampleLights would draw it with here, for its MIS weight. pdf 0: it gives this
// vertex nothing (gone, behind the surface, facing away), and only its M is left.
struct ReusedLight
{
  float3 direction;
  float  distance;
  float3 radiance;  // in the record's measure
  float  pdf;       // solid angle, as sampleLights'
};

ReusedLight evaluateReusedLight(LightReuseRecord r, float3 pos, float3 normal, LightPick pick, bool bothSides, bool compensatedEnv)
{
  ReusedLight l;
  l.direction = float3(0.0F, 0.0F, 1.0F);
  l.distance  = INFINITE;
  l.radiance  = float3(0.0F);
  l.pdf       = 0.0F;
  if(r.kind == LIGHT_REUSE_EMISSIVE)
  {
    if(r.index >= uint(pushConst.gltfScene.numEmissiveTriangles))
      return l;
    // as sampleEmissiveTriangle places and shades its point, at the record's barycentrics
    EmissiveTriangle    et   = pushConst.gltfScene.emissiveTriangles[r.index];
    GltfRenderNode      node = pushConst.gltfScene.renderNodes[et.renderNodeID];
    GltfRenderPrimitive prim = pushConst.gltfScene.renderPrimitives[et.renderPrimID];
    uint3               idx  = getTriangleIndices(prim, int(et.triangleID));
    const float3        o0   = getVertexPosition(prim, idx.x);
    const float3        o1   = getVertexPosition(prim, idx.y);
    const float3        o2   = getVertexPosition(prim, idx.z);
    const float3        bary = float3(1.0F - r.uv.x - r.uv.y, r.uv.x, r.uv.y);
    const float3 lightPos    = mul(float4(o0 * bary.x + o1 * bary.y + o2 * bary.z, 1.0), node.objectToWorld).xyz;
    const float3 toLight     = lightPos - pos;
    const float  dist2       = dot(toLight, toLight);
    if(dist2 <= 1e-12F)
      return l;
    const float  dist = sqrt(dist2);
    const float3 dir  = toLight / dist;
    if(!bothSides && dot(dir, normal) <= 0.0F)
      return l;
    const float3 we1     = mul(float4(o1 - o0, 0.0), node.objectToWorld).xyz;
    const float3 we2     = mul(float4(o2 - o0, 0.0), node.objectToWorld).xyz;
    const float3 ng      = cross(we1, we2) * emitterMirror(node.objectToWorld);  // as sampleEmissiveTriangle's
    const float  twoArea = length(ng);
    if(twoArea <= 1e-12F)
      return l;
    const float3 lightN   = ng / twoArea;
    float        cosLight = dot(lightN, -dir);
    if(et.doubleSided != 0)
      cosLight = abs(cosLight);
    if(cosLight <= 1e-6F)
      return l;
    const float3 we3          = we2 - we1;
    const float  triangleSize = sqrt(max(dot(we1, we1), max(dot(we2, we2), dot(we3, we3))));
    const float  surfaceError = triangleOffsetDistance(o0, o1, o2, bary, node.objectToWorld, lightN, triangleSize)
                               + roundingGamma(8) * (dot(abs(lightN), abs(pos)) + dist);
    float3                   radiance   = et.radiance;
    GltfShadeMaterial*       materials  = pushConst.gltfScene->materials;
    const int                materialID = max(0, node.materialID);
    if(isTexturePresent(materials[materialID].emissiveTexture))
    {
      const GltfTextureInfo texInfo = pushConst.gltfScene->textureInfos[materials[materialID].emissiveTexture];
      radiance = max(materials[materialID].emissiveFactor, float3(0.0F)) * sampleShadowTexture(prim, texInfo, idx, bary).rgb;
    }
    radiance *= bsdfCoatEmission(materials[materialID].clearcoatFactor, materials[materialID].clearcoatRoughness,
                                 materials[materialID].pbrBaseColorFactor.rgb, materials[materialID].pbrMetallicFactor,
                                 coatBaseSpecularOfRow(materials[materialID]),
                                 materials[materialID].scatterStrengthFactor > 0.0F ? 0.0F : materials[materialID].transmissionFactor,
                                 materials[materialID].pbrRoughnessFactor * materials[materialID].pbrRoughnessFactor, cosLight);
    radiance *= getOpacity(node, prim, int(et.triangleID), bary, mul(float4(dir, 0.0F), node.worldToObject).xyz);
    l.direction = dir;
    l.distance  = max(dist - surfaceError / cosLight, 0.5F * dist);
    l.radiance  = radiance * (cosLight / dist2);
    l.pdf       = emissiveTriangleNeePdf(pick, et, 0.5F * twoArea, cosLight, dist2);
    return l;
  }
  if(r.kind == LIGHT_REUSE_ENVIRONMENT)
  {
    const float3 dir = lightReuseOctDecode(r.uv);
    if(!bothSides && dot(dir, normal) <= 0.0F)
      return l;
    float3 envColor;
    float  envPdf;
    // on a planet in the scene, as the light sample reads the field at this place (sampleLightDraw)
    float3 fieldDir   = dir;
    float3 fieldScale = float3(1.0F);
    if(skyHasWorld(pushConst.frameInfo))
    {
      const WorldSkyLight sky = worldSkyLightAt(pos, pushConst.frameInfo);
      fieldDir                = worldSkyToField(sky, dir);
      fieldScale              = sky.scale;
    }
    sampleEnvironment(fieldDir, pushConst.frameInfo, envColor, envPdf);
    envColor *= fieldScale;
    if(compensatedEnv)
      envPdf = environmentCompensatedPdfAt(fieldDir, pushConst.frameInfo);
    l.direction = dir;
    l.radiance  = envColor;
    l.pdf       = pick.env * envPdf;
    return l;
  }
  return l;
}
#endif

//-----------------------------------------------------------------------
// Infinite plane and shadow catcher
//-----------------------------------------------------------------------

// A shadow catcher composites, as the rasterizer's does: the ray passes through the plane and sees
// exactly what it would without it -- the same background, the same camera-ray status -- darkened by
// how much of the light the plane would receive is blocked there. One next-event sample's
// visibility per pass, so the darkening converges to the occluded share of the light, sun and
// environment alike; its strength is the rasterizer's (groundCatcherStrength).
//
// Returns true: the path always continues, below the plane.
bool handleShadowCatcher(IRaytracer      raytracer,
                         HitState        hit,
                         PbrMaterial     pbrMat,
                         inout RayDesc   ray,
                         inout float3    radiance,
                         inout float3    throughput,
                         inout float     lastSamplePdf,
                         inout uint      seed,
                         bool            shadowInside,      // the catcher lies inside a medium...
                         float3          shadowExtinction,  // ...of this extinction
                         SceneFrameInfo* frameInfo)
{
  DirectLight directLight;
  sampleLights(hit.pos, pbrMat.N, ray.Direction, seed, directLight);

  float visibility = 1.0F;
  if(dot(directLight.direction, hit.nrm) > 0.0F && directLight.pdf != 0.0F && any(directLight.radianceOverPdf > 0.0F))
  {
    RayDesc shadowRay;
    shadowRay.Origin    = safeOffsetRay(hit.pos, hit.geonrm, hit.offsetDistance);
    shadowRay.Direction = directLight.direction;
    shadowRay.TMin      = 0.0;
    shadowRay.TMax      = directLight.distance;  // short of the light: an emitter is no shadow on what it lights
    const float3 shadow = raytracer.TraceShadow(shadowRay, seed, shadowInside, shadowExtinction, directLight.shadowMask);
    visibility          = (shadow.x + shadow.y + shadow.z) / 3.0F;
  }

  throughput *= 1.0F - groundCatcherStrength(frameInfo) * (1.0F - visibility);
  ray.Origin = safeOffsetRay(hit.pos, -hit.geonrm, hit.offsetDistance);
  return true;
}

// The plane fades out at the edge of its disk as the rasterizer's floor does (groundFadeWeight): a
// ray hits it with probability equal to the fade there, and otherwise passes on to whatever is behind.
bool checkInfinitePlaneIntersection(RayDesc ray, inout HitPayload payload, inout HitState hit, SceneFrameInfo* frameInfo, inout uint seed)
{
  const float intersectionDist = infinitePlaneCrossing(ray.Origin, ray.Direction, payload.hitT, frameInfo);
  if(intersectionDist < 0.0F)
    return false;
  const float3 normal = float3(0, 1, 0);

  const float3 planePos = ray.Origin + ray.Direction * intersectionDist;
  const float  fade     = groundFadeWeight(planePos, frameInfo);
  if(fade < 1.0F && rand(seed) >= fade)
    return false;

  payload.hitT  = intersectionDist;
  hit.pos       = planePos;
  hit.shadowPos = hit.pos;
  hit.nrm       = normal;
  hit.geonrm    = normal;
  hit.tangent   = float3(1, 0, 0);
  hit.bitangent = float3(0, 0, 1);
  // Intersected here, analytically, never by a traced ray: the only error is the rounding of
  // origin + direction * t
  hit.offsetDistance = roundingGamma(3) * dot(abs(normal), abs(ray.Origin) + abs(ray.Direction * payload.hitT));

  return true;
}

// The water's surface where a path's ray meets it before anything else it hit (groundWaterCrossing):
// the hit on the surface, its normal the waves' turned to face the ray, and which side the ray came
// from. Checked after the floor, which lies under the water. With a planet the water is its sea
// (world_sea.h.slang), met the same way on its sphere.
bool checkWaterIntersection(RayDesc ray, inout HitPayload payload, inout HitState hit, SceneFrameInfo* frameInfo, out bool fromAbove)
{
  fromAbove = false;
  if(worldHasSea(frameInfo))
  {
    // the sphere itself: its waves are in the material's normal (waterSurfaceMaterial), not its shape
    const Sea         sea      = worldSea(frameInfo);
    const SeaCrossing crossing = seaCrossing(sea, ray.Origin, ray.Direction, payload.hitT);
    if(crossing.t < 0.0F)
      return false;
    fromAbove           = crossing.fromAbove;
    const float3 pos    = ray.Origin + ray.Direction * crossing.t;
    const float3 up     = seaUp(sea, pos);
    const float3 normal = fromAbove ? up : -up;

    payload.hitT  = crossing.t;
    hit.pos       = pos;
    hit.shadowPos = pos;
    hit.nrm       = normal;
    hit.geonrm    = normal;
    orthonormalBasis(normal, hit.tangent, hit.bitangent);
    hit.frontFace = fromAbove;
    // as the plane's below; far round the planet a float's own rounding is the larger part
    hit.offsetDistance = 1e-4F + roundingGamma(3) * dot(abs(normal), abs(pos) + abs(pos - sea.top));
    return true;
  }
  if(!groundHasWater(frameInfo))
    return false;
  const float               level    = groundWaterLevel(frameInfo);
  const GroundWaterCrossing crossing = groundWaterCrossing(ray.Origin, ray.Direction, payload.hitT, level, groundWaterWaves(frameInfo));
  if(crossing.t < 0.0F)
    return false;
  fromAbove = crossing.fromAbove;

  float3            pos   = ray.Origin + ray.Direction * crossing.t;
  const GroundWaves waves = groundWavesAt(pos.xz, 0.0F, groundWaterWaves(frameInfo));
  pos.y                   = level + waves.height;  // on the surface, whatever the root finder left
  const float3 up         = normalize(float3(-waves.slope.slope.x, 1.0F, -waves.slope.slope.y));
  const float3 normal     = fromAbove ? up : -up;

  payload.hitT  = crossing.t;
  hit.pos       = pos;
  hit.shadowPos = pos;
  hit.nrm       = normal;
  hit.geonrm    = normal;
  orthonormalBasis(normal, hit.tangent, hit.bitangent);
  hit.frontFace = fromAbove;
  // A heightfield in floats: a tenth of a millimetre clears its rounding, and the next ray's
  // crossing test starts on the side it left to
  hit.offsetDistance = 1e-4F + roundingGamma(3) * dot(abs(normal), abs(pos));
  return true;
}

// The water's surface as a material: clear water, refracting into it from above and out of it from
// below, smooth but for what the footprint averages of its waves and ripples. `geometricNormal` is the
// hit's, which faces the ray. `inland`: a planet's lake or river, calmer than its sea.
PbrMaterial waterSurfaceMaterial(float3 pos, float3 geometricNormal, bool fromAbove, float footprint, SceneFrameInfo* frameInfo, bool inland = false)
{
  float3     up;
  float      variance;  // per axis: the slopes the footprint averages out
  const bool sea = worldHasSea(frameInfo);
  if(sea)
  {
    // a planet's sea: its swell and ripples as a normal over the sphere (no rain falls on a planet yet)
    Sea water = worldSea(frameInfo);
    if(inland)
      water.waves *= SEA_INLAND_WAVES;
    const SeaSurface surface = seaSurfaceAt(water, pos, footprint);
    up                       = surface.up;
    variance                 = surface.variance;
  }
  else
  {
    const GroundWaves waves   = groundWavesAt(pos.xz, footprint, groundWaterWaves(frameInfo));
    const GroundSlope ripples = groundRipplesAt(pos.xz, footprint, frameInfo->groundRipples);
    // and where it rains on it, the drops' rings
    float3 rings = float3(0.0F);
    if(frameInfo->rainRate > 0.0F)
      rings = rainRingsAt(pos.xz, footprint, frameInfo->rainRate * rainExposure(pos, float3(0.0F, 1.0F, 0.0F), frameInfo), frameInfo->rainTime);
    const float2 slope = waves.slope.slope + ripples.slope + rings.xy;
    up                 = normalize(float3(-slope.x, 1.0F, -slope.y));
    variance           = waves.slope.variance + ripples.variance + rings.z;
  }
  PbrMaterial mat = defaultPbrMaterial(float3(1.0F), 0.0F, 0.0F, fromAbove ? up : -up, geometricNormal);
  // The ground's waves are the surface, not a map over the flat plane. The sea's are a map over its
  // sphere, which is the face: a reflection that would leave under it is not taken, or the path would
  // go on under the water believing itself in the air.
  mat.faceSided = sea;
  // pbrMat.roughness holds alpha; the averaged-out slopes add to its square as in groundMaterial
  const float alpha = sqrt(MICROFACET_MIN_ROUGHNESS * MICROFACET_MIN_ROUGHNESS + 2.0F * variance);
  mat.roughness     = float2(max(alpha, MICROFACET_MIN_ROUGHNESS));
  // Those slopes are Gaussian, as a wind's ripples are (Cox and Munk 1954), and the variance above is
  // Beckmann's alpha: GGX's long tail of steep microfacets made far water reflect the sky up to 18
  // degrees up where it reflects 10, blurred it four times as wide, and a third darker at grazing
  mat.gaussianSlopes = true;
  mat.transmission  = 1.0F;
  mat.thickness     = 1.0F;  // a volume, so the ray bends; the water's absorption is the path's (pt.inWater)
  mat.ior1          = fromAbove ? 1.0F : GROUND_WATER_IOR;
  mat.ior2          = fromAbove ? GROUND_WATER_IOR : 1.0F;
  return mat;
}

//-----------------------------------------------------------------------
// Rain where it lands (src/rain.hpp: SceneFrameInfo's rain fields)
//-----------------------------------------------------------------------
// How much of the rain reaches a surface at `pos` facing `Ng`, 0 without rain (rainExposureAt)
float rainExposure(float3 pos, float3 Ng, SceneFrameInfo* frameInfo)
{
  if(frameInfo->rainWet <= 0.0F)
    return 0.0F;
  return rainExposureAt(pos, Ng, frameInfo->rainShear, frameInfo->rainShelterCentre, frameInfo->rainShelter);
}

// A mesh's surface wet where the rain reaches it (rainExposure), as the ground's damp is: a porous one
// (a rough dielectric that `absorbs`: not a metal, glass or skin) soaks it up and darkens
// (groundWetAlbedo); every one's top layer turns water's, smoother and, on a dielectric, of water's
// index. On what is flat and faces up, puddles where the ground's field has them (groundWaterAt), their
// surface water, rippled as the ground's are.
void rainWetMaterial(inout PbrMaterial mat, float3 pos, float3 Ng, float footprint, bool absorbs, SceneFrameInfo* frameInfo)
{
  const float exposure = rainExposure(pos, Ng, frameInfo);
  if(exposure <= 0.0F)
    return;
  const float wet      = frameInfo->rainWet * exposure;
  const float porosity = absorbs ? (1.0F - mat.metallic) * (1.0F - mat.transmission) * smoothstep(0.1F, 0.5F, sqrt(mat.roughness.x)) : 0.0F;
  mat.baseColor        = lerp(mat.baseColor, groundWetAlbedo(mat.baseColor), wet * porosity);
  // pbrMat.roughness holds alpha = roughness^2
  const float dampAlpha = GROUND_DAMP_ROUGHNESS * GROUND_DAMP_ROUGHNESS;
  mat.roughness         = lerp(mat.roughness, min(mat.roughness, float2(dampAlpha)), wet);
  if(mat.transmission <= 0.0F)
    mat.ior2 = lerp(mat.ior2, GROUND_WATER_IOR, wet * (1.0F - mat.metallic));

  const float flat = smoothstep(0.97F, 0.995F, Ng.y);
  if(frameInfo->rainPuddles <= 0.0F || flat <= 0.0F)
    return;
  const GroundWater water  = groundWaterAt(pos.xz, footprint, (0.3F + 0.7F * frameInfo->rainPuddles) * exposure, frameInfo->groundRipples);
  const float       puddle = water.puddle * flat;
  if(puddle <= 0.0F)
    return;
  if(absorbs)
    mat.baseColor = lerp(mat.baseColor, groundWetAlbedo(mat.baseColor), puddle * (1.0F - mat.metallic));
  mat.ior2               = lerp(mat.ior2, GROUND_WATER_IOR, puddle);
  // the drops' rings on it
  const float3 rings     = rainRingsAt(pos.xz, footprint, frameInfo->rainRate * exposure, frameInfo->rainTime);
  const float2 slope     = water.slope + rings.xy;
  const float  waterAlpha = sqrt(MICROFACET_MIN_ROUGHNESS * MICROFACET_MIN_ROUGHNESS + 2.0F * (water.slopeVariance + rings.z));
  mat.roughness          = max(lerp(mat.roughness, float2(waterAlpha), puddle), float2(MICROFACET_MIN_ROUGHNESS));
  if(any(slope != float2(0.0F)))
  {
    mat.N = normalize(lerp(mat.N, normalize(float3(-slope.x, 1.0F, -slope.y)), puddle));
    orthonormalBasis(mat.N, mat.T, mat.B);
  }
}

// The ground's material at `pos`, for a ray footprint `footprint` wide: the plane's colour and
// roughness, under the water the host sets (groundWaterAt). Damp ground darkens and turns glossier,
// its top layer becoming water's; a puddle's surface is water, smooth but for its ripples, whose
// detail finer than the footprint goes into its roughness. The ground's own normal stays flat.
PbrMaterial groundMaterial(float3 pos, float footprint, SceneFrameInfo* frameInfo)
{
  const float3 up  = float3(0.0F, 1.0F, 0.0F);
  PbrMaterial  mat = defaultPbrMaterial(frameInfo->infinitePlaneBaseColor, frameInfo->infinitePlaneMetallic,
                                        frameInfo->infinitePlaneRoughness, up, up);
  mat.faceSided    = false;  // a puddle's ripples are its surface, as the water's waves
  // The catcher is a compositing effect, not a surface
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneInfinitePlaneShadowCatcher))
    return mat;
  // The rain where it reaches the ground: all of it damp, and its puddles over the floor's own
  const float rain   = rainExposure(pos, up, frameInfo);
  const float amount = max(frameInfo->groundWater, frameInfo->rainPuddles > 0.0F ? (0.3F + 0.7F * frameInfo->rainPuddles) * rain : 0.0F);
  const float soaked = frameInfo->rainWet * rain;
  if(amount <= 0.0F && soaked <= 0.0F)
    return mat;

  GroundWater water = groundWaterAt(pos.xz, footprint, amount, frameInfo->groundRipples);
  water.damp        = max(water.damp, soaked);
  // the drops' rings on its puddles
  if(rain > 0.0F && water.puddle > 0.0F)
  {
    const float3 rings = rainRingsAt(pos.xz, footprint, frameInfo->rainRate * rain, frameInfo->rainTime);
    water.slope += rings.xy * water.puddle;
    water.slopeVariance += rings.z;
  }
  mat.baseColor           = lerp(mat.baseColor, groundWetAlbedo(mat.baseColor), water.damp);
  mat.ior2                = lerp(mat.ior2, GROUND_WATER_IOR, water.damp);
  // pbrMat.roughness holds alpha = roughness^2; the ripples' variance adds to the water's alpha^2 (twice
  // the per-axis slope variance, as a Beckmann lobe's)
  const float dry        = frameInfo->infinitePlaneRoughness;
  const float damp       = lerp(dry, min(dry, GROUND_DAMP_ROUGHNESS), water.damp);
  const float waterAlpha = sqrt(MICROFACET_MIN_ROUGHNESS * MICROFACET_MIN_ROUGHNESS + 2.0F * water.slopeVariance);
  mat.roughness          = float2(max(lerp(damp * damp, waterAlpha, water.puddle), MICROFACET_MIN_ROUGHNESS));
  if(any(water.slope != float2(0.0F)))
  {
    mat.N = normalize(float3(-water.slope.x, 1.0F, -water.slope.y));
    orthonormalBasis(mat.N, mat.T, mat.B);
    mat.bumpSlopeVariance = -1.0F;  // the ripples' tilt on the ground's diffuse: the terminator term, as before
  }
  return mat;
}


//-----------------------------------------------------------------------
// In-volume step: Beer's-law absorption (always when GLTF_USE_VOLUME) +
// Henyey-Greenstein scatter sampling (only when GLTF_USE_SCATTER).
//-----------------------------------------------------------------------
// IMPORTANT: this function exists whenever GLTF_USE_VOLUME is on, NOT only when
// GLTF_USE_SCATTER is on. KHR_materials_volume by itself (no scatter
// extension) still needs per-segment Beer's-law absorption applied along the
// camera ray, which is what makes a glass with attenuationColor="green" look
// green. Earlier the entire function was gated on GLTF_USE_SCATTER which
// silently dropped that absorption pass in optimal mode for any scene that
// uses volume but not scatter (e.g. CompareVolume.gltf).
//
// Returns true only when a real scatter event happened (GLTF_USE_SCATTER
// must be on for that to be possible). Returns false when only absorption was
// applied. The bounce-loop caller uses the return value to decide whether to
// run scatter-only follow-up work (NEE at the scatter point, scatterBounces++).
// The free-flight distance of a step through a scattering medium, and the channel weights it was
// drawn with. Drawn before the step's ray is traced (pathTraceOneBounce), so the ray is traced only
// that far: with a free path well under a millimetre almost every step scatters, and a traversal to
// the surface, the any-hit on the way and a hit state for it would all be thrown away. A miss of
// such a ray is the scatter. `drawn` is false for a medium that only absorbs: no distance to draw.
// Declared without GLTF_USE_VOLUME too: the bounce passes one (never drawn) whatever the scene has.
struct FreeFlight
{
  float  dist;         // INFINITE when the channel drawn has no extinction
  float3 channelProb;  // the balance heuristic's weights, from the throughput
  bool   drawn;
  // Walk guiding (walk_guide.h.slang) for a step after a guided walk's scatter: the share of guided
  // steps (0: this step was classic only), the guided extinction's stretch along this step, and the
  // guided over the phase function's direction pdf
  float guideFraction;
  float guideStretch;
  float guideFactor;
};

#if GLTF_USE_VOLUME

#if GLTF_USE_VOLUME && GLTF_USE_SCATTER
// The walk guide of a medium (walk_guide.h.slang), from its largest single-scattering albedo
WalkGuide mediumWalkGuide(VolumeMedium medium)
{
  const float3 sigmaS = float3(medium.scatterCoefficient);
  const float3 albedo = sigmaS / max(volumeExtinction(medium), float3(1e-30F));
  return makeWalkGuide(max(albedo.x, max(albedo.y, albedo.z)), float(medium.scatterAnisotropy));
}

// `walkGuide`: what the walk's last scatter chose (PathTracerState::walkGuide), `walkNormal` its entry
// normal, `direction` this step's.
FreeFlight sampleFreeFlight(VolumeMedium medium, float3 throughput, inout uint seed, float walkGuide, float3 walkNormal, float3 direction)
{
  FreeFlight ff = {};
  float3 scatterCoeff = float3(medium.scatterCoefficient);
  float  maxScatter   = max(scatterCoeff.x, max(scatterCoeff.y, scatterCoeff.z));
  if(!(maxScatter > VOLUME_MIN_SCATTER))
    return ff;
  float3 extinction = volumeExtinction(medium);

  // KHR_materials_volume media are homogeneous, so the free-flight distance can be sampled
  // analytically -- no delta tracking and no majorant. The medium is chromatic (sigma_t and
  // sigma_s are per-channel), so one channel is picked to sample the distance and the three
  // per-channel distance pdfs are combined with the balance heuristic (spectral MIS). Every
  // channel then keeps exactly its own transmittance and its own scattering rate.
  //
  // A single-majorant tracker would instead scatter every channel at the majorant's rate:
  // the low-extinction channels would random-walk far too often, and since their extra
  // "collisions" are lossless null collisions, their effective per-collision albedo -- which
  // is what sets the perceived color of a dense medium -- would drift towards 1. That breaks
  // the multi-scatter albedo mapping the extension is built on (a yellow multiscatterColor
  // over a slightly red attenuationColor came out pink).
  float3 channelProb = max(throughput, float3(0.0));
  float  probSum     = channelProb.x + channelProb.y + channelProb.z;
  channelProb        = (probSum > 0.0) ? channelProb / probSum : float3(1.0 / 3.0);

  // Pick the channel whose free-flight distribution is sampled, then draw the distance. The
  // selection consumes only the bucket it lands in, so rescaling within that bucket recovers a
  // fresh uniform for the distance -- one rand() per scatter event instead of two, and in a
  // dense medium there is one of these per event.
  float u             = min(rand(seed), VOLUME_RAND_CEIL);
  float sigmaTChannel = extinction.z;
  if(u < channelProb.x)
  {
    sigmaTChannel = extinction.x;
    u /= channelProb.x;
  }
  else if(u < channelProb.x + channelProb.y)
  {
    sigmaTChannel = extinction.y;
    u             = (u - channelProb.x) / channelProb.y;
  }
  else
  {
    u = (u - channelProb.x - channelProb.y) / channelProb.z;
  }
  if(walkGuide != 0.0F)
  {
    const WalkGuide guide = mediumWalkGuide(medium);
    ff.guideFraction      = guide.fraction;
    ff.guideStretch       = walkGuideStretch(guide, dot(direction, walkNormal));
    ff.guideFactor        = abs(walkGuide);
    if(walkGuide < 0.0F)
      sigmaTChannel *= ff.guideStretch;  // drawn guided
  }
  ff.dist        = (sigmaTChannel > 0.0) ? -log(max(u, VOLUME_RAND_FLOOR)) / sigmaTChannel : INFINITE;
  ff.channelProb = channelProb;
  ff.drawn       = true;
  return ff;
}
#endif

// `freeFlight`: the step's distance, drawn before the trace; not drawn, it is drawn here.
// `walkGuide` / `walkNormal`: PathTracerState's. This step uses the guide its last scatter left, and a
// scatter leaves the next step's; reaching the surface leaves none.
bool handleVolumeScatter(VolumeMedium medium, float hitDistance, inout RayDesc ray, inout float3 throughput, inout float lastSamplePdf,
                         inout uint seed, FreeFlight freeFlight, inout float walkGuide, float3 walkNormal)
{
  float3 extinction = volumeExtinction(medium);

#if GLTF_USE_SCATTER
  float3 scatterCoeff = float3(medium.scatterCoefficient);
  float  maxScatter   = max(scatterCoeff.x, max(scatterCoeff.y, scatterCoeff.z));
  if(maxScatter > VOLUME_MIN_SCATTER)
  {
    const FreeFlight ff = freeFlight.drawn ? freeFlight : sampleFreeFlight(medium, throughput, seed, walkGuide, walkNormal, ray.Direction);
    const float3 channelProb = ff.channelProb;
    const float  scatterDist = ff.dist;
    walkGuide                = 0.0F;

    // A finite free path is a scatter, including when the ray left the mesh (hitDistance is
    // INFINITE). Both unbounded means this channel has no extinction: fall through and let the
    // miss path below decide, which never multiplies 0 by INFINITE.
    if(isfinite(scatterDist) && scatterDist < hitDistance)
    {
      // Scattering event: pdf_i(t) = sigma_t_i * exp(-sigma_t_i * t), combined over the channels
      // (and with the guided step's, walkStepPdf).
      float3 transmittance = exp(-extinction * scatterDist);
      float  pdf = dot(channelProb, walkStepPdf(extinction, scatterDist, false, ff.guideFraction, ff.guideStretch, ff.guideFactor));
      if(pdf <= 0.0)
      {
        // Every channel's transmittance underflowed: the medium is opaque along this segment.
        throughput = float3(0.0);
        return false;
      }
      throughput *= scatterCoeff * transmittance / pdf;

      ray.Origin        = ray.Origin + ray.Direction * scatterDist;
      float3 wi         = ray.Direction;
      float  anisotropy = float(medium.scatterAnisotropy);
      // A walk entered from a surface draws the next step guided or classic (walk_guide.h.slang);
      // the next step weighs its outcome against both.
      WalkGuide guide = {};
      if(hasFlag(pushConst.flags, PathtracerFlags::ePtWalkGuiding) && any(walkNormal != float3(0.0F)))
        guide = mediumWalkGuide(medium);
      float u = rand(seed);
      if(u < guide.fraction)
      {
        const float cosTheta = walkGuideSampleCos(guide, u / guide.fraction);
        const float phi      = M_TWO_PI * rand(seed);
        const float sinTheta = sqrt(max(1.0F - cosTheta * cosTheta, 0.0F));
        float3      tangent, bitangent;
        orthonormalBasis(walkNormal, tangent, bitangent);
        ray.Direction = normalize(tangent * (sinTheta * cos(phi)) + bitangent * (sinTheta * sin(phi)) + walkNormal * cosTheta);
      }
      else
        ray.Direction = sampleHenyeyGreenstein(float2(guide.fraction > 0.0F ? rand(seed) : u, rand(seed)), anisotropy, wi);

      lastSamplePdf = henyeyGreensteinPdf(dot(wi, ray.Direction), anisotropy);
      if(guide.fraction > 0.0F)
      {
        const float factor = walkGuidePdf(guide, dot(ray.Direction, walkNormal)) / lastSamplePdf;
        walkGuide          = u < guide.fraction ? -factor : factor;
      }

      return true;  // scatter event
    }

    // Reached the surface, or left the mesh, without scattering.
    if(!(hitDistance < INFINITE))
    {
      // Any extinction over an unbounded distance absorbs the path. A zero extinction stays put:
      // exp(0 * INFINITE) is NaN, and this medium had nothing to apply.
      if(max(extinction.x, max(extinction.y, extinction.z)) > 0.0)
        throughput = float3(0.0);
      return false;
    }
    // The probability of reaching the surface is exp(-sigma_t_i * d) per channel, combined with
    // the balance heuristic (and with the guided step's).
    float3 transmittance = exp(-extinction * hitDistance);
    float  pdf = dot(channelProb, walkStepPdf(extinction, hitDistance, true, ff.guideFraction, ff.guideStretch, ff.guideFactor));
    throughput *= (pdf > 0.0) ? transmittance / pdf : float3(0.0);
    return false;
  }
#endif  // GLTF_USE_SCATTER

  // Pure-absorption path (no scatter coefficient, or GLTF_USE_SCATTER disabled):
  // straight Beer's law applied over the segment length. This is the case for plain
  // KHR_materials_volume materials and is what produces the colored tint of a glass
  // filled with an absorbing medium. An unbounded segment with any extinction absorbs fully.
  if(!(hitDistance < INFINITE))
  {
    if(max(extinction.x, max(extinction.y, extinction.z)) > 0.0)
      throughput = float3(0.0);
    return false;
  }
  throughput *= exp(-hitDistance * extinction);
  return false;
}
#endif  // GLTF_USE_VOLUME

// Scatter-only: next-event estimation at the scatter point. Only meaningful when a
// scatter event can actually happen, so gated on GLTF_USE_SCATTER.
#if GLTF_USE_SCATTER
// `group`: the sampled light's (LIGHT_GROUP_*)
float3 volumeScatterNEE(IRaytracer raytracer, VolumeMedium medium, float3 scatterPos, float3 wiBeforeScatter, float3 throughput, inout uint seed, out uint group)
{
  DirectLight directLight;
  sampleLights(scatterPos, /*normal=*/wiBeforeScatter, wiBeforeScatter, seed, directLight, /*isVolumeSample=*/true);
  group = directLight.group;

  // pdf 0 is a failed sample; a punctual light is DIRAC (negative) and must go through, since no
  // phase-sampled ray can reach it. Skip lights that give nothing here (a spot whose cone misses
  // this point) before paying for the shadow ray.
  if(directLight.pdf == 0.0F || all(directLight.radianceOverPdf == 0.0F))
    return float3(0.0F);

  float cosTheta = dot(wiBeforeScatter, directLight.direction);
  // The phase function value. It is also the pdf of sampling this direction, but volume NEE is the
  // only direct-light estimator at a scatter vertex (the exit surface's NEE faces the interior and
  // does not run), so the MIS weight against the phase-sampled path is 1.
  float phase = henyeyGreensteinPdf(cosTheta, float(medium.scatterAnisotropy));
  float misWeight = 1.0F;

  RayDesc shadowRay;
  shadowRay.Origin    = scatterPos;
  shadowRay.Direction = directLight.direction;
  shadowRay.TMin      = 0.0F;
  shadowRay.TMax      = directLight.distance;
  float3 shadowFactor = raytracer.TraceShadow(shadowRay, seed, /*initialInside=*/true, volumeExtinction(medium), directLight.shadowMask);

  return throughput * directLight.radianceOverPdf * misWeight * phase * shadowFactor;
}
#endif  // GLTF_USE_SCATTER


// The light the ground's water scatters toward a ray along its segment under the surface, from
// `origin` along `dir` (unit), `length` long (INFINITE: no floor under it, past the floor's fade): its
// single scattering (GROUND_WATER_SCATTERING, groundWaterPhase), from one point drawn along the segment
// by its least extinction and one light sample there with its shadow ray. The shadow ray crosses the
// surface as every one does (groundWaterShadowTransmittance: its Fresnel share, what the water takes on
// the way down, the caustic), so the sun reaching the point is under the clouds' shadow
// (getPunctualLightAt) and the scene's, the sky through the surface. Per unit of the path's throughput,
// which the segment's extinction is charged to apart from this. `group`: the sampled light's.
// `sea`: the water is a planet's sea, whose particles scatter too (seaScattered), mostly forward, so
// the sun draws shafts in it under the waves' caustics.
float3 groundWaterInScatter(IRaytracer raytracer, float3 origin, float3 dir, float length, bool sea, inout uint seed, out uint group)
{
  group = uint(LIGHT_GROUP_SKY);
  const float3 sigmaT  = sea ? SEA_EXTINCTION : GROUND_WATER_EXTINCTION;
  const float  sigmaLo = min(sigmaT.x, min(sigmaT.y, sigmaT.z));
  // the point, drawn as exp(-sigmaLo t) over [0, length): every channel's weight then at most its
  // scattering over sigmaLo
  const float span = length < INFINITE ? 1.0F - exp(-sigmaLo * length) : 1.0F;
  if(!(span > 0.0F))
    return float3(0.0F);
  const float t   = -log(max(1.0F - rand(seed) * span, 1e-30F)) / sigmaLo;
  const float pdf = sigmaLo * exp(-sigmaLo * t) / span;
  if(!(pdf > 0.0F))
    return float3(0.0F);
  const float3 pos = origin + dir * t;

  DirectLight light;
  sampleLights(pos, /*normal=*/dir, dir, seed, light, /*isVolumeSample=*/true);
  group = light.group;
  if(light.pdf == 0.0F || all(light.radianceOverPdf == 0.0F))
    return float3(0.0F);
  RayDesc shadowRay;
  shadowRay.Origin    = pos;
  shadowRay.Direction = light.direction;
  shadowRay.TMin      = 0.0F;
  shadowRay.TMax      = light.distance;
  const float3 shadow = raytracer.TraceShadow(shadowRay, seed, false, float3(0.0F), light.shadowMask);
  // light going along `light.direction` reversed, sent on along `dir` reversed: the angle between them
  const float cosTheta = dot(dir, light.direction);
  if(sea)
    return seaScattered(cosTheta) * exp(-sigmaT * t) / pdf * light.radianceOverPdf * shadow;
  return GROUND_WATER_SCATTERING * exp(-sigmaT * t) / pdf * groundWaterPhase(cosTheta) * light.radianceOverPdf * shadow;
}

// The haze on the camera's segment (haze.h.slang), from the eye along `dir` (unit) to `tEnd`: what
// gets through of the light behind it, and the light it scatters toward the eye. One scatter point,
// lit by one light sample drawn there, and one shadow ray; one more light sample places the guide
// the point is drawn toward. Only the haze's single scattering, and the shadow ray is dimmed by the
// haze alone: the walk's media and the water are not on it.
struct HazeSegmentResult
{
  float3 inScatter;
  float  transmittance;
  uint   group;  // the light group of the light `inScatter` is of
};

// The firefly clamp's level for this frame: an accumulation's frames may have their own, looser one
// (fireflyClampStill; 0: the same), a still having its samples and its denoiser against the outliers
// where a DLSS frame has one sample. 0 or less: no clamp.
float fireflyClampLevel()
{
  if(pushConst.fireflyClampStill > 0.0F && !hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss))
    return pushConst.fireflyClampStill;
  return pushConst.fireflyClampThreshold;
}

// `contribution` cut to the firefly clamp's level (fireflyClampLevel), its colour kept
float3 clampToFirefly(float3 contribution)
{
  const float level   = fireflyClampLevel();
  const float largest = max(contribution.x, max(contribution.y, contribution.z));
  if(level > 0.0F && largest > level)
    contribution *= level / largest;
  return contribution;
}

HazeSegmentResult hazeCameraSegment(IRaytracer raytracer, float3 eye, float3 dir, float tEnd, inout uint seed)
{
  SceneFrameInfo*   frameInfo = pushConst.frameInfo;
  HazeSegmentResult result;
  result.inScatter     = float3(0.0F);
  result.transmittance = 1.0F;
  result.group         = uint(LIGHT_GROUP_SKY);
  const float2 seg     = hazeSegment(eye, dir, tEnd, frameInfo->hazeCenter, frameInfo->hazeRadius);
  if(!(seg.y > seg.x))
    return result;
  const float sigma = frameInfo->hazeExtinction;
  // Uneven haze (haze.h.slang): its column on the segment; even haze takes the closed forms, bit for
  // bit as before there was any other
  const HazeShape shape  = {frameInfo->hazeFloor, frameInfo->hazeInvHeight, frameInfo->hazePatches, frameInfo->hazeInvPatchSize};
  const bool      even   = hazeEven(shape);
  HazeColumn      column = {0.0F, 1.0F, 1.0F, 1.0F, 1.0F, 0.0F};
  if(even)
    result.transmittance = exp(-sigma * (seg.y - seg.x));
  else
  {
    column = hazeColumn(shape, eye, dir, seg.x, seg.y, rand(seed));
    if(!(column.total > 0.0F))
      return result;  // the segment runs where the haze has thinned to nothing
    result.transmittance = exp(-sigma * column.total);
  }

  // The guide: a point on a light drawn from somewhere on the segment. A light at infinity (the
  // environment, a directional light, the sky's sun) has none, and its points go by the transmittance.
  // Drawn in one pass over the lights (lightPickScore drawing), and only its point: what the light
  // emits there (a textured emitter's material, emission and opacity) is not needed to aim at it.
  const float  guideU    = rand(seed);
  const float3 guideFrom = eye + dir * (even ? hazeSampleTransmittance(guideU, sigma, seg.x, seg.y)
                                             : hazeColumnSampleTransmittance(shape, column, eye, dir, sigma, seg.x, seg.y, guideU));

  // The point's light: a still's is the one of several candidates that gives the eye the most
  // (HazeReservoir), so the phase function's 180 to 1 at a glow of 0.7 counts in the pick; a moving
  // frame takes the first, the light pick's own, which Ray Reconstruction denoises well enough. One
  // candidate draws no more numbers than the light sample did, so a moving frame's bits are as they were.
  const bool    still     = !hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss);
  const int     count     = still ? clamp(frameInfo->hazeCandidates, 1, 16) : 1;
  float3        toLight   = float3(0.0F);
  float3        light     = float3(0.0F);  // its radiance over pdf
  float         distance  = 0.0F;
  float         phase     = 0.0F;
  float         air       = 0.0F;
  uint          shadowMask = 0xFFu;  // the taken candidate's (DirectLight::shadowMask)
  HazeReservoir reservoir = hazeReservoir();
  // The lights are scored once at the point (lightPickScore, as sampleLights does for a volume sample)
  // and every candidate is drawn from that scoring, the c-th from the c-th of `count` equal slices of
  // it: stratified, so they spread over the lights, and the light weights stay what one draw gives (the
  // slices together are the pick: unbiased with the same weights). Their draws rise with c, so one walk
  // over the lights finds them all (LightDrawWalk). One candidate (a moving frame's) is drawn as the
  // scoring goes instead, with no walk.
  //
  // The guide is the loop's first pass (c = -1), its light placed by the same scoring and draw as the
  // candidates', with the same numbers in the same order as when it had its own: the driver inlines
  // every call, and the guide's own pair made the path tracer's build some seconds longer (2026-11-07).
  DirectLight   guideLight = noDirectLight();
  HazeGuide     guide      = {};
  float         t          = 0.0F;
  float3        pos        = eye;
  LightPickSet  set    = {};  // all three set by the first pass
  LightDraw     single = lightDraw(LIGHT_DRAW_NONE, -1, 0.0F, 0.0F);
  LightDrawWalk walk   = {};
  for(int c = -1; c < count; c++)
  {
    const bool guiding = c < 0;
    if(c == 0)
    {
      // the scatter point: toward the guide's point, or by the transmittance
      const bool guided = guideLight.pdf != 0.0F && guideLight.distance < 0.5F * INFINITE;
      guide = hazeGuide(eye, dir, seg.x, seg.y, guideFrom + guideLight.direction * guideLight.distance, guided);
      const float choice = rand(seed);
      const float placeU = rand(seed);
      if(even)
        t = hazeSampleDistance(placeU, choice, sigma, seg.x, seg.y, guide);
      else
        t = (guide.on && choice < HAZE_GUIDE_SHARE) ? hazeSampleEquiangular(placeU, seg.x, seg.y, guide)
                                                    : hazeColumnSampleTransmittance(shape, column, eye, dir, sigma, seg.x, seg.y, placeU);
      pos = eye + dir * t;
    }
    const float3 at = guiding ? guideFrom : pos;
    if(c <= 0)
    {
      set = lightPickScore(at, dir, /*cull=*/false, /*draw=*/guiding || count == 1, seed, single);
      if(!guiding && set.pick.emissive <= 0.0F && set.candidates == 0)
        return result;  // nothing can light this point
      walk = lightDrawWalk(set);
    }
    DirectLight candidate = noDirectLight();
    candidate.pick        = set.pick;
    LightDraw   drawn     = single;
    if(!guiding && count > 1)
      drawn = lightDrawOf(set, pos, dir, /*bothSides=*/true, min((float(c) + rand(seed)) / float(count), 0.99999994F), walk);
    sampleLightDraw(set, drawn, at, dir, seed, candidate, /*isVolumeSample=*/true, /*bothSides=*/true, /*compensatedEnv=*/false,
                    float4(-1.0F), /*pointOnly=*/guiding);
    if(guiding)
    {
      guideLight = candidate;
      continue;
    }
    // a spot whose cone misses the point gives nothing (as volumeScatterNEE), and weighs 0
    if(candidate.pdf == 0.0F || all(candidate.radianceOverPdf == 0.0F))
      continue;
    // the light travels -candidate.direction and leaves toward the eye, -dir
    const float candidatePhase = henyeyGreensteinPdf(dot(dir, candidate.direction), frameInfo->hazeAnisotropy);
    // the light's way to the point: dimmed by the height (the patches are not looked up on it)
    const float airLength    = min(candidate.distance, hazeExitDistance(pos, candidate.direction, frameInfo->hazeCenter, frameInfo->hazeRadius));
    const float candidateAir = exp(-sigma * (even ? airLength : hazeHeightDepth(shape, pos, candidate.direction, 0.0F, airLength)));
    const float w              = candidatePhase * candidateAir * luminance(candidate.radianceOverPdf);
    const float u              = hazeReservoirNeedsDraw(reservoir, w) ? rand(seed) : 0.0F;
    reservoir                  = hazeReservoirTake(reservoir, w, u);
    if(reservoir.taken)
    {
      toLight  = candidate.direction;
      light    = candidate.radianceOverPdf;
      distance = candidate.distance;
      phase    = candidatePhase;
      air      = candidateAir;
      shadowMask = candidate.shadowMask;
      result.group = candidate.group;
    }
  }
  if(!(reservoir.kept > 0.0F))
    return result;

  RayDesc shadowRay;
  shadowRay.Origin        = pos;
  shadowRay.Direction     = toLight;
  shadowRay.TMin          = 0.0F;
  shadowRay.TMax          = distance;
  const float3 visibility = raytracer.TraceShadow(shadowRay, seed, false, float3(0.0F), shadowMask);
  const float scatter     = even ? hazeScatterWeight(t, sigma, seg.x, seg.y, guide)
                                 : hazeColumnScatterWeight(shape, column, eye, dir, sigma, seg.x, t, guide);
  result.inScatter        = (scatter * phase * air) * light * visibility;
  if(count > 1)
    result.inScatter *= hazeReservoirWeight(reservoir, count);
  // A still cuts the haze's rare bright samples to the firefly clamp's level, as it does bounced
  // light's (addRadiance): a scatter point that lands by an emitter's face, lit by it at 1/r^2. Biased
  // down a little where such samples carry the light; a moving frame keeps them for DLSS.
  if(still && hasFlag(pushConst.flags, PathtracerFlags::ePtClampIndirect))
    result.inScatter = clampToFirefly(result.inScatter);
  return result;
}


//-----------------------------------------------------------------------
// DLSS guide buffers
//-----------------------------------------------------------------------

#if USE_GUIDE_SHADER && USE_DLSS_SHADER
// Previous-frame world position of the surface point at `hitPos`, on triangle `triangleID` of
// render primitive `rprimID` in render node `rnodeID`, with the barycentrics getHitState used.
// A primitive skinned, morphed or re-uploaded this frame takes its triangle's previous corners
// (prevVertexPositions; the shape moved under the point), a node that moved takes its previous
// transform (prevRenderNodeObjectToWorld), and a point with neither is where it was.
float3 dlssPrevHitPos(GltfRenderNode renderNode, GltfRenderPrimitive renderPrim, int rnodeID, int rprimID, int triangleID,
                      float3 barys, float3 hitPos)
{
  float3* prevPositions = nullptr;
  if(pushConst.prevVertexPositions != nullptr)
    prevPositions = pushConst.prevVertexPositions[rprimID];
  if(prevPositions == nullptr && pushConst.prevRenderNodeObjectToWorld == nullptr)
    return hitPos;

  float3 objPos;
  if(prevPositions != nullptr)
  {
    const uint3 idx = getTriangleIndices(renderPrim, triangleID);
    objPos          = prevPositions[idx.x] * barys.x + prevPositions[idx.y] * barys.y + prevPositions[idx.z] * barys.z;
  }
  else
    objPos = mul(float4(hitPos, 1.0), renderNode.worldToObject).xyz;

  const float4x4 objectToWorld =
      pushConst.prevRenderNodeObjectToWorld != nullptr ? pushConst.prevRenderNodeObjectToWorld[rnodeID] : renderNode.objectToWorld;
  return mul(float4(objPos, 1.0), objectToWorld).xyz;
}

// The radius of curvature of the mesh at triangle `triangleID` of `renderPrim` in `renderNode`, from
// its vertex normals (meshMirrorRadius); 0 for a flat or concave one, or a mesh without normals
float dlssHitMirrorRadius(GltfRenderNode renderNode, GltfRenderPrimitive renderPrim, int triangleID)
{
  if(!hasVertexNormal(renderPrim))
    return 0.0F;
  const uint3  idx = getTriangleIndices(renderPrim, triangleID);
  const float3 p0  = getVertexPosition(renderPrim, idx.x);
  const float3 e1  = mul(float4(getVertexPosition(renderPrim, idx.y) - p0, 0.0), renderNode.objectToWorld).xyz;
  const float3 e2  = mul(float4(getVertexPosition(renderPrim, idx.z) - p0, 0.0), renderNode.objectToWorld).xyz;
  // normals go through the inverse transpose, as getHitState turns them
  const float3 n0 = normalize(mul(renderNode.worldToObject, float4(getVertexNormal(renderPrim, idx.x), 0.0)).xyz);
  const float3 n1 = normalize(mul(renderNode.worldToObject, float4(getVertexNormal(renderPrim, idx.y), 0.0)).xyz);
  const float3 n2 = normalize(mul(renderNode.worldToObject, float4(getVertexNormal(renderPrim, idx.z), 0.0)).xyz);
  return meshMirrorRadius(e1, e2, n1 - n0, n2 - n0);
}
#endif  // USE_GUIDE_SHADER && USE_DLSS_SHADER

#if USE_DLSS_SHADER
float3 dlssEnforceMinAlbedo(float3 albedo, float3 specularAlbedo)
{
  float sumAlbedo = albedo.x + albedo.y + albedo.z;
  float sumSpec   = specularAlbedo.x + specularAlbedo.y + specularAlbedo.z;
  if(sumAlbedo + sumSpec < 0.05f)
  {
    return max(albedo, float3(0.2f));
  }
  return albedo;
}

// The guide albedo of a surface: its colour, and where DLSS-RR reads the guides (a DLSS frame, the
// still's RR) its diffuse albedo, the metal's share going to the specular guide (NVIDIA's RR guide).
// The first hit's, and a surface's seen through clear glass or water, so a metal behind a pane is
// described as the same metal seen directly.
float3 rrGuideAlbedo(float3 baseColor, float metallic)
{
  if(hasFlag(pushConst.flags, PathtracerFlags::ePtUseDlss) || hasFlag(pushConst.flags, PathtracerFlags::ePtRrStillGuides))
    return baseColor * (1.0F - metallic);
  return baseColor;
}

// #DLSS specular guide: what a surface reflects, seen along `dir`, as DLSS-RR's specular albedo takes
// it (RR guide 3.5). KHR_materials_specular's dielectric F0, min(f0_from_ior * specularColor, 1) *
// specular; a metal's F0 its base colour, less what its edge tint takes where its lobe's Fresnel is
// F82 (an edge tint and no iridescence: dlssEdgeTintShare), with its multiple scattering as its lobe
// gives it back (bsdfMetalMultiScatter); the second specular lobe's and the clearcoat's (DAZ skin's
// top lobe) at 0.04. The first hit's, and a surface's seen through clear glass or water
// (dlssTraceClearGlass, dlssTraceWater).
float3 dlssSpecularAlbedo(PbrMaterial mat, float3 dir)
{
  const float  ndotv        = dot(mat.N, dir);
  const float  f0FromIor    = dlssDielectricF0(mat.ior1, mat.ior2);
  const float3 dielectricF0 = min(f0FromIor * mat.specularColor, float3(1.0F)) * mat.specular;
  const float3 f0           = lerp(dielectricF0, mat.baseColor, mat.metallic);
  float3       albedo       = EnvBRDFApprox2(f0, mat.roughness.x, ndotv);
  float3       metal        = ggxMultiScatterFactor(mat.baseColor, mat.roughness.x, abs(ndotv));
  if(mat.iridescence <= 0.0F && bsdfHasEdgeTint(mat))
    metal = dlssEdgeTintShare(mat.baseColor, mat.edgeTint, mat.roughness.x, ndotv)
            * ggxMultiScatterFactor(mat.baseColor * f82AverageShare(mat.baseColor, mat.edgeTint), mat.roughness.x, abs(ndotv));
  albedo *= lerp(float3(1.0F), metal, mat.metallic);
  if(mat.specular2 > 0.0F)
    albedo = saturate(albedo + mat.specular2 * EnvBRDFApprox2(float3(0.04F), mat.specular2Roughness * mat.specular2Roughness, ndotv));
  if(mat.clearcoat > 0.0F)
    albedo = saturate(albedo + mat.clearcoat * mat.clearcoatColor * EnvBRDFApprox2(float3(0.04F), mat.clearcoatRoughness * mat.clearcoatRoughness, ndotv));
  return albedo;
}

bool dlssIsClearGlass(PbrMaterial pbrMat)
{
  return (pbrMat.transmission > 0.9f) && (pbrMat.roughness.x < 0.05f) && (pbrMat.opacity >= 0.99f);
}

// Clear-glass test from the material factors alone, without sampling a texture: 1 = clear glass,
// 0 = not, -1 = a texture decides (evaluate the material). Textures only scale the factors down,
// so a low transmission factor or an already-smooth roughness factor is final. Mirrors
// dlssIsClearGlass; opacity is checked separately (getOpacity). Scatter and anisotropy change
// the evaluated transmission / roughness, so they defer to the evaluation too.
int dlssClearGlassFromFactors(GltfShadeMaterial* mat)
{
  if(mat.pbrModel != PbrModel::ePbrModelMetallicRoughness || mat.transmissionFactor <= 0.9f)
    return 0;
  if(isTexturePresent(mat.transmissionTexture) || mat.scatterStrengthFactor > 0.0f || mat.anisotropyStrength > 0.0f)
    return -1;
  if(mat.pbrRoughnessFactor * mat.pbrRoughnessFactor < 0.05f)
    return 1;
  return isTexturePresent(mat.pbrMetallicRoughnessTexture) ? -1 : 0;
}

bool dlssIsThinWalled(GltfShadeMaterial* mat)
{
#if GLTF_USE_VOLUME
  return mat.thicknessFactor <= 0.0f;
#else
  return true;
#endif
}

// One traversal to the next surface the clear-glass chain has to look at. Thin clear glass and
// cut-out texels are rejected inside the traversal itself, so a stack of glass panes costs a
// single ray; alpha-blend texels go through alphaHashU, the same deterministic cells the color
// path keeps while DLSS denoises, so guides and color agree on which cells are solid.
// FORCE_NON_OPAQUE makes the (opaque-flagged) glass report candidates.
//
// `glassCount` grows by the panes skipped in front of the hit, and `through` takes each one's colour
// (dlssPaneTint: its base colour factor, deepened at the slant it is crossed at; a texture on it is
// not looked up). Candidates arrive in no set order, so the first
// DLSS_PANE_SLOTS panes nearer than the hit committed so far are kept with their distance, and count
// once the traversal has found the nearest hit, if they are in front of it. Panes past the slots count
// as they come, which errs toward too many (see dlssTraceClearGlass).
static const int DLSS_PANE_SLOTS = 4;

// What a skipped pane crossed along `dir` lets through: its base colour factor, deepened at the slant
// of its face (bsdfThinTintAtSlant, as the shadow rays have it)
float3 dlssPaneTint(GltfShadeMaterial* mat, GltfRenderPrimitive prim, uint triangleID, float4x3 worldToObject, float3 dir)
{
#if GLTF_USE_IOR
  const float ior = mat.ior;
#else
  const float ior = 1.5F;
#endif
  const float3 normal = triangleWorldNormal(prim, getTriangleIndices(prim, triangleID), worldToObject);
  return bsdfThinTintAtSlant(mat.pbrBaseColorFactor.xyz, ior, abs(dot(dir, normal)));
}

//
// `instanceMask`: the instances the ray can meet, the camera's own (INSTANCE_MASK_CAMERA) where the
// path it stands for still looks as the camera does (ptCameraView).
// `coneWidth`: the ray's cone where it starts (g_traceConeWidth's), for a far cut-out's cell.
HitPayload dlssTraceSkipThinGlass(RayDesc ray, inout int glassCount, inout float3 through, uint instanceMask, float coneWidth = 0.0F)
{
  GltfShadeMaterial*   materials        = pushConst.gltfScene->materials;
  GltfRenderNode*      renderNodes      = pushConst.gltfScene->renderNodes;
  GltfRenderPrimitive* renderPrimitives = pushConst.gltfScene->renderPrimitives;

  HitPayload payload = {};
  payload.hitT       = INFINITE;

  float  paneT[DLSS_PANE_SLOTS]    = {};
  float3 paneTint[DLSS_PANE_SLOTS] = {};
  int    panes                     = 0;

  float    committedT = INFINITE;
  RayQuery rayQuery;
  PIXEL_TIME_COUNT(kPixelTimeCountRays);
  rayQuery.TraceRayInline(topLevelAS, RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES, instanceMask, ray);
  while(rayQuery.Proceed())
  {
    GltfRenderNode     node       = renderNodes[rayQuery.CandidateInstanceIndex()];
    GltfShadeMaterial* mat        = materials + max(0, node.materialID);
    const float        candidateT = rayQuery.CandidateTriangleRayT();
    const bool         clearGlass = dlssClearGlassFromFactors(mat) == 1 && dlssIsThinWalled(mat);
    float              opacity    = 1.0f;
    float              u          = 0.0f;
    if(!clearGlass || mat.alphaMode != AlphaMode::eAlphaModeOpaque)
    {
      const float2 bary         = rayQuery.CandidateTriangleBarycentrics();
      const float3 barycentrics = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
      const uint   triangleID   = rayQuery.CandidatePrimitiveIndex();
      opacity = getOpacity(node, renderPrimitives[rayQuery.CandidateInstanceID()], triangleID, barycentrics,
                           rayQuery.CandidateObjectRayDirection(), cutoutFootprint(coneWidth, candidateT));
      u       = alphaHashU(rayQuery.CandidateInstanceIndex(), triangleID, barycentrics);
    }

    if(clearGlass && opacity >= 0.99f)
    {
      if(candidateT < committedT)  // a skipped pane in front of the hit so far
      {
        const float3 tint = dlssPaneTint(mat, renderPrimitives[rayQuery.CandidateInstanceID()], rayQuery.CandidatePrimitiveIndex(),
                                         rayQuery.CandidateWorldToObject4x3(), ray.Direction);
        if(panes < DLSS_PANE_SLOTS)
        {
          paneT[panes]    = candidateT;
          paneTint[panes] = tint;
          panes++;
        }
        else
        {
          glassCount++;
          through *= tint;
        }
      }
    }
    else if(u < opacity || opacityFilmKept(node, opacity))  // a film is the surface, as the path has it
    {
      rayQuery.CommitNonOpaqueTriangleHit();
      committedT = candidateT;
    }
  }

  for(int i = 0; i < panes; i++)
    if(paneT[i] < committedT)  // the nearest hit's, now
    {
      glassCount++;
      through *= paneTint[i];
    }

  if(rayQuery.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
  {
    payload.hitT        = rayQuery.CommittedRayT();
    payload.rprimID     = rayQuery.CommittedInstanceID();
    payload.rnodeID     = rayQuery.CommittedInstanceIndex();
    payload.primitiveID = rayQuery.CommittedPrimitiveIndex();
    payload.bary        = rayQuery.CommittedTriangleBarycentrics();
  }
  return payload;
}

// Primary surface replacement (PSR) through clear glass. Follows the specular transmission
// direction -- straight through a thin-walled surface, refracted through a volume -- across every
// clear-glass layer, and returns the first surface that is not clear glass. DLSS-RR then gets the
// guides of what the camera actually sees through the glass: its albedo, normal, roughness, and a
// virtual position along the camera ray at the full path length, whose depth and motion move with
// the content behind the glass rather than with the glass itself.
//
// The chain is deterministic, so the guides do not flicker from frame to frame: alpha is resolved
// by alphaHashU, the per-cell decision the path makes while DLSS denoises. Thin clear glass costs nothing
// beyond the one traversal (dlssTraceSkipThinGlass); only refracting glass, or glass whose
// clarity depends on a texture, starts another one.
//
// The guides must agree with the noisy color. The path spends one bounce per glass surface, so
// when the chain crosses as many surfaces as the path has bounces (maxDepth), the path never
// reached the surface behind and the pixel is dark there; the glass keeps its own guides.
static const int DLSS_MAX_GLASS_LAYERS = 8;

struct DlssGlassPsr
{
  bool   valid          = false;         // A non-glass surface was found behind the glass
  float3 albedo         = float3(0.5f);  // Its diffuse albedo (0.5 grey when the chain left the scene)
  float3 specularAlbedo = float3(0.0f);  // What it reflects, seen along the chain (dlssSpecularAlbedo)
  float3 normal         = float3(0.0f);  // Its shading normal
  float  roughness      = 0.0f;          // Its roughness
  float  pathLength     = 0.0f;          // Distance from the first glass hit to it, along the chain
  float3 posDelta       = float3(0.0f);  // Its instance motion: previous-frame position minus current position
  float3 through        = float3(1.0f);  // What the glass, the panes and the water let through to it
  float  seenLength     = 0.0f;          // How far along the camera ray the eye sees it (dlssSeenScale)
};

// What a clear glass crossed along `dir` lets through: its base colour (bsdfLobeFresnel's transmission
// tint), a pane's deepened at the slant, as the path's ray takes it
float3 dlssCrossingTint(PbrMaterial mat, float3 dir)
{
  const float3 tint = mat.baseColor * mat.transmissionTint;
  return bsdfThinPaneTint(mat) ? bsdfThinTintAtSlant(tint, mat.ior2 / mat.ior1, abs(dot(dir, mat.N))) : tint;
}

DlssGlassPsr dlssTraceClearGlass(PbrMaterial glassMat, HitState glassHit, float3 dir, bool isInside, uint instanceMask)
{
  GltfShadeMaterial*   materials       = pushConst.gltfScene->materials;
  GltfRenderNode*      renderNodes     = pushConst.gltfScene->renderNodes;
  GltfRenderPrimitive* renderPrimitive = pushConst.gltfScene->renderPrimitives;
  GltfTextureInfo*     texInfos        = pushConst.gltfScene->textureInfos;

  DlssGlassPsr result = {false, float3(0.5f), float3(0.0f), float3(0.0f), 0.0f, 0.0f, float3(0.0f), float3(1.0f), 0.0f};

  // Each glass crossed tints what it lets through (dlssCrossingTint), a volume absorbs on the way
  // through it: the primary hit's glass first
  result.through = dlssCrossingTint(glassMat, dir);

  PbrMaterial mat          = glassMat;
  float3      origin       = glassHit.pos;
  float3      originNormal = glassHit.geonrm;          // The geometric normal at `origin`...
  float       originOffset = glassHit.offsetDistance;  // ...and the step off it (safeOffsetRay)
  int         glassCount   = 1;                        // Glass surfaces crossed, the primary hit included
  float       seenScale    = 1.0f;                     // n0 / n of the segment (dlssSeenScale)
  for(int layer = 0; layer < DLSS_MAX_GLASS_LAYERS; layer++)
  {
    // Smooth thin-walled transmission does not bend the ray (see bsdfSample); a volume refracts,
    // or reflects on total internal reflection.
    if(mat.thickness > 0.0f)
    {
      const float3 N       = dot(mat.N, dir) < 0.0f ? mat.N : -mat.N;
      const float3 refrDir = refract(dir, N, mat.ior1 / mat.ior2);
      if(dot(refrDir, refrDir) > 0.0f)
      {
        dir       = refrDir;
        isInside  = !isInside;
        seenScale = dlssSeenScale(seenScale, mat.ior1, mat.ior2);
      }
      else
        dir = reflect(dir, N);
    }

    RayDesc guideRay;
    guideRay.Origin    = safeOffsetRay(origin, dot(dir, originNormal) > 0.0f ? originNormal : -originNormal, originOffset);
    guideRay.Direction = dir;
    guideRay.TMin      = 0.0f;
    guideRay.TMax      = INFINITE;
    HitPayload payload = dlssTraceSkipThinGlass(guideRay, glassCount, result.through, instanceMask);
    if(payload.hitT == INFINITE || glassCount >= pushConst.maxDepth)
      return result;
    result.pathLength += payload.hitT;
    result.seenLength += payload.hitT * seenScale;
#if GLTF_USE_VOLUME
    if(isInside && mat.thickness > 0.0f)  // this segment ran through the glass's own volume
      result.through *= exp(-volumeExtinction(makeVolumeMedium(mat)) * payload.hitT);
#endif

    GltfRenderNode      node  = renderNodes[payload.rnodeID];
    GltfRenderPrimitive prim  = renderPrimitive[payload.rprimID];
    float3              barys = float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y);
    HitState  hit  = getHitState(prim, barys, node.worldToObject, node.objectToWorld, payload.primitiveID, dir);
    float     bedGradScale = 0.0F;  // (no footprint: as from near)
    const int material     = worldGroundMaterial(max(0, node.materialID), hit, 0.0F, pushConst.frameInfo, bedGradScale);  // a lake's bed
    MeshState mesh = MeshState(hit.nrm, hit.tangent, hit.bitangent, hit.geonrm, hit.uv, isInside, 0.0f);
    mesh.baseColorVertexMul = hit.color;
    mesh.masks              = hit.masks;
    mat    = evaluateMaterial(material, mesh, allImages, allSamplers, texInfos, materials,
                              hasFlag(pushConst.flags, PathtracerFlags::ePtScatterAsThin),
                              hasFlag(pushConst.flags, PathtracerFlags::ePtSkinFaceOn));
    origin       = hit.pos;
    originNormal = hit.geonrm;
    originOffset = hit.offsetDistance;

    if(dlssIsClearGlass(mat))
    {
      glassCount++;
      result.through *= dlssCrossingTint(mat, dir);
      continue;  // Refracting glass, or glass only a texture showed to be clear
    }

    // As the surface would be described seen directly (gltf_pathtrace.slang's first hit): a metal's
    // colour is its reflection's, not a texture under it, where DLSS-RR reads the guides
    result.valid          = true;
    result.albedo         = rrGuideAlbedo(mat.baseColor.xyz, mat.metallic);
    result.specularAlbedo = dlssSpecularAlbedo(mat, dir);
    result.normal         = mat.N;
    result.roughness      = mat.roughness.x;
    result.posDelta =
        dlssPrevHitPos(node, prim, payload.rnodeID, payload.rprimID, payload.primitiveID, barys, hit.pos) - hit.pos;
    return result;
  }
  return result;  // Too many layers: keep the glass's own guides
}

// Primary surface replacement through the water's surface: what the clear-glass chain finds of the
// meshes along the refracted ray, or the floor under the water where that is nearer. The floor is
// no mesh, so the chain does not see it.
DlssGlassPsr dlssTraceWater(PbrMaterial waterMat, HitState waterHit, float3 dir, SceneFrameInfo* frameInfo)
{
  DlssGlassPsr psr       = dlssTraceClearGlass(waterMat, waterHit, dir, false, 0xFFu);  // past the water is a view of its own (ptCameraView)
  const float3 N         = dot(waterMat.N, dir) < 0.0f ? waterMat.N : -waterMat.N;
  const float3 refracted = refract(dir, N, waterMat.ior1 / waterMat.ior2);
  if(worldHasSea(frameInfo))
  {
    // a planet's sea: its floor is a mesh, which the chain found; the vertical is the planet's
    if(dot(refracted, refracted) <= 0.0f)
      return psr;
    const float3 up = seaUp(worldSea(frameInfo), waterHit.pos);
    if(dot(refracted, up) >= 0.0f)
      return psr;
    psr.through *= dlssWaterThrough(GROUND_WATER_ABSORPTION, psr.pathLength);
    if(psr.valid)
      psr.posDelta -= up * (dot(psr.posDelta, up)
                            * (1.0f - dlssSeenDepthRatio(abs(dot(dir, up)), abs(dot(refracted, up)), waterMat.ior2 / waterMat.ior1)));
    return psr;
  }
  if(dot(refracted, refracted) <= 0.0f || refracted.y >= 0.0f)
    return psr;  // reflected whole, or up out of the water: no floor that way
  const float floorT = infinitePlaneCrossing(waterHit.pos, refracted, INFINITE, frameInfo);
  if(floorT < 0.0f || (psr.valid && psr.pathLength <= floorT))
  {
    psr.through *= dlssWaterThrough(GROUND_WATER_ABSORPTION, psr.pathLength);  // a mesh under the water
    // seen moving along the vertical by less, as its depth is seen (dlssSeenDepthRatio)
    if(psr.valid)
      psr.posDelta.y *= dlssSeenDepthRatio(abs(dir.y), abs(refracted.y), waterMat.ior2 / waterMat.ior1);
    return psr;
  }
  // The ground's colour, metal and roughness (groundMaterial's dry ground: the floor under the water)
  const float3      up     = float3(0.0f, 1.0f, 0.0f);
  const PbrMaterial ground = defaultPbrMaterial(frameInfo->infinitePlaneBaseColor, frameInfo->infinitePlaneMetallic,
                                                frameInfo->infinitePlaneRoughness, up, up);
  psr.valid          = true;
  psr.albedo         = rrGuideAlbedo(ground.baseColor, ground.metallic);
  psr.specularAlbedo = dlssSpecularAlbedo(ground, refracted);
  psr.normal         = float3(0.0f, 1.0f, 0.0f);
  psr.roughness      = frameInfo->infinitePlaneRoughness * frameInfo->infinitePlaneRoughness;
  psr.pathLength     = floorT;
  psr.seenLength     = floorT * dlssSeenScale(1.0f, waterMat.ior1, waterMat.ior2);
  psr.posDelta       = float3(0.0f);
  psr.through        = waterMat.baseColor * waterMat.transmissionTint * dlssWaterThrough(GROUND_WATER_ABSORPTION, floorT);
  return psr;
}

// The reflection of clear glass or the water's surface, traced as a mirror off its shading normal
// every DLSS frame: the path takes it on few of its samples (by its Fresnel, a few percent), so
// DLSS-RR's specular hit distance and reflection motion over windows and water came and went with them.
// Thin panes on the way are passed and alpha is resolved as the see-through chain does
// (dlssTraceSkipThinGlass); the floor counts where it is nearer.
struct DlssMirror
{
  float  hitDist = 65504.0f;      // To what it reflects; 65504 for the sky, as the path's capture gives it
  float3 delta   = float3(0.0f);  // Its image's motion, previous position less current (mirrorImageDelta)
};

DlssMirror dlssTraceMirror(PbrMaterial mat, HitState surface, float3 dir, float3 surfaceDelta, SceneFrameInfo* frameInfo)
{
  // = {}: Slang applies a struct's member defaults only to an initialised declaration, and a ray to the
  // sky leaves both as they are (a bare `DlssMirror result;` gave RR whatever the registers held there)
  DlssMirror   result = {};
  const float3 N   = dot(mat.N, dir) < 0.0f ? mat.N : -mat.N;
  const float3 Ng  = dot(surface.geonrm, dir) < 0.0f ? surface.geonrm : -surface.geonrm;
  float3       out = reflect(dir, N);
  if(dot(out, Ng) <= 0.0f)
    out = reflect(dir, Ng);  // a bump tilted past the view: the face's own

  RayDesc ray;
  ray.Origin         = safeOffsetRay(surface.pos, Ng, surface.offsetDistance);
  ray.Direction      = out;
  ray.TMin           = 0.0f;
  ray.TMax           = INFINITE;
  int        glass   = 0;
  float3     through = float3(1.0f);
  HitPayload payload = dlssTraceSkipThinGlass(ray, glass, through, 0xFFu);  // a reflection is a view of its own

  const float floorT = infinitePlaneCrossing(ray.Origin, out, payload.hitT, frameInfo);
  if(floorT > 0.0f)
  {
    result.hitDist = floorT;
    result.delta   = mirrorImageDelta(float3(0.0f), surfaceDelta, N);  // the floor stays put
  }
  else if(payload.hitT != INFINITE)
  {
    GltfRenderNode      node  = pushConst.gltfScene->renderNodes[payload.rnodeID];
    GltfRenderPrimitive prim  = pushConst.gltfScene->renderPrimitives[payload.rprimID];
    const float3        barys = float3(1.0 - payload.bary.x - payload.bary.y, payload.bary.x, payload.bary.y);
    const float3        pos   = ray.Origin + out * payload.hitT;
    const float3 hitDelta = dlssPrevHitPos(node, prim, payload.rnodeID, payload.rprimID, payload.primitiveID, barys, pos) - pos;
    result.hitDist        = min(payload.hitT, 65504.0f);  // a half float's range, where the guide keeps it
    result.delta          = mirrorImageDelta(hitDelta, surfaceDelta, N);
  }
  return result;
}
#endif  // USE_DLSS_SHADER


//-----------------------------------------------------------------------
// Wireframe overlay
//-----------------------------------------------------------------------

#if WIREFRAME

float computeMeshWireframe(float4x4 objectToWorld, float3 v0, float3 v1, float3 v2, float2 bary, float hitT, float pixelAngle, float3 N, float3 V)
{
  float3 wp0 = mul(float4(v0, 1.0), objectToWorld).xyz;
  float3 wp1 = mul(float4(v1, 1.0), objectToWorld).xyz;
  float3 wp2 = mul(float4(v2, 1.0), objectToWorld).xyz;

  float3 barys = float3(1.0 - bary.x - bary.y, bary.x, bary.y);

  float3 e1 = wp1 - wp0;
  float3 e2 = wp2 - wp0;

  float worldFoot = hitT * pixelAngle / max(abs(dot(N, V)), 1e-3);

  float  twoArea  = length(cross(e1, e2));
  float3 edgesOpp = float3(length(wp2 - wp1), length(wp0 - wp2), length(wp1 - wp0));
  float3 deltas   = worldFoot * edgesOpp / max(twoArea, 1e-20);

  return processWireframe(WIREFRAME_PRESETS[WIREFRAME_THIN], barys, deltas);
}

#endif  // WIREFRAME


//-----------------------------------------------------------------------
// Camera and selection ray
//-----------------------------------------------------------------------

// Box-Muller transform: two uniform numbers in [0, 1] to two independent standard normal values.
// rand() returns exactly 0 once in 2^32 draws, and log(0) would make the sample infinite and the
// camera ray NaN. The floor is the smallest non-zero value rand() returns, which keeps r finite
// (about 6.7). It must be a normal float: a denormal such as 1e-38 is flushed to zero on the GPU.
float2 sampleGaussian(float2 u)
{
  const float r     = sqrt(-2.0f * log(max(u.x, 2.3283064e-10f)));
  const float theta = 2.0f * M_PI * u.y;
  return r * float2(cos(theta), sin(theta));
}


uint traceSelectionRay(IRaytracer raytracer, float2 samplePos, float2 imageSize)
{
  const bool isOrthographic = hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneIsOrthographic);
  RayDesc ray = getRay(samplePos, float2(0.5f), imageSize, pushConst.frameInfo->projInv, pushConst.frameInfo->viewInv, isOrthographic);
  HitPayload payload = {};
  raytracer.TraceLow(ray, payload);
  return (payload.hitT != INFINITE) ? uint(payload.rnodeID + 1) : 0;
}


//-----------------------------------------------------------------------
// Path trace iteration
//-----------------------------------------------------------------------

// Step results for the path tracing
enum PathStepResult
{
  eOutOfVolume,     // Continue tracing after volume processing
  eVolumeContinue,  // Continue tracing the ray through the volume
  eEarlyContinue,   // Early continue tracing the ray (infinite plane)
  eBreak,           // Break the path tracing
}


// Path tracer state
//
// isInside / volumeMedium / scatterBounces / guide are only carried in builds that
// actually use them. Each field dropped removes that many live registers from the
// per-thread state that survives across every Trace() call in the bounce loop,
// which is what determines warps-per-SM (occupancy) on the megakernel.
//
// isInside is conditional on either GLTF_USE_TRANSMISSION (toggled at refraction)
// or GLTF_USE_VOLUME (used to gate the in-volume scatter check).
//
// firstHitPos is always present (drives the selection/picking NDC depth) even
// when DLSS is disabled; it is written on the first hit (or by the
// primary-miss backplate path).
struct PathTracerState
{
  float3  radiance      = float3(0.0F, 0.0F, 0.0F);
#if USE_LIGHT_GROUPS
  // A still that keeps its lights apart: what of `radiance` the light group whose turn this sample is
  // gave (g_shareGroup, addLight). One group's, not every group's: see light_mix.h.slang.
  float3 share = float3(0.0F);
#endif
  float3  throughput    = float3(1.0F, 1.0F, 1.0F);
  float3  firstHitPos   = float3(1e34f);  // matches SampleResult::hitPosition sentinel
  float   lastSamplePdf = DIRAC;
  // What the last vertex's light pick gave the lights its BSDF ray can also reach, for that ray's MIS
  // weight. Read only when lastSamplePdf is not DIRAC, so only after a vertex that sampled the lights.
  LightPick lightPick    = {0.0F, 0.0F, 0.0F, float3(0.0F), float3(0.0F), false};
  float2  maxRoughness  = float2(0.0);
  // How rough the path's scattering has been (perceptual roughness, 0..1): the largest of the lobes
  // it sampled, a diffuse one and a scattering walk counting as 1 (Unreal's path roughness). It decides
  // which light the firefly clamp may cut (ePtClampIndirect) and, with ePtApproximateCaustics, how
  // rough later lobes are. `prefixIndirect`: the path was already indirect before its last event, which
  // is the class of the light that event's own ray reaches.
  float pathRoughness  = 0.0F;
  bool  prefixIndirect = false;
  // The length of the clear crossings (CLEAR_CROSSING_ROUGHNESS) since the vertex whose light sample the
  // next hit is weighed against: an emitter's MIS pdf converts by the whole distance from there.
  float nullDistance = 0.0F;
  bool    solid         = true;
  bool    firstHitHazed = true;  // false when the camera ray landed on the shadow catcher
  RayCone cone          = {0.0F, pushConst.pixelAngle};
  int     surfaceDepth  = 0;
#if GLTF_USE_HAIR
  int hairBounces = 0;  // fibre events, on the hair's own budget (PathtracePushConstant::hairBudget)
#endif
#if GLTF_USE_TRANSMISSION
  int glassBounces = 0;  // clear-glass events, on the glass's own budget (PathtracePushConstant::glassBudget)
#endif
#if GLTF_USE_TRANSMISSION || GLTF_USE_VOLUME
  bool isInside = false;
#endif
  // Under the water's surface (groundHasWater): its absorption charges every segment outside a
  // mesh's own medium. Its own flag, so a medium entered under water (a leg's skin) leaves the path
  // in the water again. The surface's events go on a budget of their own, the glass's size.
  bool inWater      = false;
  int  waterBounces = 0;
#if GLTF_USE_VOLUME
  VolumeMedium volumeMedium = {};
  // Set on a scatter. Volume NEE is the only direct-light estimator for the walk, so an
  // environment or emitter hit while this is set contributes nothing. Cleared at the first
  // surface hit outside the medium, which is shaded on its own.
  bool exitedVolumeWalk = false;
  // The material whose medium the path entered (-1: none, or the camera's medium), and the one whose
  // medium it was in when it did (-1: none), which it is back in on leaving: medium_stack.h.slang.
  // Both change only where the path crosses a medium's boundary. The diffuse exit divides out the
  // first one's albedo, whatever surface the walk leaves through.
  int volumeMaterial = -1;
#if USE_NESTED_MEDIA
  int outerMaterial = -1;  // only in the kernel of a scene with a clear solid: -1 in any other
#endif
#endif
#if GLTF_USE_SCATTER
  int scatterBounces = 0;  // Scatter events of the current walk
#endif
#if GLTF_USE_VOLUME && GLTF_USE_SCATTER
  // Walk guiding (walk_guide.h.slang): the normal where the walk entered, facing out of the medium
  // (zero: a walk in the camera's medium, never guided), and what its last scatter drew the next step
  // with: 0 for no guiding (a walk's first step, or after the surface), else the guided over the phase
  // function's direction pdf, negative when the guided technique drew it
  float3 walkNormal = float3(0.0F);
  float  walkGuide  = 0.0F;
#endif
#if USE_GUIDE_SHADER
  GuideScratch guide = {};
#if USE_DLSS_SHADER
  float3 firstHitPosPrev = float3(1e34f);  // Previous-frame world position of the first hit (DLSS motion).
#endif
#endif
#if WIREFRAME
  float firstHitWireframeAlpha = 0.0;
#endif
#if USE_RADIANCE_CACHE
  // An update path of the bounce cache (radiance_cache.h.slang): the slot of the cell it feeds (-1: its
  // vertex is still to come; -2: it had one that found no slot), and its throughput and radiance at
  // that vertex, which its radiance at the end is measured against
  int    cacheSlot       = -1;
  float3 cacheThroughput = float3(0.0F);
  float3 cacheRadiance   = float3(0.0F);
#endif
};

struct BounceScratch
{
  bool   nextEventValid = false;
  bool   indirect       = false;  // The contribution reached the path after a rough bounce: the clamp may cut it
  uint   lightGroup     = 0u;     // The light group of the sampled light (DirectLight::group)
  float3 contribution   = float3(0.0F);
  // Keep shadow rays full precision: half packing erases the self-intersection offset.
  float3 shadowRayPos        = float3(0.0F);
  float3 shadowRayDir        = float3(0.0F);
  float  shadowRayDist       = 0.0F;
  uint   shadowRayMask       = 0xFFu;         // The instances that can shadow it (DirectLight::shadowMask)
  bool   shadowRayInside     = false;         // The shadow ray starts inside a medium...
  float3 shadowRayExtinction = float3(0.0F);  // ...of this extinction.
  // The thin preview's spread on skin (skin_spread.h.slang): the light sample's diffuse share, kept
  // out of `contribution`, and each channel's shadow at its own point of the skin, -1 for the shadow
  // ray's own (a channel the spread found no point for)
  float3 spreadContribution  = float3(0.0F);
  float3 spreadVisibility    = float3(-1.0F);
  bool   hairEvent           = false;         // This vertex was a fibre's and spent the hair budget, not a surface bounce
  bool   fibre               = false;         // This vertex was a fibre's, within the budget or past it
  bool   glassEvent          = false;         // This vertex was clear glass and spent the glass budget, not a surface bounce
  bool   waterEvent          = false;         // This vertex was the water's surface and spent its budget, not a surface bounce
  bool   cutout              = false;         // This vertex was an alpha-masked surface, not a fibre's: a leaf, a twig, a blade of grass
#if USE_LIGHT_RIS
  bool lightReuseWritten = false;  // This vertex wrote the pixel's record: its W goes to 0 if the shadow ray is blocked
#endif
};

// The glass's own budget (PathtracePushConstant::glassBudget, the host's ptGlassBounces): events on clear
// glass (smooth, transmissive, nothing scattering inside: the surfaces shadow rays pass straight through,
// CLEAR_CROSSING_ROUGHNESS) a path may take before they count as surface bounces, whichever lobe it took
// there. Each side of a pane is one, so under the live view's few bounces a second pane, and what is
// behind it, went black. A cornea is clear glass too.

// The hair's own budget (PathtracePushConstant::hairBudget, the host's ptHairBounces and
// ptHairBouncesDlss): fibre events a path may take before they count as surface bounces. The light a
// lock scatters between its fibres is the path's own (hair_bsdf.h.slang has no stand-in for it), and
// light hair sends most of it forward through the lock: under the surface limit it was cut after a
// few fibres. A clear fibre keeps its energy, so the roulette that follows the throughput never ended
// it and white hair took every event of the budget, each with a shadow ray through the hair: past the
// first HAIR_FREE_EVENTS a fibre's path continues at most with HAIR_RR_CAP, bounding its expected
// length whatever the hair's colour.
static const int   HAIR_FREE_EVENTS = 4;
static const float HAIR_RR_CAP      = 0.85F;

// Light that reaches the path while its roughness is at most this is direct: the first surface's, and
// that of surfaces seen through a mirror, glass or a cornea. Above it, light came by a rough bounce.
static const float DIRECT_PATH_ROUGHNESS = 0.1F;
// A path at least this rough meets a scattering medium as the thin-walled preview's diffuse lobes, not
// a random walk (ePtSimplifyScatter; Unreal's bSimplifySSS): its light is a bounce's, which blurs it anyway.
static const float SCATTER_SIMPLIFY_ROUGHNESS = 0.15F;

#if USE_LIGHT_GROUPS
// The light group whose share this sample's path notes (lightGroupOfSample; LIGHT_GROUP_COUNT: none)
static uint g_shareGroup = uint(LIGHT_GROUP_COUNT);
#endif

// Light of a light group that joins the path's radiance as it is (addRadiance clamps first; the air's
// and the haze's own come here). A still that keeps its lights apart (USE_LIGHT_GROUPS) notes the
// share of the group whose turn the sample is, and the Light tab's mix is applied to the images of them
// afterwards (light_mix.slang); any other frame takes the mix here, as if each light's own strength
// and colour had been changed.
void addLight(inout PathTracerState pt, float3 light, uint group)
{
#if USE_LIGHT_GROUPS
  pt.share += (group == g_shareGroup) ? light : float3(0.0F);
#else
  if(hasFlag(pushConst.frameInfo->flags, SceneFrameInfoFlags::eSceneLightMix))
    light *= pushConst.frameInfo->lightMix[group].xyz;
#endif
  pt.radiance += light;
}

// What the camera sees where its ray met nothing (tryPrimaryMissBackplate), in place of whatever the
// path held: the sky's light, as the mix has it
void setBackplate(inout PathTracerState pt, float3 light)
{
  pt.radiance = float3(0.0F);
#if USE_LIGHT_GROUPS
  pt.share = float3(0.0F);
#endif
  addLight(pt, light, uint(LIGHT_GROUP_SKY));
}

// What dims the path's light on its way to the camera (the air, the haze, clouds in front of it) dims
// every group's share alike
void dimRadiance(inout PathTracerState pt, float3 by)
{
  pt.radiance *= by;
#if USE_LIGHT_GROUPS
  pt.share *= by;
#endif
}

// Adds a contribution to the path's radiance. With ePtClampIndirect, an indirect one (`indirect`: the
// path's roughness before it is above DIRECT_PATH_ROUGHNESS) is scaled down to the clamp's level by
// its largest channel, keeping its colour; direct light never is (Unreal's FPathState::AccumulateRadiance).
// The clamp biases the mean where rare bright paths carry the light, so it cuts only bounced light.
//
// `group`: the light group (LIGHT_GROUP_*) of the light it came from.
void addRadiance(inout PathTracerState pt, float3 contribution, bool indirect, uint group)
{
  if(indirect && hasFlag(pushConst.flags, PathtracerFlags::ePtClampIndirect))
    contribution = clampToFirefly(contribution);
  addLight(pt, contribution, group);
}

// Safe accessor for pt.isInside. The field only exists when GLTF_USE_TRANSMISSION or
// GLTF_USE_VOLUME is compiled in (without those, a ray can never enter a medium so the
// answer is always false). Used by call sites that aren't themselves gated, e.g.
// MeshState construction in the mesh-hit path or the DLSS clear-glass guide.
bool ptIsInside(PathTracerState pt)
{
#if GLTF_USE_TRANSMISSION || GLTF_USE_VOLUME
  return pt.isInside;
#else
  return false;
#endif
}

#if GLTF_USE_VOLUME
// The media the path is in, for medium_stack.h.slang's rules
MediumState ptMedium(PathTracerState pt)
{
  MediumState s;
  s.inside  = pt.isInside;
  s.current = pt.volumeMaterial;
  s.outer   = -1;
#if USE_NESTED_MEDIA
  s.outer = pt.outerMaterial;
#endif
  return s;
}

// The medium of a material that only absorbs, from its row alone (as getShadowTransmission has it):
// the one a path is back in when it leaves a medium it entered inside it
VolumeMedium absorbingMedium(GltfShadeMaterial* material)
{
  VolumeMedium medium;
  medium.absorption         = float32_t3(volumeExtinctionCoefficient(material.attenuationColor, material.attenuationDistance));
  medium.scatterCoefficient = float32_t3(0.0F);
  medium.scatterAnisotropy  = float32_t(0.0F);
  return medium;
}

// Puts the path in `s`, which it did not enter through the surface at hand (ptEnterMedium's case): out
// of every medium, or back in the one around the one it leaves. Only a medium that absorbs is ever
// around another (a walk ends at the first front face it meets), so its row gives it.
void ptSetMedium(inout PathTracerState pt, MediumState s, GltfShadeMaterial* materials)
{
#if USE_NESTED_MEDIA
  pt.outerMaterial = s.outer;
#endif
  if(pt.isInside == s.inside && pt.volumeMaterial == s.current)
    return;  // the medium it is in already (the camera's has no row to read)
  pt.isInside       = s.inside;
  pt.volumeMaterial = s.current;
  pt.volumeMedium   = {};
  if(s.inside && s.current >= 0)
    pt.volumeMedium = absorbingMedium(materials + s.current);
}
#endif

// Whether the path has met nothing yet. Not surfaceDepth alone: a fibre or clear-glass event spends a
// budget of its own and leaves it at 0, and a ray leaving one is no camera ray. It sees no backplate
// (one that reached the sky replaced the path's light with the backdrop, so black hair showed the sky
// behind it) and captures no first hit.
bool ptOnCameraRay(PathTracerState pt)
{
  bool none = pt.surfaceDepth == 0;
#if GLTF_USE_HAIR
  none = none && pt.hairBounces == 0;
#endif
#if GLTF_USE_TRANSMISSION
  none = none && pt.glassBounces == 0;
#endif
  return none && pt.waterBounces == 0;
}

// Whether the path still looks as the camera does: on its camera ray, or past it through clear
// crossings alone (a pane, a lens, a film: nullDistance counts them since the last real event). A
// reflection is a view of its own, and so is what lies past the water's surface or a fibre. (A pane's
// reflection seen again through a second pane counts as the camera's: the counts can't tell the two
// apart, and a flag for it would ride with every path.)
bool ptCameraView(PathTracerState pt)
{
  bool view = pt.surfaceDepth == 0 && pt.waterBounces == 0;
#if GLTF_USE_HAIR
  view = view && pt.hairBounces == 0;
#endif
#if GLTF_USE_TRANSMISSION
  view = view && (pt.glassBounces == 0 || pt.nullDistance > 0.0F);
#endif
  return view;
}

// The TLAS instances the path's next ray can meet: while it looks as the camera does, not what the
// camera looks through (shaderio.h INSTANCE_MASK_CAMERA); every instance after that, so a wall hidden
// from the camera still shades, bounces light and shows in a mirror.
uint ptViewMask(PathTracerState pt)
{
  return ptCameraView(pt) ? uint(INSTANCE_MASK_CAMERA) : 0xFFu;
}

// The light a path's ray meets on sized lights before `tMax` (with `escaped`, the discs of
// directional ones too), each weighed against the light sample of the vertex the ray left. Without
// it the cone samples were their only technique, and they almost never land in a smooth lobe: a
// cornea, wet lips or chrome never showed the key. The sky's sun is the sky's disk, not this.
//
// The radiance is what the light sample carries from that vertex -- singleLightContribution's
// irradiance over the cone's solid angle, a spot's falloff and an IES profile read along the cone's
// axis -- so both techniques estimate the same light. After a delta event (no light sample to weigh
// against) the vertex is the ray's origin. A camera ray sees the lights with ePtLightsVisible only.
//
// `group`: the light group of the lamp that gave the most of it (two lamps of different groups on one
// ray are rare, and their light then counts as the brighter one's).
float3 sizedLightHits(RayDesc ray, float tMax, bool escaped, PathTracerState pt, out uint group)
{
  group = uint(LIGHT_GROUP_LAMPS);
  if(ptOnCameraRay(pt) && !hasFlag(pushConst.flags, PathtracerFlags::ePtLightsVisible))
    return float3(0.0F);
  float most = 0.0F;
  const bool   delta    = pt.lastSamplePdf == DIRAC;
  const float3 vertex   = delta ? ray.Origin : pt.lightPick.pos;
  const int    sunIndex = skySunPunctualIndex();
  float3       sum      = float3(0.0F);
  // A planet's other bodies (after the lamps): the one a ray leaving a vertex meets on its way out, if
  // it is one of the lights, its face as its light sample takes it; not after a delta event, as the
  // camera and a mirror see them with the sky (evalWorldSkyBehind), weight 1
  const int bodyBase = worldBodyLightBase();
  float     bodyT    = INFINITE;
  int       bodyHit  = -1;
  if(escaped && !delta && worldBodyLightCount() > 0)
    bodyHit = worldBodyAlong(ray.Origin, ray.Direction, INFINITE, pushConst.frameInfo, bodyT);
  for(int i = 0; i < punctualLightCount(); i++)
  {
    if(i >= bodyBase)
    {
      if(i - bodyBase != bodyHit)
        continue;
      const GltfLight body = getPunctualLightAt(i, vertex);
      if(!(max(body.color.x, max(body.color.y, body.color.z)) > 0.0F))
        continue;  // none of the lights, or under the vertex's horizon past the air
      const float3 radiance = worldBodyLightRadiance(bodyHit, ray.Origin, ray.Direction, bodyT);
      float        w        = 1.0F;
      if(!pt.lightPick.bsdfOnly)
        w = misBsdfWeight(pt.lastSamplePdf, sizedLightNeePdf(pt.lightPick, body, worldBodyOneMinusCos(length(body.position - vertex), body.radius)),
                          pushConst.frameInfo->estimator);
      sum += w * radiance;
      const float size = w * max(radiance.x, max(radiance.y, radiance.z));
      if(size > most)
      {
        most  = size;
        group = body.group;
      }
      continue;
    }
    const GltfLight light = getPunctualLight(i);
    if(i == sunIndex || !(light.intensity > 0.0F))
      continue;
    const bool directional = light.type == LightType::eLightTypeDirectional;
    if(directional && !escaped)
      continue;
    // a sphere's ray test first, its cone (a square root and a divide) only for one the ray meets:
    // nearly every light is passed by
    if(!directional && (!(light.radius > 0.0F) || sphereLightHitDistance(ray.Origin, ray.Direction, light.position, light.radius, tMax) < 0.0F))
      continue;
    const float omc = sizedLightOneMinusCos(directional, light.position, light.radius, light.angularSizeOrInvRange, vertex);
    if(!(omc > 0.0F))
      continue;
    if(directional && !directionalLightHit(ray.Direction, light.direction, omc))
      continue;
    // Facing the light, so nothing is culled: the light sample's own test was its pick's
    const float3 toLight = directional ? -light.direction : normalize(light.position - vertex);
    LightContrib contrib = singleLightContribution(light, vertex, toLight, float2(0.0F));
    if(all(contrib.intensity == float3(0.0F)))
      continue;
    const float3 radiance = contrib.intensity * evalIesFactor(pushConst.gltfScene, light, vertex) / (M_TWO_PI * max(omc, 1e-10F));
    // 1 also after a vertex that left the light to this ray (LightPick::bsdfOnly), before its share is rebuilt
    float w = 1.0F;
    if(!delta && !pt.lightPick.bsdfOnly)
      w = misBsdfWeight(pt.lastSamplePdf, sizedLightNeePdf(pt.lightPick, light, omc), pushConst.frameInfo->estimator);
    sum += w * radiance;
    const float size = w * max(radiance.x, max(radiance.y, radiance.z));
    if(size > most)
    {
      most  = size;
      group = light.group;
    }
  }
  return sum;
}

// Handles the in-volume segment before normal surface shading:
// - Always applies segment transmittance when GLTF_USE_VOLUME is enabled.
// - Handles scatter-only follow-up (cone advance, NEE, RR) when a real scatter happens.
// `freeFlight`: the step's free-flight distance when it was drawn before the trace (FreeFlight).
PathStepResult processVolumeSegment(IRaytracer raytracer, float hitDistance, inout RayDesc ray, inout PathTracerState pt, inout uint seed, FreeFlight freeFlight)
{
#if GLTF_USE_VOLUME
  if(pt.isInside && hasVolumeMedium(pt.volumeMedium))
  {
#if GLTF_USE_SCATTER
    // handleVolumeScatter may rotate/translate the ray during a true scatter event.
    // Keep the pre-scatter ray state for HG cosine evaluation and cone travel update.
    const float3 wiBeforeScatter     = ray.Direction;
    const float3 originBeforeScatter = ray.Origin;
#endif

    float  walkGuide  = 0.0F;
    float3 walkNormal = float3(0.0F);
#if GLTF_USE_SCATTER
    walkGuide  = pt.walkGuide;
    walkNormal = pt.walkNormal;
#endif
    const bool scattered = handleVolumeScatter(pt.volumeMedium, hitDistance, ray, pt.throughput, pt.lastSamplePdf, seed, freeFlight, walkGuide, walkNormal);
#if GLTF_USE_SCATTER
    pt.walkGuide = walkGuide;
#endif
    if(scattered)
    {
#if GLTF_USE_SCATTER
      pt.scatterBounces++;
      pt.nullDistance = 0.0F;  // a scatter is a vertex: the next light hit is weighed from here

      // Scatter events translate the cone through the medium segment (no slant correction).
      pt.cone.width += pt.cone.spreadAngle * length(ray.Origin - originBeforeScatter);
      // With the diffuse exit the walk gathers nothing inside: the surface it leaves through is
      // shaded instead (gltf_pathtrace.slang), with the usual surface NEE and MIS.
      if(!hasFlag(pushConst.flags, PathtracerFlags::ePtVolumeDiffuseExit))
      {
        pt.exitedVolumeWalk = true;
        // A walk leaves the path's roughness as it was: under a surface seen directly, its light is direct
        uint         lightGroup = 0u;
        const float3 gathered   = volumeScatterNEE(raytracer, pt.volumeMedium, ray.Origin, wiBeforeScatter, pt.throughput, seed, lightGroup);
        addRadiance(pt, gathered, pt.pathRoughness > DIRECT_PATH_ROUGHNESS, lightGroup);
      }
      else
        pt.lastSamplePdf = DIRAC;  // no light sample at this scatter: a light the next segment reaches has weight 1
      // A scatter in a medium no surface walk entered (the camera's) is a diffuse event like any other
      if(pt.volumeMaterial < 0)
      {
        pt.prefixIndirect = pt.pathRoughness > DIRECT_PATH_ROUGHNESS;
        pt.pathRoughness  = 1.0F;
      }

      if(pt.scatterBounces >= VOLUME_FREE_BUDGET)
      {
        float rrPcont = min(max(pt.throughput.x, max(pt.throughput.y, pt.throughput.z)) + RR_PCONT_FLOOR, RR_PCONT_CAP_VOLUME);
        if(rand(seed) >= rrPcont)
          return PathStepResult.eBreak;
        pt.throughput /= rrPcont;
      }
      if(pt.scatterBounces >= VOLUME_HARD_CAP)
        return PathStepResult.eBreak;
      return PathStepResult.eVolumeContinue;  // skips surface-depth increment in the main loop
#endif                                        // GLTF_USE_SCATTER
    }
  }
#endif  // GLTF_USE_VOLUME

  return PathStepResult.eOutOfVolume;
}


// Primary ray missed geometry: DLSS far hit + optional backplate (not part of the lighting integral).
// Returns true when radiance is final and path tracing should stop.
bool tryPrimaryMissBackplate(RayDesc ray, SceneFrameInfo* frameInfo, inout PathTracerState pt)
{
  pt.solid = false;
  // Sky/background: represent it as a point at infinity along the (world-space) view direction.
  // processPixel projects this with w=0 (camera translation cancels). NDC depth for a miss is written
  // as far (1.0) on the !hasSolidHit branch, so this value is consumed only by motion vectors.
  pt.firstHitPos = ray.Direction;
#if USE_GUIDE_SHADER && USE_DLSS_SHADER
  // Sky is fixed in world space; the previous-frame view direction is identical (w=0 yields camera-only motion).
  pt.firstHitPosPrev = ray.Direction;
#endif

  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseSolidBackground))
  {
    setBackplate(pt, frameInfo->backgroundColor);
    return true;
  }

  // Authored sky: the visible background is evaluated analytically, sun and all. Sampling the
  // baked lat-long here instead would show a sky with no sun in it -- see sky_background.h.slang.
  if(hasAuthoredSkyBackground(frameInfo->envSkyType))
  {
    const float3 dir = quatRotateInverse(frameInfo->envRotation, ray.Direction);
    setBackplate(pt, evalAuthoredSkyBackground(dir, frameInfo) * frameInfo->envIntensity);
    return true;
  }

  // (Not with a planet in the scene: its sky is seen from where the camera is, and a blurred copy of
  // the origin's has the origin's ground across half of it. sky_world.h.slang)
  if(hasFlag(frameInfo->flags, SceneFrameInfoFlags::eSceneUseHdrEnvironment) && frameInfo->envBlur > 0 && !skyHasWorld(frameInfo))
  {
    float3 dir = quatRotateInverse(frameInfo->envRotation, ray.Direction);
    float2 uv  = getSphericalUv(dir);
    // The physical sky's disk is not in its baked image, so it is added here as on the unblurred
    // path; a no-op for every other environment.
    const float3 blurred = smoothHDRBlur(texturesHdr[HDR_IMAGE_INDEX], uv, frameInfo->envBlur).xyz;
    float3       sunDisk = evalSunDiskBackground(dir, frameInfo);
    if(any(sunDisk > 0.0F))  // (the clouds read only for a ray in the disk)
      sunDisk *= cloudSunShare(ray.Origin, frameInfo);
    setBackplate(pt, (blurred + sunDisk) * frameInfo->envIntensity);
    return true;
  }

  return false;
}

SampleResult packSampleResult(PathTracerState pt)
{
  SampleResult sampleResult = {};
  sampleResult.radiance     = float4(pt.radiance, pt.solid ? 1 : 0);
#if USE_LIGHT_GROUPS
  sampleResult.share = pt.share;
#endif
  sampleResult.hitPosition  = pt.firstHitPos;
#if USE_GUIDE_SHADER
#if USE_DLSS_SHADER
  sampleResult.hitPositionPrev = pt.firstHitPosPrev;
#endif
  sampleResult.guideOutput.albedo          = float16_t4(pt.guide.albedo, pt.solid ? 1.0h : 0.0h);
  sampleResult.guideOutput.normalRoughness = pt.guide.normalRoughness;
#if USE_DLSS_SHADER
  sampleResult.guideOutput.specularAlbedo  = pt.guide.specularAlbedo;
  sampleResult.guideOutput.specularHitDist = pt.guide.specularHitDist;
  sampleResult.guideOutput.specularDelta   = pt.guide.specularDelta;
#if MAT_EXT_DLSS_NR
  sampleResult.guideOutput.nrMask = pt.guide.nrMask;
#endif  // MAT_EXT_DLSS_NR
  sampleResult.guideOutput.responsivity = pt.guide.responsivity;
  sampleResult.guideOutput.psrValid = pt.guide.psrValid;
  sampleResult.guideOutput.psrPos   = pt.guide.psrPos;
#endif  // USE_DLSS_SHADER
#endif  // USE_GUIDE_SHADER
  return sampleResult;
}


#endif  // PATHTRACE_FUNCTIONS_H
