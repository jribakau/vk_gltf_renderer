/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

/*-------------------------------------------------------------------------------------------------
glTF material evaluator (local fork, originally derived from nvpro_core2/nvshaders/pbr_material_eval.h.slang).

Samples the textures referenced by GltfShadeMaterial and returns a PbrMaterial struct for
the BSDF functions. The input is glTF-specific (KHR_materials_* extensions, UV transforms,
spec-gloss conversion); the output PbrMaterial is the generic BSDF interface defined in
nvpro_core2.

Compiled as C++ too (figure/tools/closure_probe.cpp), so keep it a polyglot: the numbers the unit
tests and the library sweep read a material's closure by.

Design notes for the fork:
 - pbrMat is initialized with defaultPbrMaterial() (instead of being left uninitialized as
   upstream) so gating out an extension block with MAT_EXT_* cannot leave PbrMaterial fields
   undefined when downstream BSDF code reads them.
 - PbrMaterial and the BSDF interface still live in nvpro_core2; we keep including
   nvshaders/pbr_material_types.h.slang.
 - Extension-specific branches are wrapped in #if MAT_EXT_*. The matching field is only
   present on GltfShadeMaterial when the same flag is 1, so host and device must be built
   with consistent flags.

-------------------------------------------------------------------------------------------------*/

#ifndef GLTF_MATERIAL_EVAL_H
#define GLTF_MATERIAL_EVAL_H 1

#include "nvshaders/pbr_material_types.h.slang"
#include "gltf_scene_io.h.slang"
#include "gltf_eval_config.h"
#include "thin_scatter.h.slang"
#include "skin_albedo.h.slang"
#if GLTF_USE_FLAKES
#include "flake_noise.h.slang"
#endif

/*-------------------------------------------------------------------------------------------------
# `MICROFACET_MIN_ROUGHNESS` Define
> Minimum roughness for microfacet models.
-------------------------------------------------------------------------------------------------*/
#define MICROFACET_MIN_ROUGHNESS 0.0014142f

#if GLTF_USE_PROCEDURAL
// FV water's response, set by eye as sweat's (figure/materials/procedural.cpp): the damp skin's tint and
// the roughness its lobes go down to; a dome's coat (water's 2% head on, half the coat's fixed 4%) and
// its roughness.
static const float3 WATER_FILM_TINT      = float3(0.88F, 0.86F, 0.85F);
static const float  WATER_FILM_ROUGHNESS = 0.2F;
static const float  WATER_COAT           = 0.5F;
static const float  WATER_DROP_ROUGHNESS = 0.03F;
#endif


struct MeshState
{
  float3 N;      // Normal
  float3 T;      // Tangent
  float3 B;      // Bitangent
  float3 Ng;     // Geometric normal
  float2 tc[2];  // Texture coordinates
  bool   isInside = false;
  float  texGrad  = 0.0f;  // Ray footprint for SampleGrad; 0 -> mip 0 in path tracer, implicit HW mips in fragment
  float4 baseColorVertexMul = float4(1);  // COLOR_0 multiplier for baseColor or spec-gloss diffuse
  float4 masks              = float4(0);  // where procedural layers land, a channel each
  float4 water              = float4(0);  // FV water at the point (sampleWater, water.h.slang)
};


/*-------------------------------------------------------------------------------------------------
# `NO_TEXTURES` Define
> Define this before including `gltf_material_eval.h` to use a color of `float4(1.0f)`
> for everything instead of reading textures.
-------------------------------------------------------------------------------------------------*/
#ifndef NO_TEXTURES
#define USE_TEXTURES
#endif

// KHR_texture_transform: map a raw texture coordinate into the material's UV space.
// Shared by getTexture() (color path) and the direct texture reads in the alpha/shadow
// paths (pathtrace_functions.h.slang) so both apply the same offset/rotation/scale.
float2 applyTextureTransform(GltfTextureInfo textureInfo, float2 tt)
{
#if GLTF_USE_TEXTURE_TRANSFORM
  tt = mul(float3(tt, 1), textureInfo.uvTransform).xy;
#endif
  return tt;
}

#ifdef RASTER_PIPELINE
static float g_rasterMipBias = 0.0F;  // SceneFrameInfo::rasterMipBias, set by the fragment shader before it reads
#endif

float4 getTexture(Texture2D images[], SamplerState samplers[], GltfTextureInfo textureInfo, float2 texCoords[2], float texGrad)
{
#ifdef USE_TEXTURES
  // Images and samplers are now separate bindless arrays (see GltfTextureInfo.index / samplerIndex).
  // The path tracer shades a different material per lane, so the indices must be marked non-uniform:
  // without it, AMD applies one lane's descriptor to the whole wave (blocky texture seams).
  Texture2D    tex     = images[NonUniformResourceIndex(textureInfo.index)];
  SamplerState sampler = samplers[NonUniformResourceIndex(textureInfo.samplerIndex)];
  float2       tt      = applyTextureTransform(textureInfo, texCoords[textureInfo.texCoord]);
  if(texGrad > 0.0f)
  {
#if GLTF_USE_TEXTURE_TRANSFORM
    float2 ddx_uv = textureInfo.uvTransform[0] * texGrad;
    float2 ddy_uv = textureInfo.uvTransform[1] * texGrad;
    return tex.SampleGrad(sampler, tt, ddx_uv, ddy_uv);
#else
    float2 ddx_uv = float2(texGrad, 0.0f);
    float2 ddy_uv = float2(0.0f, texGrad);
    return tex.SampleGrad(sampler, tt, ddx_uv, ddy_uv);
#endif
  }
  // texGrad == 0 means "use the sharpest mip". In a fragment shader (RASTER_PIPELINE) the
  // implicit-LOD Sample() has valid quad derivatives and yields proper hardware mipmapping.
  // In the path tracer (compute Ray Query / raygen Ray Tracing) there are no such derivatives:
  // raygen falls back to mip 0, but a compute dispatch emits quad derivatives that explode at
  // geometry silhouettes/discontinuities, snapping to the coarsest mip and flattening the
  // texture to its average (~base color). Force explicit mip 0 there so both RT paths match.
#ifdef RASTER_PIPELINE
  return tex.SampleBias(sampler, tt, g_rasterMipBias);
#else
  return tex.SampleLevel(sampler, tt, 0.0f);
#endif
#else
  return float4(1.0F);
#endif
}

// A texture's mean over the whole image: its last mip (the samplers leave the LOD unclamped)
float4 getTextureMean(Texture2D images[], SamplerState samplers[], GltfTextureInfo textureInfo)
{
#ifdef USE_TEXTURES
  Texture2D    tex     = images[NonUniformResourceIndex(textureInfo.index)];
  SamplerState sampler = samplers[NonUniformResourceIndex(textureInfo.samplerIndex)];
  return tex.SampleLevel(sampler, float2(0.5F, 0.5F), 32.0F);
#else
  return float4(1.0F);
#endif
}

// Toksvig: how far a mip's averaged normals spread, from how short their average is. The variance of
// their slopes along each axis, (1 - |n|) / |n|; a lobe of GGX alpha takes it as alpha^2 + 2 variance
// (Beckmann's slopes vary by alpha^2 / 2 along each). A normal map says so only where the cooker made
// its mips from unit texels (normalLength, eTexInfoCookedMips): a two-channel one is rebuilt unit
// length, and a raw source's texels are short themselves (HID Kelly's pore map's average 0.90), so 0.
float toksvigVariance(float3 n, GltfTextureInfo textureInfo)
{
  if((textureInfo.flags & TextureInfoFlagBits::eTexInfoCookedMips) == 0 || (textureInfo.flags & TextureInfoFlagBits::eTexInfoTwoChannelSource) != 0)
    return 0.0F;
  const float len = min(length(n), 1.0F);
  return (1.0F - len) / max(len, 1e-3F);
}

// What a footprint's mip averaged away of a normal map's relief (toksvigVariance), for a sample at
// that footprint. At mip 0 (texGrad 0, as the path tracer samples every hit while ptTexGradScale is 0,
// the app's) nothing was averaged, a pixel's own samples resolve the relief, and a texel's length is
// only its encoding's error: BC7 leaves a sweat bead's texels 13 times the variance their 8-bit normals
// hold (0.012 against 0.0009), which read as a coat of roughness 0.33 over water's 0.04.
float footprintVariance(float3 n, GltfTextureInfo textureInfo, float texGrad)
{
  return texGrad > 0.0F ? toksvigVariance(n, textureInfo) : 0.0F;
}

/*-------------------------------------------------------------------------------------------------
 * Check if a texture is present.
 * -------------------------------------------------------------------------------------------------*/
bool isTexturePresent(uint16_t tinfo)
{
  return tinfo > 0;
}

/*-------------------------------------------------------------------------------------------------
 * Finish decoding a tangent-space normal that has already been mapped from [0,1] to [-1,1].
 *
 * Two-channel formats (BC5, R8G8, EAC_R11G11) are the standard way to ship normal maps: only X and
 * Y are stored and Z is implied. Vulkan samples their missing blue channel as 0, which decodes to
 * Z = -1 and flips the normal into the surface, so it has to be rebuilt from the unit-length
 * assumption. The residency marks those textures with eTexInfoTwoChannelSource; three-channel maps carry
 * an authored Z and are returned untouched.
 * -------------------------------------------------------------------------------------------------*/
float3 decodeTangentSpaceNormal(float3 normal_vector, GltfTextureInfo textureInfo)
{
  if((textureInfo.flags & TextureInfoFlagBits::eTexInfoTwoChannelSource) != 0)
  {
    normal_vector.z = sqrt(saturate(1.0F - normal_vector.x * normal_vector.x - normal_vector.y * normal_vector.y));
  }
  // FV_texture_flip_green: the same as inverting the green channel of the image (255 - G).
  if((textureInfo.flags & TextureInfoFlagBits::eTexInfoFlipGreen) != 0)
  {
    normal_vector.y = -normal_vector.y;
  }
  return normal_vector;
}

#if GLTF_USE_DETAIL || GLTF_USE_PROCEDURAL
/*-------------------------------------------------------------------------------------------------
 * FV_materials_detail: bend a shading normal `N` by a tangent-space detail normal `d`, in the
 * surface's tangent frame (`T`, `B`) made orthogonal to `N`. Layering on the already bent normal
 * keeps the detail on top of the base normal map instead of replacing it.
 * -------------------------------------------------------------------------------------------------*/
float3 applyDetailNormal(float3 N, float3 T, float3 B, float3 d)
{
  float3 t = normalize(T - N * dot(N, T));
  float3 b = cross(N, t);
  if(dot(b, B) < 0.0F)
    b = -b;
  return normalize(t * d.x + b * d.y + N * d.z);
}
#endif

// multiToSingleScatterAlbedo and faceOnSingleScatterAlbedo: skin_albedo.h.slang

#if GLTF_USE_SPECULAR_GLOSSINESS
/*-------------------------------------------------------------------------------------------------
 * Convert PBR specular glossiness to metallic-roughness
 * -------------------------------------------------------------------------------------------------*/
float3 convertSGToMR(float3 diffuseColor, float3 specularColor, float glossiness, NVSHADERS_OUT_TYPE(float) metallic, NVSHADERS_OUT_TYPE(float2) roughness)
{
  const float dielectricSpecular = 0.04f;

  // Compute metallic factor
  float specularIntensity = max(specularColor.r, max(specularColor.g, specularColor.b));
  float isMetal           = smoothstep(dielectricSpecular + 0.01f, dielectricSpecular + 0.05f, specularIntensity);
  metallic                = isMetal;

  // Compute base color
  float3 baseColor;
  if(metallic > 0.0f)
  {
    baseColor = specularColor;
  }
  else
  {
    baseColor = diffuseColor / (1.0f - dielectricSpecular * (1.0f - metallic));
    baseColor = clamp(baseColor, 0.0f, 1.0f);
  }

  // floored as the metallic-roughness branch is: at glossiness 1 (the extension's default) alpha 0
  // would make every GGX evaluation NaN
  float r   = max(1.0f - glossiness, MICROFACET_MIN_ROUGHNESS);
  roughness = float2(r * r);

  return baseColor;
}
#endif

/*-------------------------------------------------------------------------------------------------
# Function `evaluateMaterial`
> From the incoming `material` and `mesh` info, return a `PbrMaterial` struct for the BSDF system.
-------------------------------------------------------------------------------------------------*/
// The size of the bumps a skin's normal map draws (pores, fine wrinkles), in metres: what the thin
// preview of a FV_materials_subsurface medium measures its scatter distance against
static const float PREVIEW_BUMP_SCALE = 0.0005;

PbrMaterial evaluateMaterial(GltfShadeMaterial material, MeshState state, Texture2D images[], SamplerState samplers[], GltfTextureInfo* texInfos, bool scatterAsThin = false,
                             bool skinFaceOn = false)
{
  // Start from a fully-initialized material so that gating out any extension with MAT_EXT_*
  // cannot leave downstream BSDF reads undefined.
  PbrMaterial pbrMat = defaultPbrMaterial();

#if GLTF_USE_SPECULAR_GLOSSINESS
  // KHR_materials_pbrSpecularGlossiness (deprecated)
  if(material.pbrModel == PbrModel::ePbrModelSpecularGlossiness)
  {
    float4 diffuse    = material.pbrDiffuseFactor * state.baseColorVertexMul;
    float  glossiness = material.pbrGlossinessFactor;
    float3 specular   = material.pbrSpecularFactor;

    if(isTexturePresent(material.pbrDiffuseTexture))
    {
      diffuse *= getTexture(images, samplers, texInfos[material.pbrDiffuseTexture], state.tc, state.texGrad);
    }

    if(isTexturePresent(material.pbrSpecularGlossinessTexture))
    {
      float4 specularGlossinessSample =
          getTexture(images, samplers, texInfos[material.pbrSpecularGlossinessTexture], state.tc, state.texGrad);
      specular *= float3(specularGlossinessSample.rgb);
      glossiness *= specularGlossinessSample.a;
    }

    pbrMat.baseColor = convertSGToMR(diffuse.rgb, specular, glossiness, pbrMat.metallic, pbrMat.roughness);
    pbrMat.opacity   = diffuse.a;
  }
  else
#endif
  // This is the Metallic-Roughness
  {
    float4 baseColor = material.pbrBaseColorFactor * state.baseColorVertexMul;
    if(isTexturePresent(material.pbrBaseColorTexture))
    {
      baseColor *= getTexture(images, samplers, texInfos[material.pbrBaseColorTexture], state.tc, state.texGrad);
    }
    pbrMat.baseColor = baseColor.rgb;
    pbrMat.opacity   = baseColor.a;

    float roughness = material.pbrRoughnessFactor;
    float metallic  = material.pbrMetallicFactor;
    if(isTexturePresent(material.pbrMetallicRoughnessTexture))
    {
      float4 metallicRoughnessSample =
          getTexture(images, samplers, texInfos[material.pbrMetallicRoughnessTexture], state.tc, state.texGrad);
      roughness *= metallicRoughnessSample.g;
      metallic *= metallicRoughnessSample.b;
    }
    roughness        = max(roughness, MICROFACET_MIN_ROUGHNESS);
    pbrMat.roughness = float2(roughness * roughness);
    pbrMat.metallic  = clamp(metallic, 0.0F, 1.0F);
  }

#if GLTF_USE_EDGE_TINT
  // FV_materials_edge_tint: a named metal's dip toward grazing (f82Fresnel), in OpenPBR's range
  pbrMat.edgeTint = clamp(material.edgeTintFactor, float3(0.0F), float3(1.0F));
#endif

  pbrMat.occlusion = material.occlusionStrength;
  if(isTexturePresent(material.occlusionTexture))
  {
    float occlusion  = getTexture(images, samplers, texInfos[material.occlusionTexture], state.tc, state.texGrad).r;
    pbrMat.occlusion = 1.0 + pbrMat.occlusion * (occlusion - 1.0);
  }

  // Normal Map
  pbrMat.N                = state.N;
  pbrMat.T                = state.T;
  pbrMat.B                = state.B;
  pbrMat.Ng               = state.Ng;
  pbrMat.Ns               = state.N;
  bool needsTangentUpdate = false;

  if(isTexturePresent(material.normalTexture))
  {
    GltfTextureInfo normalTexInfo = texInfos[material.normalTexture];
    float3          normal_vector = getTexture(images, samplers, normalTexInfo, state.tc, state.texGrad).xyz;
    normal_vector                 = normal_vector * 2.0F - 1.0F;
    normal_vector                 = decodeTangentSpaceNormal(normal_vector, normalTexInfo);
    normal_vector *= float3(material.normalTextureScale, material.normalTextureScale, 1.0F);
    float3x3 tbn       = float3x3(state.T, state.B, state.N);
    pbrMat.N           = normalize(mul(normal_vector, tbn));
    needsTangentUpdate = true;  // Mark that we need to update T and B due to normal perturbation
  }
  // how steep the relief bending N is, the whole map's (0 without one, negative where unknown): its
  // own shadow on the diffuse lobe (bumpShadowing)
  pbrMat.bumpSlopeVariance = material.normalSlopeVariance;

#if GLTF_USE_DETAIL
  // FV_materials_detail (Figure Viewer, for DAZ PBRSkin): a detail normal map, tiled through its
  // KHR_texture_transform, bends the normal on top of the normal map, and a roughness multiplier
  // applies under the same weight. The clearcoat block below layers the same detail on its normal.
  float  detailWeight       = 0.0F;
  float3 detailNormal       = float3(0.0F, 0.0F, 1.0F);
  float  detailRoughnessMul = 1.0F;
  // What a detail map's relief spreads highlights by beyond the normal it bends, as every lobe's
  // roughness, after the films it bends as well (detailVariance, below the coat block). A mip of the
  // map averages the relief under a footprint, which the normal can no longer show: that part, where a
  // footprint picks the mip (footprintVariance; at mip 0, the app's, none). On skin shaded as the thin
  // preview the relief doesn't bend the normal at all (a fine relief at one sample a pixel only
  // shimmers under DLSS): all of it, the whole map's, from its last mip.
  float detailVariance    = 0.0F;
  bool  reliefAsRoughness = false;
#if GLTF_USE_SCATTER
  reliefAsRoughness = scatterAsThin && any(material.scatterDistance > 0.0F);
#endif
  if(material.detailWeightFactor > 0.0F)
  {
    detailWeight = material.detailWeightFactor;
    if(isTexturePresent(material.detailWeightTexture))
    {
      detailWeight *= getTexture(images, samplers, texInfos[material.detailWeightTexture], state.tc, state.texGrad).r;
    }
    if(isTexturePresent(material.detailNormalTexture))
    {
      GltfTextureInfo detailTexInfo = texInfos[material.detailNormalTexture];
      const float     slopeScale    = material.detailNormalScale * detailWeight;
      if(reliefAsRoughness)
      {
        // the whole map's variance: its last mip's
        const float3 mean = decodeTangentSpaceNormal(getTextureMean(images, samplers, detailTexInfo).xyz * 2.0F - 1.0F, detailTexInfo);
        detailVariance    = toksvigVariance(mean, detailTexInfo) * slopeScale * slopeScale;
      }
      else
      {
        detailNormal   = getTexture(images, samplers, detailTexInfo, state.tc, state.texGrad).xyz * 2.0F - 1.0F;
        detailNormal   = decodeTangentSpaceNormal(detailNormal, detailTexInfo);
        detailVariance = footprintVariance(detailNormal, detailTexInfo, state.texGrad) * slopeScale * slopeScale;
        detailNormal.x *= slopeScale;
        detailNormal.y *= slopeScale;
        pbrMat.N           = applyDetailNormal(pbrMat.N, state.T, state.B, detailNormal);
        needsTangentUpdate = true;
        // its slopes add to the normal map's, as independent reliefs' do
        if(pbrMat.bumpSlopeVariance >= 0.0F)
          pbrMat.bumpSlopeVariance = material.detailSlopeVariance < 0.0F ? -1.0F : pbrMat.bumpSlopeVariance + material.detailSlopeVariance * slopeScale * slopeScale;
      }
    }
    float roughnessMul = material.detailRoughnessFactor;
    if(isTexturePresent(material.detailRoughnessTexture))
    {
      roughnessMul *= getTexture(images, samplers, texInfos[material.detailRoughnessTexture], state.tc, state.texGrad).r;
    }
    detailRoughnessMul = lerp(1.0F, roughnessMul, detailWeight);
    // pbrMat.roughness holds alpha = roughness^2
    pbrMat.roughness = max(pbrMat.roughness * (detailRoughnessMul * detailRoughnessMul),
                           float2(MICROFACET_MIN_ROUGHNESS * MICROFACET_MIN_ROUGHNESS));
  }
#endif

#if GLTF_USE_PROCEDURAL
  // FV_materials_procedural: a layer over the surface, a film and beads on it, each with a mask
  // channel of its own. The amount grows the film out from where its mask is highest until, at 1, it
  // covers everything its mask touches, evenly (patches of film read as blotches); the beads follow
  // the body more closely and in clusters. The film is the surface itself made smoother and a little
  // darker, as wet skin is; the beads are water on it, in the clearcoat block below. The tile holds,
  // per bead, how early it appears (red; 0 between beads).
  float  proceduralFilm         = 0.0F;
  float  proceduralDrop         = 0.0F;
  float  proceduralDropVariance = 0.0F;
  float3 proceduralDropNormal   = float3(0.0F, 0.0F, 1.0F);
  if(material.proceduralAmount > 0.0F)
  {
    const float mask  = state.masks[material.proceduralChannel];
    const float reach = mask > 0.0F ? saturate(mask + 2.0F * material.proceduralAmount - 1.0F) : 0.0F;
    if(reach > 0.0F)
    {
      proceduralFilm = smoothstep(0.15F, 0.7F, reach);
      // the beads reach more slowly: at 1, all of them where their mask is high, the smallest elsewhere
      const float dropReach = min(reach, saturate(state.masks[material.proceduralDropChannel] + 1.2F * material.proceduralAmount - 1.0F));
      float       early     = 0.0F;
      if(dropReach > 0.0F && isTexturePresent(material.proceduralCoverTexture))
        early = getTexture(images, samplers, texInfos[material.proceduralCoverTexture], state.tc, state.texGrad).r;
      proceduralDrop = saturate((early - (1.0F - dropReach)) / 0.04F);
#if GLTF_USE_SCATTER && !defined(RASTER_PIPELINE)
      // as the detail layer: a droplet at one sample a pixel only shimmers under DLSS
      if(scatterAsThin && any(material.scatterDistance > 0.0F))
        proceduralDrop = 0.0F;
#endif
      if(proceduralDrop > 0.0F && isTexturePresent(material.proceduralNormalTexture))
      {
        GltfTextureInfo dropInfo = texInfos[material.proceduralNormalTexture];
        float3          raw      = getTexture(images, samplers, dropInfo, state.tc, state.texGrad).xyz * 2.0F - 1.0F;
        // Toksvig where a footprint picks the mip: it averages the beads' normals, and how short that
        // leaves them is how much they vary under it, which goes into the coat's roughness at the
        // slopes the normal is bent by. At mip 0 (the app's) a pixel's samples see each bead's glint.
        const float dropScale  = material.proceduralNormalScale * proceduralDrop;
        proceduralDropVariance = footprintVariance(raw, dropInfo, state.texGrad) * dropScale * dropScale;
        proceduralDropNormal   = decodeTangentSpaceNormal(raw, dropInfo);
        proceduralDropNormal.x *= dropScale;
        proceduralDropNormal.y *= dropScale;
      }
      pbrMat.baseColor *= lerp(float3(1.0F), material.proceduralTint, proceduralFilm);
      // pbrMat.roughness holds alpha = roughness^2
      const float filmAlpha = material.proceduralFilmRoughness * material.proceduralFilmRoughness;
      pbrMat.roughness += (min(pbrMat.roughness, float2(filmAlpha)) - pbrMat.roughness) * proceduralFilm;
    }
  }
  // FV water (water.h.slang): rain's beads and tracks over whatever the surface has. The damp is a film
  // as sweat's is, the skin's own lobes smoothed and a little darker; the domes are clear coats of their
  // own, in the coat block below. As a coat, a dome reflects but doesn't bend what is under it.
  const float waterFilm  = state.water.w;
  const float waterCover = state.water.z;
  if(waterFilm > 0.0F)
  {
    pbrMat.baseColor *= lerp(float3(1.0F), WATER_FILM_TINT, waterFilm);
    const float filmAlpha = WATER_FILM_ROUGHNESS * WATER_FILM_ROUGHNESS;
    pbrMat.roughness += (min(pbrMat.roughness, float2(filmAlpha)) - pbrMat.roughness) * waterFilm;
  }
#endif

  // Emissive term
  pbrMat.emissive = material.emissiveFactor;
  if(isTexturePresent(material.emissiveTexture))
  {
    pbrMat.emissive *= float3(getTexture(images, samplers, texInfos[material.emissiveTexture], state.tc, state.texGrad).rgb);
  }
  pbrMat.emissive = max(float3(0.0F), pbrMat.emissive);

#if GLTF_USE_VOLUME
  // KHR_materials_volume  set before the IOR block so the thin-walled check
  // (`pbrMat.thickness == 0`) drives the inside/outside IOR swap below. When GLTF_USE_VOLUME is
  // gated out, pbrMat.thickness stays at defaultPbrMaterial()'s 0.0 default and the swap is
  // correctly disabled.
  pbrMat.attenuationColor    = material.attenuationColor;
  pbrMat.attenuationDistance = material.attenuationDistance;
  pbrMat.thickness           = material.thicknessFactor;
#ifdef RASTER_PIPELINE
  // KHR_materials_volume: per-fragment thickness = thicknessFactor * thicknessTexture.g. It stands
  // in for the path length through the medium, which only the rasterizer cannot measure; a traced
  // ray gets it from hitT. thicknessFactor alone selects thin-walled vs. volume, so the path
  // tracer must not let a zero texel turn a volume thin-walled.
  if(isTexturePresent(material.thicknessTexture))
  {
    pbrMat.thickness *= getTexture(images, samplers, texInfos[material.thicknessTexture], state.tc, state.texGrad).g;
  }
#endif
#endif

#if GLTF_USE_SPECULAR
  // KHR_materials_specular
  // https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular
  pbrMat.specularColor = material.specularColorFactor;
  if(isTexturePresent(material.specularColorTexture))
  {
    pbrMat.specularColor *=
        float3(getTexture(images, samplers, texInfos[material.specularColorTexture], state.tc, state.texGrad).rgb);
  }

  pbrMat.specular = material.specularFactor;
  if(isTexturePresent(material.specularTexture))
  {
    pbrMat.specular *= getTexture(images, samplers, texInfos[material.specularTexture], state.tc, state.texGrad).a;
  }
#endif

  // Dielectric Specular -- inside/outside IOR swap is enabled only for materials with finite
  // KHR_materials_volume thickness (thickness > 0). Thin-walled (thickness == 0) materials
  // never swap, matching the glTF specification.
  float ior1 = 1.0F;  // IOR of the current medium (e.g., air)
#if GLTF_USE_IOR
  float ior2 = material.ior;
#else
  float ior2 = 1.5F;  // glTF default IOR when KHR_materials_ior is gated out
#endif
  if(state.isInside && (pbrMat.thickness > 0.0f))
  {
    ior1 = ior2;
    ior2 = 1.0F;
  }
  pbrMat.ior1 = ior1;
  pbrMat.ior2 = ior2;

#if GLTF_USE_TRANSMISSION
  // KHR_materials_transmission
  pbrMat.transmission = material.transmissionFactor;
  if(isTexturePresent(material.transmissionTexture))
  {
    pbrMat.transmission *= getTexture(images, samplers, texInfos[material.transmissionTexture], state.tc, state.texGrad).r;
  }
  pbrMat.plate = material.plate > 0.0F;  // FV_materials_pane; the BSDF reads it only where thin-walled (bsdfIsPlate)
#endif

  // KHR_materials_scatter is applied after KHR_materials_diffuse_transmission below, because the
  // thin-walled mode repurposes the diffuse-transmission lobes and must not be clobbered by it.

#if GLTF_USE_CLEARCOAT
  // KHR_materials_clearcoat
  pbrMat.clearcoat          = material.clearcoatFactor;
  pbrMat.clearcoatRoughness = material.clearcoatRoughness;
  pbrMat.Nc                 = pbrMat.N;
  pbrMat.clearcoatColor     = material.clearcoatColor;
  if(isTexturePresent(material.clearcoatColorTexture))
  {
    const float4 coatColor = getTexture(images, samplers, texInfos[material.clearcoatColorTexture], state.tc, state.texGrad);
    pbrMat.clearcoatColor *= float3(coatColor.x, coatColor.y, coatColor.z);
  }
  if(isTexturePresent(material.clearcoatTexture))
  {
    pbrMat.clearcoat *= getTexture(images, samplers, texInfos[material.clearcoatTexture], state.tc, state.texGrad).r;
  }
  if(isTexturePresent(material.clearcoatRoughnessTexture))
  {
    pbrMat.clearcoatRoughness *=
        getTexture(images, samplers, texInfos[material.clearcoatRoughnessTexture], state.tc, state.texGrad).g;
  }
  if(isTexturePresent(material.clearcoatNormalTexture))
  {
    // Per KHR_materials_clearcoat, the clearcoat normal map is a normal map of its own, in the
    // surface's tangent frame like normalTexture and scaled by its texture info's `scale`. It used
    // to tilt the base layer's already bent normal (pbrMat.Nc = pbrMat.N) with the unbent T and
    // B, which doubled the tilt when both layers share one normal map.
    float3x3        tbn           = float3x3(state.T, state.B, state.N);
    GltfTextureInfo normalTexInfo = texInfos[material.clearcoatNormalTexture];
    float3          normal_vector = getTexture(images, samplers, normalTexInfo, state.tc, state.texGrad).xyz;
    normal_vector                 = normal_vector * 2.0F - 1.0F;
    normal_vector                 = decodeTangentSpaceNormal(normal_vector, normalTexInfo);
    normal_vector *= float3(material.clearcoatNormalTextureScale, material.clearcoatNormalTextureScale, 1.0F);
    pbrMat.Nc = normalize(mul(normal_vector, tbn));
#if GLTF_USE_DETAIL
    if(detailWeight > 0.0F && !reliefAsRoughness && isTexturePresent(material.detailNormalTexture))
      pbrMat.Nc = applyDetailNormal(pbrMat.Nc, state.T, state.B, detailNormal);
#endif
  }
#if GLTF_USE_DETAIL
  pbrMat.clearcoatRoughness *= detailRoughnessMul;
#endif
  pbrMat.clearcoatRoughness = max(pbrMat.clearcoatRoughness, 0.001F);

  // The second specular lobe, on the base's normal
  pbrMat.specular2          = material.specular2Factor;
  pbrMat.specular2Roughness = material.specular2Roughness;
  if(isTexturePresent(material.specular2Texture))
  {
    pbrMat.specular2 *= getTexture(images, samplers, texInfos[material.specular2Texture], state.tc, state.texGrad).r;
  }
  if(isTexturePresent(material.specular2RoughnessTexture))
  {
    pbrMat.specular2Roughness *= getTexture(images, samplers, texInfos[material.specular2RoughnessTexture], state.tc, state.texGrad).g;
  }
#if GLTF_USE_DETAIL
  pbrMat.specular2Roughness *= detailRoughnessMul;
#endif
  pbrMat.specular2Roughness = max(pbrMat.specular2Roughness, 0.001F);

#if GLTF_USE_PROCEDURAL
  // The film smooths the tight lobe as it does the broad one. The beads are a coat of their own, a dome
  // each: water, so clear, with no colour and nothing under them changed but what a coat takes.
  pbrMat.specular2Roughness = lerp(pbrMat.specular2Roughness, min(pbrMat.specular2Roughness, material.proceduralFilmRoughness), proceduralFilm);
  pbrMat.specular2Roughness = lerp(pbrMat.specular2Roughness, min(pbrMat.specular2Roughness, WATER_FILM_ROUGHNESS), waterFilm);
  if(proceduralDrop > 0.0F)
  {
    const float dropAlpha     = material.proceduralDropRoughness * material.proceduralDropRoughness;
    // alpha^2 + 2 variance, as the detail's below (toksvigVariance), the coat's as roughness
    const float coatRoughness = sqrt(sqrt(dropAlpha * dropAlpha + 2.0F * proceduralDropVariance));
    pbrMat.clearcoat          = max(pbrMat.clearcoat, material.proceduralCoat * proceduralDrop);
    pbrMat.clearcoatRoughness = lerp(pbrMat.clearcoatRoughness, coatRoughness, proceduralDrop);
    pbrMat.Nc                 = applyDetailNormal(pbrMat.Nc, state.T, state.B, proceduralDropNormal);
  }
  // a rain dome over a sweat bead: the rain's
  if(waterCover > 0.0F)
  {
    pbrMat.clearcoat          = max(pbrMat.clearcoat, WATER_COAT * waterCover);
    pbrMat.clearcoatRoughness = lerp(pbrMat.clearcoatRoughness, WATER_DROP_ROUGHNESS, waterCover);
    const float2 slope        = state.water.xy;
    pbrMat.Nc                 = applyDetailNormal(pbrMat.Nc, state.T, state.B, float3(slope, sqrt(saturate(1.0F - dot(slope, slope)))));
  }
#endif
#endif

#if GLTF_USE_DETAIL
  // The relief as roughness (detailVariance above), on every lobe it bends, films and coats included. A
  // sweat film at roughness 0.22 over HID Kelly's pores (slopes of 0.21 a side, at her weight 0.6)
  // spreads to about 0.42 with all of the relief, which the moving view's preview, without the relief,
  // used to show as a film over no pores.
  if(detailVariance > 0.0F)
  {
    // pbrMat.roughness holds alpha = roughness^2; the coat's and the second lobe's are roughness
    pbrMat.roughness = sqrt(pbrMat.roughness * pbrMat.roughness + 2.0F * detailVariance);
#if GLTF_USE_CLEARCOAT
    const float coatAlpha     = pbrMat.clearcoatRoughness * pbrMat.clearcoatRoughness;
    const float secondAlpha   = pbrMat.specular2Roughness * pbrMat.specular2Roughness;
    pbrMat.clearcoatRoughness = sqrt(sqrt(coatAlpha * coatAlpha + 2.0F * detailVariance));
    pbrMat.specular2Roughness = sqrt(sqrt(secondAlpha * secondAlpha + 2.0F * detailVariance));
#endif
  }
#endif

#if GLTF_USE_IRIDESCENCE
  // KHR_materials_iridescence
  float iridescence          = material.iridescenceFactor;
  float iridescenceThickness = material.iridescenceThicknessMaximum;
  pbrMat.iridescenceIor      = material.iridescenceIor;
  if(isTexturePresent(material.iridescenceTexture))
  {
    iridescence *= getTexture(images, samplers, texInfos[material.iridescenceTexture], state.tc, state.texGrad).x;
  }
  if(isTexturePresent(material.iridescenceThicknessTexture))
  {
    const float t =
        getTexture(images, samplers, texInfos[material.iridescenceThicknessTexture], state.tc, state.texGrad).y;
    iridescenceThickness = lerp(material.iridescenceThicknessMinimum, material.iridescenceThicknessMaximum, t);
  }
  pbrMat.iridescence          = (iridescenceThickness > 0.0f) ? iridescence : 0.0f;
  pbrMat.iridescenceThickness = iridescenceThickness;
#endif

#if GLTF_USE_ANISOTROPY
  // KHR_materials_anisotropy
  float anisotropyStrength = material.anisotropyStrength;
  // If the anisotropyStrength == 0.0f (default), the roughness is isotropic.
  if(anisotropyStrength > 0.0F)
  {
    float2 anisotropyDirection = float2(1.0f, 0.0f);  // By default the anisotropy strength is along the tangent.
    if(isTexturePresent(material.anisotropyTexture))
    {
      const float4 anisotropyTex = getTexture(images, samplers, texInfos[material.anisotropyTexture], state.tc, state.texGrad);
      // .xy encodes the direction in (tangent, bitangent) space. Remap from [0, 1] to [-1, 1].
      anisotropyDirection = normalize(float2(anisotropyTex.xy) * 2.0f - 1.0f);
      // .z encodes the strength in range [0, 1].
      anisotropyStrength *= anisotropyTex.z;
    }

    // Adjust the roughness to account for anisotropy.
    pbrMat.roughness.x = lerp(pbrMat.roughness.y, 1.0f, anisotropyStrength * anisotropyStrength);

    // Rotate the anisotropy direction in the tangent space: counter-clockwise from T toward B, as
    // KHR_materials_anisotropy and its sample renderer turn it (the host packs sin, cos)
    const float s       = material.anisotropyRotation.x;
    const float c       = material.anisotropyRotation.y;
    anisotropyDirection = float2(c * anisotropyDirection.x - s * anisotropyDirection.y,
                                 s * anisotropyDirection.x + c * anisotropyDirection.y);

    // Update the tangent to be along the anisotropy direction in tangent space.
    const float3 T_aniso = pbrMat.T * anisotropyDirection.x + pbrMat.B * anisotropyDirection.y;
    pbrMat.T             = T_aniso;
    needsTangentUpdate   = true;
  }
#endif

  // Perform tangent and bitangent updates if necessary
  if(needsTangentUpdate)
  {
    // Ensure T, B, and N are orthonormal
    pbrMat.B            = normalize(cross(pbrMat.N, pbrMat.T));
    float bitangentSign = sign(dot(state.B, pbrMat.B));
    pbrMat.B            = pbrMat.B * bitangentSign;
    pbrMat.T            = normalize(cross(pbrMat.B, pbrMat.N) * bitangentSign);
  }

#if GLTF_USE_SHEEN
  // KHR_materials_sheen
  pbrMat.sheenColor = material.sheenColorFactor;
  if(isTexturePresent(material.sheenColorTexture))
  {
    // sRGB texture
    pbrMat.sheenColor *= float3(getTexture(images, samplers, texInfos[material.sheenColorTexture], state.tc, state.texGrad).xyz);
  }

  pbrMat.sheenRoughness = material.sheenRoughnessFactor;
  if(isTexturePresent(material.sheenRoughnessTexture))
  {
    pbrMat.sheenRoughness *=
        getTexture(images, samplers, texInfos[material.sheenRoughnessTexture], state.tc, state.texGrad).w;
  }
  pbrMat.sheenRoughness = max(MICROFACET_MIN_ROUGHNESS, pbrMat.sheenRoughness);
#endif

#if GLTF_USE_DISPERSION
  // KHR_materials_dispersion
  pbrMat.dispersion = material.dispersion;
#endif

#if GLTF_USE_DIFFUSE_TRANSMISSION
  // KHR_materials_diffuse_transmission
  pbrMat.diffuseTransmissionFactor = material.diffuseTransmissionFactor;
  if(isTexturePresent(material.diffuseTransmissionTexture))
  {
    pbrMat.diffuseTransmissionFactor *=
        getTexture(images, samplers, texInfos[material.diffuseTransmissionTexture], state.tc, state.texGrad).a;
  }
  pbrMat.diffuseTransmissionColorFactor = material.diffuseTransmissionColorFactor;
  if(isTexturePresent(material.diffuseTransmissionColorTexture))
  {
    pbrMat.diffuseTransmissionColorFactor *=
        float3(getTexture(images, samplers, texInfos[material.diffuseTransmissionColorTexture], state.tc, state.texGrad).rgb);
  }
#endif

#if GLTF_USE_SCATTER
  // KHR_materials_scatter. Applied after diffuse transmission (the thin-walled mode overrides
  // those lobes) and after volume/thickness are resolved (they select the mode).
  // scatterStrength = scatterStrengthFactor * scatterStrengthTexture.a
  float scatterStrength = material.scatterStrengthFactor;
  if(isTexturePresent(material.scatterStrengthTexture))
  {
    scatterStrength *= getTexture(images, samplers, texInfos[material.scatterStrengthTexture], state.tc, state.texGrad).a;
  }

  // The extension is a no-op at zero strength (spec default), so only apply it when there is
  // scattering to do.
  if(scatterStrength > 0.0)
  {
    // multiscatterColor = multiscatterColorFactor * multiscatterColorTexture.rgb
    float3 multiscatterColor = material.multiscatterColorFactor;
    if(isTexturePresent(material.multiscatterColorTexture))
    {
      multiscatterColor *=
          float3(getTexture(images, samplers, texInfos[material.multiscatterColorTexture], state.tc, state.texGrad).rgb);
    }

    float g = material.scatterAnisotropy;

    // Volumetric mode needs to track a path *inside* the medium, which the rasterizer cannot do.
    // The spec allows a renderer without volumetric transport to approximate it with the
    // thin-walled behaviour ("for materials with very short scattering distances relative to
    // their size (dense subsurface), the visual difference is small"), so the raster preview
    // always takes the thin-walled branch and the volume branch is path-tracer only.
#ifndef RASTER_PIPELINE
    // scatterAsThin forces the thin branch for the interactive preview: the walk collapsed to its
    // diffuse exit at zero distance, so the base map (skin map and tint) is its colour, no walk.
    if(pbrMat.thickness > 0.0 && !scatterAsThin)
    {
      // Volumetric mode (KHR_materials_volume, thickness > 0): split the attenuation coefficient
      // sigma_t into scattering (sigma_s) and absorption via the strength-scaled single-scatter
      // albedo. sigma_s drives the in-volume Henyey-Greenstein scattering in pathtrace_functions.
      // sigma_t is volumeExtinctionCoefficient(), the same call the path tracer's medium makes
      // (makeVolumeMedium) -- if the two drift, sigma_s no longer belongs to sigma_t.
      // CPU sanitizes attenuationDistance to FLT_MAX when the spec-invalid value 0 is present;
      // dividing by FLT_MAX gives ~0 extinction (= no attenuation), so no branch needed here.
      float3 singleScatterAlbedo = multiToSingleScatterAlbedo(scatterStrength * multiscatterColor, g);
      float3 attenuationCoef     = volumeExtinctionCoefficient(pbrMat.attenuationColor, pbrMat.attenuationDistance);
      if(any(material.scatterDistance > 0.0))
      {
        // FV_materials_subsurface: the medium from what the surface looks like and how far light
        // spreads in it. The base colour where the walk enters is the multiple-scattering albedo
        // A, inverted to a single-scattering albedo alpha (Chiang, Kutz and Burley 2016), so lit
        // from the front the surface is its colour map and the walk leaves white
        // (ptVolumeDiffuseExit). The scatter distance d is the diffusion length 1 / sigma_tr, the
        // distance over which light under the surface falls off (what Jensen et al. measured), so
        // with sigma_tr = sigma_t sqrt(3 (1 - alpha)) the extinction is
        // sigma_t = 1 / (d sqrt(3 (1 - alpha))). Isotropic, in reduced coefficients: tissue's
        // forward scattering is folded into them, as the measurements are. A is the walk's albedo
        // averaged over the directions light comes from, or with skinFaceOn (ePtSkinFaceOn) its
        // albedo lit head-on, which is what a refracting entry returns face-on (skin_albedo.h.slang).
        const float3 A = clamp(pbrMat.baseColor, float3(1e-3), float3(0.999));
        g                   = 0.0;
        singleScatterAlbedo = skinFaceOn ? faceOnSingleScatterAlbedo(A) : multiToSingleScatterAlbedo(A, g);
        attenuationCoef     = 1.0 / (max(material.scatterDistance, float3(1e-7)) * sqrt(3.0 * max(1.0 - singleScatterAlbedo, float3(1e-6))));
        // as KHR_materials_volume, for makeVolumeMedium: the densest channel at exp(-1) over its own
        // distance, the rest nearer 1, clear of volumeExtinctionCoefficient's floor
        pbrMat.attenuationDistance = 1.0 / max(attenuationCoef.x, max(attenuationCoef.y, attenuationCoef.z));
        pbrMat.attenuationColor    = exp(-attenuationCoef * pbrMat.attenuationDistance);
        attenuationCoef            = volumeExtinctionCoefficient(pbrMat.attenuationColor, pbrMat.attenuationDistance);
      }
      pbrMat.scatterCoefficient  = attenuationCoef * singleScatterAlbedo;
      pbrMat.scatterAnisotropy   = g;  // consumed by the phase function; only meaningful with sigma_s
      // The specular BTDF is tinted by baseColor. Cancelling that leaves the base map on the
      // (1 - transmission) diffuse reflection only; the medium carries the skin colour, read
      // once where the walk enters (multiscatterColor).
      pbrMat.transmissionTint = 1.0 / max(pbrMat.baseColor, float3(1e-4));
    }
    else
#endif  // !RASTER_PIPELINE
    {
      // The preview keeps the thin lobe's fixed back-scatter, whatever anisotropy the medium
      // authored, and leaves in the base colour as the volume walk does lit from the front
      // (ptVolumeDiffuseExit divides the medium's own multiple-scattering albedo back out), so the
      // preview takes the colour the still view will have.
      if(scatterAsThin && pbrMat.thickness > 0.0)
      {
        // A closed body has no way through: what the walk does not absorb comes back out near
        // where it went in. The thin lobe's (1 + g) / 2 sent 10% of the skin's light (g = -0.8)
        // into the body, to shade its far wall from inside, so the preview read 7-9% dull.
        g                 = -1.0;
        multiscatterColor = pbrMat.baseColor;
        // Light the walk spreads under the skin evens out the normal map's bumps on the way: over
        // a diffusion length d, against bumps of about PREVIEW_BUMP_SCALE, 1 - exp(-d / scale) of
        // each channel's diffuse turns about the smooth normal (measured skin: red nearly all,
        // green 0.94, blue 0.74). The specular keeps the map, as on the walk.
        if(any(material.scatterDistance > 0.0))
          pbrMat.diffuseSoftening = scatterStrength * (1.0 - exp(-material.scatterDistance / PREVIEW_BUMP_SCALE));
      }
      if(pbrMat.transmission * scatterStrength > 0.0)
      {
        const ThinScatterLobes lobes = thinScatterLobes(pbrMat.transmission, scatterStrength, g, pbrMat.diffuseTransmissionFactor,
                                                        pbrMat.diffuseTransmissionColorFactor, pbrMat.baseColor, multiscatterColor);
        pbrMat.transmission                   = lobes.transmission;
        pbrMat.diffuseTransmissionFactor      = lobes.diffuseTransmissionFactor;
        pbrMat.diffuseTransmissionColorFactor = lobes.diffuseTransmissionColor;
        pbrMat.baseColor                      = lobes.baseColor;
        pbrMat.transmissionTint               = lobes.transmissionTint;
      }
    }
  }
#endif

#if GLTF_USE_RETROREFLECTION
  // KHR_materials_retroreflection (MRM, Portsmouth et al. 2026)
  pbrMat.retroreflection = material.retroreflectionFactor;
  if(isTexturePresent(material.retroreflectionTexture))
  {
    pbrMat.retroreflection *=
        getTexture(images, samplers, texInfos[material.retroreflectionTexture], state.tc, state.texGrad).r;
  }
#endif

#if GLTF_USE_HAIR
  if(material.hairFactor > 0.0)
  {
    // The root is UV.y == hairRootV. The body stays opaque; only the first stretch thins.
    // Opaque ribbons narrow at the root in the mesh, so they stay off the any-hit path. A cutout
    // (already blended) also thins there.
    if(material.hairRootFade > 0.0 && material.alphaMode != AlphaMode::eAlphaModeOpaque)
    {
      float along = abs(state.tc[0].y - material.hairRootV);
      pbrMat.opacity *= smoothstep(0.0F, material.hairRootFade, along);
    }
#ifdef RASTER_PIPELINE
    // The path tracer replaces these lobes with the fibre BSDF. The preview only stretches the
    // highlight across the strand (the bitangent) and lets a little light through the sheet.
    float bm = clamp(material.hairLongitudinal, 0.05, 1.0);
    float bn = clamp(material.hairAzimuthal, 0.05, 1.0);
    float alphaM = bm * bm;
    pbrMat.T = normalize(pbrMat.B);
    pbrMat.B = normalize(cross(pbrMat.N, pbrMat.T));
    pbrMat.roughness = float2(lerp(alphaM, 1.0, saturate(0.5 + 0.5 * bn)), alphaM);
    pbrMat.metallic = 0.0;
    pbrMat.specular = 1.0;
    pbrMat.ior2 = 1.55;
    pbrMat.diffuseTransmissionFactor = 0.25;
    pbrMat.diffuseTransmissionColorFactor = pbrMat.baseColor;
#endif
  }
#endif

#if GLTF_USE_FLAKES
  // FV_materials_flakes: Iray Uber's metallic flakes, a layer over the base and its thin film and
  // under the top coat. Where a flake shows, the surface is that flake: a metal mirror of its colour
  // and roughness on its own tilted normal, the coat still over it; between flakes it is the base.
  // The tight lobe, the film and any way through are the base's, which the flake covers.
  if(material.flakesWeight > 0.0F && material.flakesSize > 0.0F)
  {
    float weight = material.flakesWeight;
    if(isTexturePresent(material.flakesWeightTexture))
    {
      weight *= getTexture(images, samplers, texInfos[material.flakesWeightTexture], state.tc, state.texGrad).r;
    }
    Flake flake = {};
    bool  shows = false;
    if(weight > 0.0F)  // (where its weight map is black no flake shows: its noise is not worked out)
    {
      flake = flakeAt(state.tc[0], material.flakesSize, material.flakesDensity);
      shows = flakeShows(flake, weight * flake.reflectivity);
    }
    if(shows)
    {
      float3 tint = material.flakesColor;
      if(isTexturePresent(material.flakesColorTexture))
      {
        tint *= float3(getTexture(images, samplers, texInfos[material.flakesColorTexture], state.tc, state.texGrad).rgb);
      }
      pbrMat.baseColor = tint;
      pbrMat.metallic  = 1.0F;
#if GLTF_USE_EDGE_TINT
      pbrMat.edgeTint = float3(1.0F);  // a flake is a metal of its own colour, not the surface's named one
#endif
      // pbrMat.roughness holds alpha = roughness^2
      const float roughness = max(material.flakesRoughness, MICROFACET_MIN_ROUGHNESS);
      pbrMat.roughness      = float2(roughness * roughness);
      // its own frame, made as the tangent update above makes one, with no anisotropy's turn
      pbrMat.N                  = flakeNormal(flake, state.T, state.B, pbrMat.N, material.flakesStrength);
      pbrMat.B                  = normalize(cross(pbrMat.N, state.T));
      const float bitangentSign = sign(dot(state.B, pbrMat.B));
      pbrMat.B                  = pbrMat.B * bitangentSign;
      pbrMat.T                  = normalize(cross(pbrMat.B, pbrMat.N) * bitangentSign);
#if GLTF_USE_CLEARCOAT
      pbrMat.specular2 = 0.0F;
#endif
#if GLTF_USE_IRIDESCENCE
      pbrMat.iridescence = 0.0F;
#endif
#if GLTF_USE_TRANSMISSION
      pbrMat.transmission = 0.0F;
#endif
#if GLTF_USE_DIFFUSE_TRANSMISSION
      pbrMat.diffuseTransmissionFactor = 0.0F;
#endif
    }
  }
#endif

  return pbrMat;
}

PbrMaterial evaluateMaterial(uint materialIndex, MeshState state, Texture2D images[], SamplerState samplers[], GltfTextureInfo* texInfos, GltfShadeMaterial* materials, bool scatterAsThin = false,
                             bool skinFaceOn = false)
{
  return evaluateMaterial(materials[materialIndex], state, images, samplers, texInfos, scatterAsThin, skinFaceOn);
}


#endif  // GLTF_MATERIAL_EVAL_H
