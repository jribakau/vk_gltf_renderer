#ifndef RASTER_IBL_H
#define RASTER_IBL_H

// The light about a surface that no single lamp sends it, as the rasterizer shades with it: nvshaders'
// evalKhronosIBL, with the scene's bounced light in the environment's place where the frame has it: what
// the occlusion pass gathered at the pixel for the matt lobe, and the probes' (gi_probes.h.slang) for the
// others and wherever that pass has nothing. The materials' lobes and how they layer are evalKhronosIBL's
// own. The including shader includes raster_rays.h.slang too.

#include "nvshaders/pbr_ibl_eval.h.slang"
#include "gi_probes.h.slang"

struct RasterIbl
{
  SamplerCube diffuseEnv;
  SamplerCube glossyEnv;
  Sampler2D   ggxLut;
  Sampler2D   sheenLut;
  float4      envRotation;
  float       envIntensity;  // 0: no environment
  bool            probes;  // `about` holds the probes' light here
  GiAround        about;
  bool            gathered;  // `here` holds what the occlusion pass gathered, on a surface of normal `faceN`
  RasterBounced   here;
  float3          faceN;

  // The light arriving about `n`, over pi
  float3 diffuse(float3 n)
  {
    if(gathered && dot(n, faceN) > 0.0)
      return gatheredLight(here, faceN, n);
    const float3 sky = getIBLDiffuse(diffuseEnv, n, envRotation, envIntensity);
    return probes ? lerp(giIrradiance(about.light, n), sky, about.outside) : sky;
  }

  // What of the sky's reflection along `d` a surface here shows: `share` of it, and `rest`, the light the
  // probes have from that way that is not the sky's
  void reflection(float3 d, out float share, out float3 rest)
  {
    const float seen = giSkySeen(about.light, d);
    share            = lerp(seen, 1.0, about.outside);
    rest             = max(giIrradiance(about.light, d) - getIBLDiffuse(diffuseEnv, d, envRotation, envIntensity) * seen, float3(0.0))
           * (1.0 - about.outside);
  }
};

float3 evalRasterIBL(PbrMaterial mat,
                     float3      V,
                     RasterIbl   ibl,
                     float       dttThickness,
                     float3      transmissionRadiance,
                     bool        haveTransmissionSample,
                     float3      diffuseOcclusion,
                     float       specularOcclusion)
{
  if(!ibl.probes && !ibl.gathered)
    return evalKhronosIBL(mat, V, ibl.diffuseEnv, ibl.glossyEnv, ibl.ggxLut, ibl.sheenLut, ibl.envRotation, ibl.envIntensity,
                          dttThickness, transmissionRadiance, haveTransmissionSample, diffuseOcclusion, specularOcclusion);

  IBLLobes lobes;
  _evalKhronosIBLFillCommon(mat, V, ibl.diffuseEnv, ibl.glossyEnv, ibl.ggxLut, ibl.envRotation, ibl.envIntensity, dttThickness,
                            transmissionRadiance, haveTransmissionSample, lobes);
  // the diffuse slot again, from the probes
  lobes.f_diffuse = ibl.diffuse(mat.N) * mat.baseColor;
  if(mat.diffuseTransmissionFactor > 0.0)
  {
    float3 through = ibl.diffuse(-mat.N) * mat.diffuseTransmissionColorFactor;
    if(dttThickness > 0.0)
      through = applyVolumeAttenuation(through, dttThickness, mat.attenuationColor, mat.attenuationDistance);
    lobes.f_diffuse = lerp(lobes.f_diffuse, through, mat.diffuseTransmissionFactor);
  }
  lobes.f_diffuse *= diffuseOcclusion;
  if(haveTransmissionSample)
    lobes.f_diffuse = lerp(lobes.f_diffuse, transmissionRadiance * diffuseOcclusion, mat.transmission);

  float  share;
  float3 rest;
  ibl.reflection(normalize(reflect(-V, mat.N)), share, rest);
  lobes.f_metal_specular      = (lobes.f_metal_specular * share + rest) * specularOcclusion;
  lobes.f_dielectric_specular = (lobes.f_dielectric_specular * share + rest) * specularOcclusion;
  lobes.f_sheen               = float3(0.0);
  if(max3(mat.sheenColor) > 0.0)
  {
    // (the sheen's own lookup is along the reflection too)
    const float brdf = ibl.sheenLut.SampleLevel(float2(clampedDot(mat.N, V), mat.sheenRoughness), 0.0).r;
    lobes.f_sheen    = (getIBLCharlie(ibl.diffuseEnv, ibl.sheenLut, mat.N, V, mat.sheenRoughness, mat.sheenColor, ibl.envRotation, ibl.envIntensity) * share
                     + rest * mat.sheenColor * brdf)
                    * diffuseOcclusion;
  }
  if(mat.clearcoat > 0.0)
  {
    ibl.reflection(normalize(reflect(-V, mat.Nc)), share, rest);
    lobes.f_clearcoat = (lobes.f_clearcoat * share + rest) * specularOcclusion;
  }
  return composeIBLAnalyticKhronos(mat, lobes, V, ibl.sheenLut);
}

#endif
