/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// A strand of hair as the rasterizer shades it: hair_bsdf.h.slang's fibre, the mean of it over its width. The path
// tracer takes one place across the fibre a ray and its samples add up to the mean; a strand thinner than a pixel,
// shaded at one place, is a glitter of the few that mirror the lamp. Plain math, compiled as C++ for its test
// (tests/test_hair_bsdf.cpp). The including file has hair_bsdf.h.slang before this.
#ifndef HAIR_SHADE_H_SLANG
#define HAIR_SHADE_H_SLANG

// What light along `wi` the fibre sends along `wo`, the cosine in it as in hairFibreAt. Round the fibre the first
// reflection's mean is exact (Marschner et al. 2003); what goes through, and what comes back from the far side, are
// Karis's fits to theirs ("Physically Based Hair Shading in Unreal", 2016).
inline float3 hairAcross(float3 wo, float3 wi, HairHit hair)
{
  const HairScales sc   = hairScales(hair.betaM, hair.betaN);
  const float      sinO = clamp(dot(wo, hair.strand), -1.0F, 1.0F);
  const float      sinI = clamp(dot(wi, hair.strand), -1.0F, 1.0F);
  const float      cosO = max(hairSafeSqrt(1.0F - sinO * sinO), 1e-4F);
  const float      cosI = max(hairSafeSqrt(1.0F - sinI * sinI), 1e-4F);
  const float      cosPhi  = clamp((dot(wo, wi) - sinO * sinI) / (cosO * cosI), -1.0F, 1.0F);
  const float      cosHalf = hairSafeSqrt(0.5F + 0.5F * cosPhi);

  // where across the fibre the light that goes through went in
  const float      bent = 1.0F / (1.19F / cosO + 0.36F * cosO);
  const HairOrders tt   = hairOrders(clamp(cosHalf * (1.0F + bent * (0.6F - 0.8F * cosPhi)), 0.0F, 0.999F), sinO, cosO, hair.sigma, hair.specular);
  const HairOrders trt  = hairOrders(0.866F, sinO, cosO, hair.sigma, hair.specular);

  float sinOp, cosOp;
  hairTilt(0, sinO, cosO, sc, sinOp, cosOp);
  float3 f = float3(hairFresnel(cosO * cosHalf, HAIR_ETA) * clamp(hair.specular, 0.0F, 1.0F) * 0.25F * cosHalf
                    * hairMp(cosI, cosOp, sinI, sinOp, sc.v[0]));
  hairTilt(1, sinO, cosO, sc, sinOp, cosOp);
  f += tt.ap[1] * (exp(-3.65F * cosPhi - 3.98F) * hairMp(cosI, cosOp, sinI, sinOp, sc.v[1]));
  hairTilt(2, sinO, cosO, sc, sinOp, cosOp);
  f += trt.ap[2] * (exp(17.0F * cosPhi - 16.78F) * hairMp(cosI, cosOp, sinI, sinOp, sc.v[2]));
  return f + trt.ap[3] * (0.5F * M_1_PI * hairMp(cosI, cosO, sinI, sinO, sc.v[3]));
}

// How much of light from everywhere the fibre sends back to the side it is seen from (`back`), and lets through
// from the other (`through`): the mean of two places across it
inline void hairShares(float sinThetaO, HairHit hair, NVSHADERS_OUT_TYPE(float3) back, NVSHADERS_OUT_TYPE(float3) through)
{
  const float      cosO = max(hairSafeSqrt(1.0F - sinThetaO * sinThetaO), 1e-2F);
  const HairOrders a    = hairOrders(0.25F, sinThetaO, cosO, hair.sigma, hair.specular);
  const HairOrders b    = hairOrders(0.75F, sinThetaO, cosO, hair.sigma, hair.specular);
  back                  = (a.ap[0] + a.ap[2] + a.ap[3] + b.ap[0] + b.ap[2] + b.ap[3]) * 0.5F;
  through               = (a.ap[1] + b.ap[1]) * 0.5F;
}

// How much of a lamp's light reaches the strands that are seen of hair many strands deep. An eye sees some way into it,
// and what it sees there has others over it, which the light has to get past as well. Where the hair faces half way
// between eye and lamp, as it does in a highlight, either way in is as thick, and it comes to a half: the mean of
// e^-x, the light, over e^-x, what is seen. That is for a strand drawn far wider than it is, which hides those behind it and so
// stands for them. `own` is its real width over that: at 1 the deeper ones are seen themselves, each in its own shadow.
static const float HAIR_DEPTH_LIT = 0.5F;

inline float hairDepthLit(float own)
{
  return HAIR_DEPTH_LIT + (1.0F - HAIR_DEPTH_LIT) * clamp(own, 0.0F, 1.0F);
}

#endif  // HAIR_SHADE_H_SLANG
