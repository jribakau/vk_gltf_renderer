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

// Zinke et al. (2008), dual scattering. Compute the two hemispherical shares
// with the same two width samples as the environment. The view inclination
// approximates the difference angle on the specular cone, so the cluster
// terms are shared between lamps. Neither a dark fibre nor a card needs them.
struct HairScatter
{
  float  share;
  float3 tint;
  float3 back;
  float3 through;
  float3 returned;
  float  density;
  float  shift;
  float  variance;
  float  layersPerDepth;
};

inline HairScatter hairScatter(float3 dye, float open, float own, HairHit hair, float sinO)
{
  const float3 colour = saturate(dye);
  const float depth = 1.0F - saturate(0.7F * open + 0.3F * own);
  const float pale = smoothstep(0.018F, 0.13F, hairLuma(colour));
  HairScatter s = {};
  s.share = pale * (0.32F + 0.42F * depth);
  s.tint = sqrt(colour);
  s.density = pale * (0.44F + 0.36F * depth);
  if(s.density <= 0.0F)
    return s;

  hairShares(sinO, hair, s.back, s.through);
  // One or three reversals, with any number of forward crossings (eqs. 11-14).
  // Bound the series even for specular-free, transparent custom materials.
  const float3 f2 = min(s.through * s.through, float3(0.96F));
  const float3 ratio = s.back / (float3(1.0F) - f2);
  const float3 once = ratio * f2;
  const float3 thrice = once * ratio * ratio;
  s.returned = once + thrice;

  // Match the angular moments of the two path families. Each extra pair
  // of transmissions adds twice the TT variance. Reversals mix R and TRT.
  const float q = hairLuma(f2);
  const float three = hairLuma(thrice) / max(hairLuma(s.returned), 1e-6F);
  const float crossings = 2.0F + (2.0F + 4.0F * three) * q / (1.0F - q);
  const float returns = 1.0F + 2.0F * three;
  const float inside = hairLuma(s.through) / (1.0F + hairLuma(s.through));
  const HairScales sc = hairScales(hair.betaM, hair.betaN);
  s.variance = crossings * sc.v[1] + returns * (sc.v[0] + inside * (sc.v[2] - sc.v[0]));
  s.shift = HAIR_ALPHA * (crossings + returns * (6.0F * inside - 2.0F));

  // Invert the ribbon shadow's product of layer transmissions. The shadow
  // filter stores fractional visibility, so this is an effective layer count.
  const float opacity = 0.20F + 0.20F * smoothstep(0.025F, 0.42F, hairLuma(hair.sigma));
  s.layersPerDepth = -1.0F / log(1.0F - opacity);
  return s;
}

inline float hairSpread(float angle, float variance)
{
  const float inv = 1.0F / max(variance, 0.0025F);
  return 0.39894228F * sqrt(inv) * exp(-0.5F * angle * angle * inv);
}

// Forward transport broadens each fibre lobe, then the return lobe, by
// the sum of variances on the path (eqs. 23-25). Use the first azimuthal
// harmonic of each hemisphere instead of a lookup table per pigment.
inline float3 hairDual(HairScatter s, HairScales sc, float sinI, float sinO, float cosI, float cosPhi, float lit)
{
  const float count = min(-log(max(lit, 1e-5F)) * s.layersPerDepth, 8.0F);
  const float extra = count * sc.v[1];
  const float angle = asin(sinI) + asin(sinO);
  const float front = 0.5F - 0.5F * cosPhi;
  const float back = 1.0F - front;
  const float3 direct = s.returned * (2.0F * back * hairSpread(angle + s.shift, s.variance) * lit);
  const float3 tf = pow(max(s.through, float3(1e-5F)), float3(count));
  // An opaque shadow cannot be distinguished from very dense hair in the
  // filtered visibility. Fade out at the ray cutoff to keep walls opaque.
  const float3 forward = max(tf - float3(lit), float3(0.0F)) * smoothstep(0.0F, 0.16F, lit);
  const float r = hairSpread(angle - 2.0F * HAIR_ALPHA, sc.v[0] + extra);
  const float tt = hairSpread(angle + HAIR_ALPHA, sc.v[1] + extra);
  const float trt = hairSpread(angle + 4.0F * HAIR_ALPHA, sc.v[2] + extra);
  const float3 fibre = s.through * (front * tt) + s.back * (back * (0.6F * r + 0.4F * trt));
  const float3 local = s.returned * (2.0F * back * hairSpread(angle + s.shift, s.variance + extra));
  return (s.density * cosI * M_1_PI) * (direct + forward * (fibre + s.density * local));
}

// What light along `wi` the fibre sends along `wo`, the cosine in it as in hairFibreAt. Round the fibre the first
// reflection's mean is exact (Marschner et al. 2003); what goes through, and what comes back from the far side, are
// Karis's fits to theirs ("Physically Based Hair Shading in Unreal", 2016).
inline float3 hairAcross(float3 wo, float3 wi, HairHit hair, HairScatter scatter, float lit)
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
  // On pale locks the broad internal reflection (TRT) blends into the surface
  // glint. Rotate the returning light by up to another 8 degrees and narrow
  // its longitudinal spread. hairLit fades this out when looking into a lamp.
  const float separation = smoothstep(0.0F, 0.32F, scatter.share);
  const float shift = separation * sc.sinA[2];
  const float turn = hairSafeSqrt(1.0F - shift * shift);
  hairTilt(2, sinO * turn + cosO * shift, cosO * turn - sinO * shift, sc, sinOp, cosOp);
  const float variance = sc.v[2] * (1.0F - 0.54F * separation);

  // The return crosses dyed fibres. Deepen the local tint while matching
  // the lobe's luminance before the lamp colours it. Leave R and TT alone.
  const float3 tinted = trt.ap[2] * lerp(float3(1.0F), scatter.tint, 0.78F * separation);
  const float3 secondary = tinted * ((hairLuma(trt.ap[2]) + 1e-7F) / (hairLuma(tinted) + 1e-7F));
  f += secondary * (exp(17.0F * cosPhi - 16.78F) * hairMp(cosI, cosOp, sinI, sinOp, variance));
  f += trt.ap[3] * (0.5F * M_1_PI * hairMp(cosI, cosO, sinI, sinO, sc.v[3]));

  if(scatter.density > 0.0F)
    return f * lit + hairDual(scatter, sc, sinI, sinO, cosI, cosPhi, lit);
  return f * lit;
}

inline float3 hairAcross(float3 wo, float3 wi, HairHit hair)
{
  HairScatter single = {};
  return hairAcross(wo, wi, hair, single, 1.0F);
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
