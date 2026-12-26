/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

// Skin as the rasterizer shades it (gltf_raster.slang): what light that spreads under it does to a lamp's light,
// worked out where the pixel is, with no walk and no pass that blurs the picture. The distances are measured
// skin's (FV_materials_subsurface), the shape of the spread the path tracer's walk's (skin_spread.h.slang).
// Plain math, compiled as C++ for its test (tests/test_skin_albedo.cpp).
#ifndef SKIN_SHADE_H_SLANG
#define SKIN_SHADE_H_SLANG

// Skin's index, and what its oily film reflects head-on: ((1.4 - 1) / (1.4 + 1))^2
static const float SKIN_F0 = 0.0278F;
// The film is two lobes of the map's roughness, a tight one and a broad one, as Unreal's skin has them: the one
// alone is wax or felt
static const float SKIN_TIGHT = 0.75F;
static const float SKIN_BROAD = 1.3F;
static const float SKIN_BROAD_SHARE = 0.5F;
// The widest angle the spread is taken over, in radians to a unit of the profile's radius: past it the fit
// below is off by more than 3%, and what curves so sharply is thin besides
static const float SKIN_WIDEST = 0.2F;

// How wide an angle the spread takes in, per channel, on a surface of `curvature` (one over its radius):
// `rate` is skinSpreadRate's
inline float3 skinAngle(float3 rate, float curvature)
{
  return min(float3(max(curvature, 0.0F)) / max(rate, float3(1e-3F)), float3(SKIN_WIDEST));
}

// The light a lamp at cosine `c` leaves on a ball whose light spreads by `angle`, for the clamped cosine: the
// ball's lit side blurred by the profile, which reaches round past where the lamp itself does. Fitted to the
// integral over the ball: within 0.03 of it up to SKIN_WIDEST.
inline float skinCosine(float c, float angle)
{
  const float w    = max(3.75F * angle, 1e-4F);
  const float gain = 1.0F / (1.0F + 5.3F * angle * angle);
  if(c >= w)
    return c * gain;
  if(c <= -w)
    return 0.0F;
  return (c + w) * (c + w) / (4.0F * w) * gain;
}

// The same per channel, `mapped` the cosine at the normal map's normal and `smooth_` at the surface's own: what
// spreads evens the map's bumps out, by `soft` (skinSoftening)
inline float3 skinCosines(float mapped, float smooth_, float3 soft, float3 angle)
{
  const float3 c = float3(mapped) + (float3(smooth_) - float3(mapped)) * soft;
  return float3(skinCosine(c.x, angle.x), skinCosine(c.y, angle.y), skinCosine(c.z, angle.z));
}

// How much of a normal map's relief, of bumps `size` across, the spread evens out per channel
inline float3 skinSoftening(float3 scatterDistance, float size)
{
  return float3(1.0F) - exp(-scatterDistance / size);
}

// A shadow's edge on skin: blue as sharp as it falls, red reaching into it, by how far each spreads against
// blue. Full light and full shadow stay what they are, and red is never more than twice blue: where little light
// comes through everywhere, as under hair, there is no edge for it to come from. (By eye: how wide the edge is on
// the skin isn't known here.)
inline float3 skinShadow(float lit, float3 rate)
{
  const float  l = clamp(lit, 0.0F, 1.0F);
  const float3 e = pow(max(rate, float3(1e-3F)) / max(max(rate.x, rate.y), max(rate.z, 1e-3F)), float3(0.4F));
  return float3(l) * (float3(1.0F) + (float3(1.0F) - e) * (1.0F - l));
}

#endif  // SKIN_SHADE_H_SLANG
