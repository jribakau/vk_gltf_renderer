/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// The hair blur (src/hair_blur.hpp): a pixel of hair mixed with the eight round it, by how much of what is about it is
// hair. What DLSS makes of strands thinner than a pixel is a little harder than hair is, and glitters where they cross.

#include "hair_blur_io.h.slang"

// clang-format off
[[vk::binding(HairBlurBindings::eHairBlurIn)]]   Sampler2D<float4>   u_in;
[[vk::binding(HairBlurBindings::eHairBlurMask)]] RWTexture2D<float4> u_mask;
[[vk::binding(HairBlurBindings::eHairBlurOut)]]  RWTexture2D<float4> u_out;

[[vk::push_constant]] ConstantBuffer<HairBlurPushConstant> pc;
// clang-format on

static const float kHalfMax = 65504.0;  // Largest half float: the output is RGBA16F

// A pixel, finite: an infinite one or a NaN would spread to its neighbours
float4 pixelAt(int2 p)
{
  const float4 c = u_in.Load(int3(clamp(p, int2(0), pc.outSize - 1), 0));
  return float4(all(isfinite(c.rgb)) ? clamp(c.rgb, float3(-kHalfMax), float3(kHalfMax)) : float3(0.0), c.a);
}

// How much of what is about the output's pixel `p` is hair: a strand is in other pixels of the mask every frame
float hairAbout(int2 p)
{
  const int2 middle = int2((float2(p) + 0.5) * float2(pc.maskSize) / float2(pc.outSize));
  float      sum    = 0.0;
  for(int y = -1; y <= 1; y++)
    for(int x = -1; x <= 1; x++)
      sum += u_mask[uint2(clamp(middle + int2(x, y), int2(0), pc.maskSize - 1))].w;
  return sum / 9.0;
}

[shader("compute")]
[numthreads(HAIR_BLUR_WORKGROUP_SIZE, HAIR_BLUR_WORKGROUP_SIZE, 1)]
void hairBlur(uint3 id: SV_DispatchThreadID)
{
  const int2 p = int2(id.xy);
  if(p.x >= pc.outSize.x || p.y >= pc.outSize.y)
    return;
  const float4 own    = pixelAt(p);
  const float  amount = pc.amount * smoothstep(0.0, 0.6, hairAbout(p));
  if(amount <= 0.0)
  {
    u_out[p] = own;
    return;
  }
  // A Gaussian over the 3x3 pixels, each for the less the brighter it is shown: a glint stays a point
  float3 sum    = float3(0.0);
  float  weight = 0.0;
  for(int y = -1; y <= 1; y++)
    for(int x = -1; x <= 1; x++)
    {
      const float3 c = x == 0 && y == 0 ? own.rgb : pixelAt(p + int2(x, y)).rgb;
      const float  w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0) / (1.0 + max(max(c.r, max(c.g, c.b)), 0.0) * pc.exposure);
      sum += w * c;
      weight += w;
    }
  u_out[p] = float4(lerp(own.rgb, sum / weight, amount), own.a);
}
