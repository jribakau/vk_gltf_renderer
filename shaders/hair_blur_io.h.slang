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

//
// Host/device interface of the hair blur (src/hair_blur.hpp, shaders/hair_blur.slang).
//

#ifndef HAIR_BLUR_IO_H
#define HAIR_BLUR_IO_H 1

#include "nvshaders/slang_types.h"

NAMESPACE_SHADERIO_BEGIN()

#define HAIR_BLUR_WORKGROUP_SIZE 16

// Push descriptors, in VK_IMAGE_LAYOUT_GENERAL
enum HairBlurBindings
{
  eHairBlurIn   = 0,  // Sampler2D: the image as rendered
  eHairBlurMask = 1,  // RWTexture2D: the rasterizer's motion image, whose w is 1 where hair is, at the size it draws at
  eHairBlurOut  = 2,  // RWTexture2D: the image with its hair softened (RGBA16F)
};

struct HairBlurPushConstant
{
  int2  outSize;   // the image's size: the dispatch
  int2  maskSize;  // the mask's
  float amount;    // of the blur in the middle of hair, 0 to 1
  float exposure;  // what the image is shown at: bright pixels count for less by it
};

NAMESPACE_SHADERIO_END()

#endif  // HAIR_BLUR_IO_H
