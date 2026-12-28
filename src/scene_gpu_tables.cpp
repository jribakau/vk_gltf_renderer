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

#include "scene_gpu_tables.hpp"

#include <algorithm>
#include <limits>
#include <span>

#include <glm/gtc/constants.hpp>

#include <cmath>

namespace nvvkgltf {

shaderio::GltfLight packLight(const tinygltf::Light* light, const glm::mat4& world)
{
  shaderio::GltfLight info{};
  info.position  = world[3];
  info.direction = glm::normalize(glm::vec3(-world[2]));
  if(light)
  {
    // KHR_lights_punctual light (possibly also carrying EXT_lights_ies)
    info.innerAngle = static_cast<float>(light->spot.innerConeAngle);
    info.outerAngle = static_cast<float>(light->spot.outerConeAngle);
    info.color = light->color.size() == 3 ? glm::vec3(light->color[0], light->color[1], light->color[2]) : glm::vec3(1.0f);
    info.intensity = static_cast<float>(light->intensity);
    info.type      = light->type == "point" ? shaderio::eLightTypePoint :
                     light->type == "spot"  ? shaderio::eLightTypeSpot :
                                              shaderio::eLightTypeDirectional;
    info.radius    = light->extras.Has("radius") ? float(light->extras.Get("radius").GetNumberAsDouble()) : 0.0f;
    if(info.type == shaderio::eLightTypeDirectional)
    {
      const double sun_distance     = 149597870.0;  // km
      double       angular_size_rad = 2.0 * std::atan(info.radius / sun_distance);
      info.angularSizeOrInvRange    = static_cast<float>(angular_size_rad);
    }
    else
    {
      info.angularSizeOrInvRange = (light->range > 0.0) ? 1.0f / static_cast<float>(light->range) : 0.0f;
    }
  }
  else
  {
    // Pure EXT_lights_ies (no KHR_lights_punctual): IES profile governs angular distribution;
    // base intensity and color come from the node-level multiplier/color.
    info.color                 = glm::vec3(1.0f);
    info.intensity             = 1.0f;
    info.type                  = shaderio::eLightTypePoint;
    info.innerAngle            = 0.0f;
    info.outerAngle            = glm::radians(90.0f);
    info.angularSizeOrInvRange = 0.0f;  // infinite range
    info.radius                = 0.0f;
  }
  return info;
}

shaderio::GltfLight packIesLight(const glm::mat4& world, int profile, float multiplier, const glm::vec3& color)
{
  shaderio::GltfLight info = packLight(nullptr, world);
  info.iesProfile          = profile;
  info.color *= color;
  info.intensity *= multiplier;
  return info;
}

namespace {

// A Vose alias table over weights[first, first + count) of `tris`, its indices absolute
void buildAliasTable(std::vector<shaderio::EmissiveTriangle>& tris, const std::vector<double>& weights, size_t first, size_t count)
{
  double total = 0.0;
  for(size_t i = first; i < first + count; ++i)
    total += weights[i];
  if(count == 0 || !(total > 0.0))
    return;
  std::vector<float>    scaled(count);  // p_i * n; a bin with scaled < 1 borrows from a "large" bin
  std::vector<uint32_t> smallBins, largeBins;
  smallBins.reserve(count);
  largeBins.reserve(count);
  for(size_t i = 0; i < count; ++i)
  {
    scaled[i] = static_cast<float>(weights[first + i] / total * static_cast<double>(count));
    (scaled[i] < 1.0f ? smallBins : largeBins).push_back(static_cast<uint32_t>(i));
  }
  while(!smallBins.empty() && !largeBins.empty())
  {
    const uint32_t l = smallBins.back();
    smallBins.pop_back();
    const uint32_t g = largeBins.back();
    largeBins.pop_back();
    tris[first + l].aliasProb  = scaled[l];
    tris[first + l].aliasIndex = static_cast<uint32_t>(first + g);
    scaled[g]                  = (scaled[g] + scaled[l]) - 1.0f;  // g keeps the leftover probability
    (scaled[g] < 1.0f ? smallBins : largeBins).push_back(g);
  }
  for(uint32_t g : largeBins)  // numerical remainder: these bins are always taken as themselves
  {
    tris[first + g].aliasProb  = 1.0f;
    tris[first + g].aliasIndex = static_cast<uint32_t>(first + g);
  }
  // a bin left small by rounding is taken as itself, unless it weighs nothing: that one (a degenerate
  // or black triangle) always gives way to a bin that can be sampled
  size_t positive = first;
  while(!(weights[positive] > 0.0))
    positive++;
  for(uint32_t l : smallBins)
  {
    const bool none            = !(weights[first + l] > 0.0);
    tris[first + l].aliasProb  = none ? 0.0f : 1.0f;
    tris[first + l].aliasIndex = static_cast<uint32_t>(none ? positive : first + l);
  }
}

// A cone of directions (EmissiveGroup::axis, cosSpread); the default holds every direction
struct Cone
{
  glm::vec3 axis{0.f, 0.f, 1.f};
  float     cosSpread = -1.f;
};

// Widen a cone's half angle by a little, so rounding in the shader never puts a normal outside it
constexpr float kConeSlack = 1e-3f;

// The cone around the mean of `normals` (unit, their area-weighted sum `sum`) that holds them all;
// every direction when they cancel out (a closed bulb)
Cone normalCone(const glm::dvec3& sum, std::span<const glm::vec3> normals)
{
  const double length = glm::length(sum);
  if(!(length > 1e-9))
    return {};
  Cone cone;
  cone.axis     = glm::vec3(sum / length);
  float minCos  = 1.f;
  for(const glm::vec3& n : normals)
    if(n != glm::vec3(0.f))  // a triangle that can't be sampled has none
      minCos = std::min(minCos, glm::dot(cone.axis, n));
  const float angle = std::acos(std::clamp(minCos, -1.f, 1.f)) + kConeSlack;
  cone.cosSpread    = angle >= glm::pi<float>() ? -1.f : std::cos(angle);
  return cone;
}

// The narrowest cone about the plane of both axes that holds both cones (PBRT-v4's DirectionCone Union)
Cone unite(const Cone& a, const Cone& b)
{
  if(a.cosSpread <= -1.f || b.cosSpread <= -1.f)
    return {};
  const float thetaA = std::acos(std::clamp(a.cosSpread, -1.f, 1.f));
  const float thetaB = std::acos(std::clamp(b.cosSpread, -1.f, 1.f));
  const float thetaD = std::acos(std::clamp(glm::dot(a.axis, b.axis), -1.f, 1.f));
  if(std::min(thetaD + thetaB, glm::pi<float>()) <= thetaA)
    return a;
  if(std::min(thetaD + thetaA, glm::pi<float>()) <= thetaB)
    return b;
  const float thetaO = 0.5f * (thetaA + thetaD + thetaB) + kConeSlack;
  if(thetaO >= glm::pi<float>())
    return {};
  // turn a's axis towards b's by what the union's half angle exceeds a's
  const glm::vec3 across = glm::cross(a.axis, b.axis);
  if(!(glm::dot(across, across) > 1e-12f))
    return {};
  const glm::vec3 k    = glm::normalize(across);
  const float     turn = thetaO - thetaA;
  Cone            cone;
  cone.axis      = glm::normalize(a.axis * std::cos(turn) + glm::cross(k, a.axis) * std::sin(turn));
  cone.cosSpread = std::cos(thetaO);
  return cone;
}

// An emitter, a leaf of the light tree: its node as the shader reads it, and its world bounds
struct TreeLeaf
{
  shaderio::EmissiveGroup node;
  glm::vec3               lo, hi;
};

// A node of the tree as it is built: its bounds and weight, its children (-1, -1 for a leaf) or its
// leaf
struct BuildNode
{
  glm::vec3 lo, hi;
  Cone      cone;
  double    weight = 0.0;
  int       left = -1, right = -1;
  int       leaf = -1;
};

// The subtree over leaves[order[begin, end)): split at the median of their centres along the longest
// side of the centres' bounds. Returns its root.
int buildTree(std::vector<BuildNode>& nodes, std::span<const TreeLeaf> leaves, std::vector<int>& order, size_t begin, size_t end)
{
  const int index = int(nodes.size());
  nodes.push_back({});
  if(end - begin == 1)
  {
    const TreeLeaf& leaf = leaves[order[begin]];
    nodes[index]         = {.lo     = leaf.lo,
                            .hi     = leaf.hi,
                            .cone   = {leaf.node.axis, leaf.node.cosSpread},
                            .weight = leaf.node.weight,
                            .leaf   = order[begin]};
    return index;
  }
  glm::vec3 lo(std::numeric_limits<float>::max()), hi(-std::numeric_limits<float>::max());
  for(size_t i = begin; i < end; i++)
  {
    lo = glm::min(lo, leaves[order[i]].node.center);
    hi = glm::max(hi, leaves[order[i]].node.center);
  }
  const glm::vec3 extent = hi - lo;
  const int       axis   = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
  const size_t    mid    = begin + (end - begin) / 2;
  std::nth_element(order.begin() + begin, order.begin() + mid, order.begin() + end,
                   [&](int a, int b) { return leaves[a].node.center[axis] < leaves[b].node.center[axis]; });
  const int left  = buildTree(nodes, leaves, order, begin, mid);
  const int right = buildTree(nodes, leaves, order, mid, end);
  nodes[index]    = {.lo     = glm::min(nodes[left].lo, nodes[right].lo),
                     .hi     = glm::max(nodes[left].hi, nodes[right].hi),
                     .cone   = unite(nodes[left].cone, nodes[right].cone),
                     .weight = nodes[left].weight + nodes[right].weight,
                     .left   = left,
                     .right  = right};
  return index;
}

// The light tree over `leaves` as the shader reads it (light_tree.h.slang): its cut, at most `maxCut`
// nodes, first, then their subtrees, breadth first. The cut is the root split, the widest node first,
// until it holds `maxCut` nodes or leaves alone; with no more leaves than that, the leaves in order.
std::vector<shaderio::EmissiveGroup> buildLightTree(std::span<const TreeLeaf> leaves, size_t maxCut, uint32_t& cutCount)
{
  std::vector<shaderio::EmissiveGroup> out;
  if(leaves.size() <= maxCut)
  {
    for(const TreeLeaf& leaf : leaves)
      out.push_back(leaf.node);
    cutCount = uint32_t(out.size());
    return out;
  }
  std::vector<BuildNode> nodes;
  std::vector<int>       order(leaves.size());
  for(size_t i = 0; i < order.size(); i++)
    order[i] = int(i);
  const int root = buildTree(nodes, leaves, order, 0, leaves.size());

  std::vector<int> queue = {root};
  while(queue.size() < maxCut)
  {
    int   widest = -1;
    float size   = -1.f;
    for(size_t i = 0; i < queue.size(); i++)
      if(nodes[queue[i]].leaf < 0 && glm::length(nodes[queue[i]].hi - nodes[queue[i]].lo) > size)
      {
        widest = int(i);
        size   = glm::length(nodes[queue[i]].hi - nodes[queue[i]].lo);
      }
    if(widest < 0)
      break;
    const BuildNode& split = nodes[queue[widest]];
    queue[widest]          = split.left;
    queue.push_back(split.right);
  }
  cutCount = uint32_t(queue.size());

  // the cut, then breadth first below it: `queue` grows as it is read
  std::vector<int> outIndex(nodes.size(), -1);
  for(size_t i = 0; i < queue.size(); i++)
    outIndex[queue[i]] = int(i);
  for(size_t i = 0; i < queue.size(); i++)
    for(const int child : {nodes[queue[i]].left, nodes[queue[i]].right})
      if(child >= 0)
      {
        outIndex[child] = int(queue.size());
        queue.push_back(child);
      }
  out.resize(queue.size());
  for(size_t i = 0; i < queue.size(); i++)
  {
    const BuildNode& node = nodes[queue[i]];
    shaderio::EmissiveGroup& g = out[i];
    if(node.leaf >= 0)
      g = leaves[node.leaf].node;
    else
    {
      g        = {};
      g.center = 0.5f * (node.lo + node.hi);
      g.radius    = 0.5f * glm::length(node.hi - node.lo);
      g.axis      = node.cone.axis;
      g.cosSpread = node.cone.cosSpread;
      g.weight    = float(node.weight);
      g.glow      = -1;
      g.left   = outIndex[node.left];
      g.right  = outIndex[node.right];
    }
    g.parent = -1;
  }
  for(size_t i = 0; i < out.size(); i++)
    if(out[i].left >= 0)
    {
      out[out[i].left].parent  = int(i);
      out[out[i].right].parent = int(i);
    }
  return out;
}

}  // namespace

std::vector<shaderio::GlowLight> glowBoxes(const Emitter& e)
{
  // its axes: the world matrix's, squared up
  const auto unit = [](const glm::vec3& v, const glm::vec3& other) { return glm::dot(v, v) > 1e-20f ? glm::normalize(v) : other; };
  const glm::vec3 x = unit(glm::vec3(e.world[0]), {1.f, 0.f, 0.f});
  const glm::vec3 square = std::abs(x.y) < 0.9f ? glm::vec3(0.f, 1.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
  const glm::vec3 y      = unit(glm::vec3(e.world[1]) - x * glm::dot(x, glm::vec3(e.world[1])), glm::normalize(square - x * glm::dot(x, square)));
  const glm::vec3 z      = glm::cross(x, y);

  // its triangles there: their bounds, and what each sends along every axis and against it
  struct Piece
  {
    glm::vec3 lo, hi, front{0.f}, back{0.f};
  };
  const float mirror = glm::determinant(glm::mat3(e.world)) < 0.f ? -1.f : 1.f;  // (as buildEmissiveTable's)
  const float lum    = emissiveLuminance(e.radiance);
  const bool  own    = !e.triangleLuminance.empty();
  std::vector<Piece> pieces;
  for(size_t t = 0; t + 2 < e.indices.size() && lum > 0.f; t += 3)
  {
    const float part = own ? (t / 3 < e.triangleLuminance.size() ? e.triangleLuminance[t / 3] / lum : 0.f) : 1.f;
    glm::vec3   p[3];
    bool        whole = part > 0.f;
    for(int c = 0; whole && c < 3; c++)
    {
      whole = e.indices[t + c] < e.positions.size();
      if(!whole)
        break;
      const glm::vec3 w = glm::vec3(e.world * glm::vec4(e.positions[e.indices[t + c]], 1.f));
      p[c]              = {glm::dot(w, x), glm::dot(w, y), glm::dot(w, z)};
    }
    if(!whole)
      continue;
    const glm::vec3 faces = glm::cross(p[1] - p[0], p[2] - p[0]) * (0.5f * mirror * part);
    Piece           piece{.lo = glm::min(p[0], glm::min(p[1], p[2])), .hi = glm::max(p[0], glm::max(p[1], p[2]))};
    piece.front = glm::max(faces, glm::vec3(0.f));
    piece.back  = glm::max(-faces, glm::vec3(0.f));
    if(e.doubleSided)
      piece.front = piece.back = piece.front + piece.back;
    if(glm::dot(faces, faces) > 0.f)
      pieces.push_back(piece);
  }

  // One box round pieces [begin, end), or where a cut across one of the axes leaves two that are smaller together, those
  // two and so on. (Cutting one box, or a panel, gains nothing; a disc, a twentieth.)
  const auto surface = [](const glm::vec3& lo, const glm::vec3& hi) {
    const glm::vec3 d = hi - lo;
    return d.x * d.y + d.y * d.z + d.z * d.x;
  };
  constexpr float  kSmaller = 0.9f;
  constexpr size_t kMost    = 256;  // boxes of one emitter
  std::vector<shaderio::GlowLight>       out;
  std::vector<std::pair<size_t, size_t>> todo;
  if(!pieces.empty())
    todo.emplace_back(0, pieces.size());
  while(!todo.empty())
  {
    const auto [begin, end] = todo.back();
    todo.pop_back();
    const auto of = [&](size_t from, size_t to) {
      Piece all = pieces[from];
      for(size_t i = from + 1; i < to; i++)
      {
        all.lo = glm::min(all.lo, pieces[i].lo);
        all.hi = glm::max(all.hi, pieces[i].hi);
        all.front += pieces[i].front;
        all.back += pieces[i].back;
      }
      return all;
    };
    const Piece all  = of(begin, end);
    float       best = kSmaller * surface(all.lo, all.hi);
    int         axis = -1;
    size_t      cut  = 0;
    const auto  sortAlong = [&](int a) {
      std::sort(pieces.begin() + begin, pieces.begin() + end, [a](const Piece& l, const Piece& r) { return l.lo[a] + l.hi[a] < r.lo[a] + r.hi[a]; });
    };
    if(out.size() + todo.size() + 1 < kMost)
      for(int a = 0; a < 3; a++)
      {
        sortAlong(a);
        std::vector<float> after(end - begin, 0.f);  // the surface of what is from each piece on
        glm::vec3          lo = pieces[end - 1].lo, hi = pieces[end - 1].hi;
        for(size_t i = end - 1; i > begin; i--)
        {
          lo               = glm::min(lo, pieces[i].lo);
          hi               = glm::max(hi, pieces[i].hi);
          after[i - begin] = surface(lo, hi);
        }
        lo = pieces[begin].lo;
        hi = pieces[begin].hi;
        for(size_t i = begin + 1; i < end; i++)
        {
          if(const float both = surface(lo, hi) + after[i - begin]; both < best)
          {
            best = both;
            axis = a;
            cut  = i;
          }
          lo = glm::min(lo, pieces[i].lo);
          hi = glm::max(hi, pieces[i].hi);
        }
      }
    if(axis >= 0)
    {
      sortAlong(axis);
      todo.emplace_back(begin, cut);
      todo.emplace_back(cut, end);
      continue;
    }
    const glm::vec3 half = (all.hi - all.lo) * 0.5f, middle = (all.lo + all.hi) * 0.5f;
    const glm::vec3 side = glm::vec3(half.y * half.z, half.z * half.x, half.x * half.y) * 4.f;
    const auto      over = [&](const glm::vec3& sent) {
      return glm::vec3(side.x > 0.f ? sent.x / side.x : 0.f, side.y > 0.f ? sent.y / side.y : 0.f, side.z > 0.f ? sent.z / side.z : 0.f);
    };
    out.push_back({.center       = x * middle.x + y * middle.y + z * middle.z,
                   .radius       = glm::length(half),
                   .axisX        = x,
                   .power        = glm::length(glm::max(all.front, all.back)) * std::max({e.radiance.x, e.radiance.y, e.radiance.z}),
                   .axisY        = y,
                   .renderNodeID = e.renderNodeID,
                   .halfSize     = half,
                   .radiance     = e.radiance,
                   .front        = over(all.front),
                   .back         = over(all.back)});
  }
  for(size_t i = 0; i < out.size(); i++)
    out[i].parts = uint32_t(out.size() - i);
  return out;
}

EmissiveTable buildEmissiveTable(std::span<const Emitter> emitters, int maxCut)
{
  // First pass: every triangle of each emitter, in order (EmissiveTriangle::triangleID is its place
  // after the emitter's first, which a BSDF hit reads its weight by), with its world area and
  // selection luminance; the totals over the triangles that can be sampled (area and luminance both
  // above 0), for the defensive share's mean.
  EmissiveTable                            out;
  std::vector<shaderio::EmissiveTriangle>& tris = out.triangles;
  std::vector<float>                       triArea;    // parallel to tris: 0 for one that can't be sampled
  std::vector<float>                       triLum;     // parallel to tris: its selection luminance
  std::vector<glm::vec3>                   triNormal;  // parallel to tris: the world geometric normal, for the light tree's cones
  double                                   sumArea = 0.0, sumAreaLum = 0.0;
  // each emitter's triangles, as a group, and the world bounds of those that can be sampled
  struct Span
  {
    size_t     first = 0;
    uint32_t   renderNodeID = 0;
    bool       doubleSided  = false;
    glm::vec3  lo{std::numeric_limits<float>::max()}, hi{-std::numeric_limits<float>::max()};
    glm::dvec3 normalSum{0.0};  // its triangles' normals weighted by area
    double     area = 0.0, areaLum = 0.0;
    const Emitter* emitter = nullptr;
  };
  std::vector<Span> spans;
  for(const Emitter& e : emitters)
  {
    const float lum = emissiveLuminance(e.radiance);
    const bool  own = !e.triangleLuminance.empty();
    if((!own && lum <= 0.0f) || e.positions.empty() || e.indices.size() < 3)
      continue;
    Span           span{.first = tris.size(), .renderNodeID = e.renderNodeID, .doubleSided = e.doubleSided, .emitter = &e};
    const uint32_t numTri = static_cast<uint32_t>(e.indices.size() / 3);
    for(uint32_t t = 0; t < numTri; ++t)
    {
      shaderio::EmissiveTriangle et{};
      et.radiance     = e.radiance;
      et.renderNodeID = e.renderNodeID;
      et.renderPrimID = e.renderPrimID;
      et.triangleID   = t;
      et.doubleSided  = e.doubleSided ? 1u : 0u;
      // aliasProb / aliasIndex / selection are filled in by the passes below
      float          area = 0.f, tlum = 0.f;
      glm::vec3      normal{0.f};
      const uint32_t i0 = e.indices[3 * t + 0], i1 = e.indices[3 * t + 1], i2 = e.indices[3 * t + 2];
      if(i0 < e.positions.size() && i1 < e.positions.size() && i2 < e.positions.size())
      {
        const glm::vec3 w0    = glm::vec3(e.world * glm::vec4(e.positions[i0], 1.0f));
        const glm::vec3 w1    = glm::vec3(e.world * glm::vec4(e.positions[i1], 1.0f));
        const glm::vec3 w2    = glm::vec3(e.world * glm::vec4(e.positions[i2], 1.0f));
        // as sampleEmissiveTriangle's lightN: a mirroring transform turns the edges' cross product
        // away from the side the triangle emits from (emitterMirror)
        const glm::vec3 cross = glm::cross(w1 - w0, w2 - w0) * (glm::determinant(glm::mat3(e.world)) < 0.0f ? -1.0f : 1.0f);
        area                  = 0.5f * glm::length(cross);
        tlum                  = own ? (t < e.triangleLuminance.size() ? e.triangleLuminance[t] : 0.f) : lum;
        if(area > 0.0f && tlum > 0.0f)
        {
          normal = cross / (2.0f * area);
          span.normalSum += glm::dvec3(cross) * 0.5;
          span.area += area;
          span.areaLum += static_cast<double>(area) * tlum;
          for(const glm::vec3& w : {w0, w1, w2})
          {
            span.lo = glm::min(span.lo, w);
            span.hi = glm::max(span.hi, w);
          }
        }
        else
          area = tlum = 0.f;  // degenerate or black: weight 0, never sampled
      }
      tris.push_back(et);
      triArea.push_back(area);
      triLum.push_back(tlum);
      triNormal.push_back(normal);
    }
    if(!(span.areaLum > 0.0))
    {
      // nothing of it can be sampled: no leaf, no entries
      tris.resize(span.first);
      triArea.resize(span.first);
      triLum.resize(span.first);
      triNormal.resize(span.first);
      continue;
    }
    sumArea += span.area;
    sumAreaLum += span.areaLum;
    spans.push_back(span);
  }

  // Second pass: defensive selection, per emitter. Each emitter's mean luminance L is pulled toward
  // the area-weighted mean over all of them, so a dim emitter is never starved: its weight is its area
  // times (1-f)*L + f*meanLum, shared among its triangles by area times their own luminance, so a black
  // triangle of a textured emitter stays at 0. The shader's pdfs read a triangle's weight, over the
  // area it has there (emissiveTrianglePdf): the area here is the mesh's own positions', which a skin
  // or a morph on the GPU has since moved, and only says where the samples go.
  const float         meanLum = (sumArea > 0.0) ? static_cast<float>(sumAreaLum / sumArea) : 0.0f;
  const float         f       = shaderio::EMISSIVE_DEFENSIVE_FRACTION;
  std::vector<double> triWeight(tris.size(), 0.0);
  double              totalWeight = 0.0;
  for(size_t g = 0; g < spans.size(); ++g)
  {
    const size_t first = spans[g].first, end = g + 1 < spans.size() ? spans[g + 1].first : tris.size();
    const float  mean  = static_cast<float>(spans[g].areaLum / spans[g].area);
    const float  scale = ((1.0f - f) * mean + f * meanLum) / mean;
    for(size_t i = first; i < end; ++i)
    {
      triWeight[i]   = static_cast<double>(triArea[i]) * (triLum[i] * scale);
      tris[i].weight = static_cast<float>(triWeight[i]);
      totalWeight += triWeight[i];
    }
  }

  // Third pass: build a Vose alias table so the shader selects a triangle in O(1) (no CDF binary
  // search). It samples the exact same distribution P(i) = weight_i / totalWeight, so the pdf is
  // unchanged. See https://en.wikipedia.org/wiki/Alias_method. With the light tree, one per leaf: P(i)
  // = weight_i / the leaf's weight, the leaf picked by the shader.
  // (an emitter with nothing that can be sampled has no span, so no leaf)
  if(spans.empty() || maxCut <= 0)
    buildAliasTable(tris, triWeight, 0, tris.size());
  else
  {
    std::vector<TreeLeaf> leaves;
    for(size_t g = 0; g < spans.size(); ++g)
    {
      const size_t first = spans[g].first, end = g + 1 < spans.size() ? spans[g + 1].first : tris.size();
      if(end == first)
        continue;
      buildAliasTable(tris, triWeight, first, end - first);
      double weight = 0.0;
      for(size_t i = first; i < end; ++i)
        weight += triWeight[i];
      const Cone              cone = spans[g].doubleSided ? Cone{} : normalCone(spans[g].normalSum, std::span(triNormal).subspan(first, end - first));
      shaderio::EmissiveGroup leaf{.center       = 0.5f * (spans[g].lo + spans[g].hi),
                                   .radius       = 0.5f * glm::length(spans[g].hi - spans[g].lo),
                                   .axis         = cone.axis,
                                   .cosSpread    = cone.cosSpread,
                                   .weight       = static_cast<float>(weight),
                                   .first        = static_cast<uint32_t>(first),
                                   .count        = static_cast<uint32_t>(end - first),
                                   .renderNodeID = spans[g].renderNodeID,
                                   .left         = -1,
                                   .right        = -1,
                                   .parent       = -1,
                                   .glow         = static_cast<int>(out.glows.size())};
      const Emitter&                         e     = *spans[g].emitter;
      const std::vector<shaderio::GlowLight> boxes = e.boxes ? *e.boxes : glowBoxes(e);
      out.glows.insert(out.glows.end(), boxes.begin(), boxes.end());
      leaves.push_back({leaf, spans[g].lo, spans[g].hi});
    }
    out.groups = buildLightTree(leaves, size_t(maxCut), out.cutCount);
    for(size_t i = 0; i < out.groups.size(); i++)
      if(out.groups[i].left < 0)
      {
        const uint32_t node = out.groups[i].renderNodeID;
        if(node >= out.leafOfNode.size())
          out.leafOfNode.resize(size_t(node) + 1, -1);
        out.leafOfNode[node] = int32_t(i);
      }
  }
  out.totalWeight = static_cast<float>(totalWeight);
  out.meanLum     = meanLum;
  return out;
}

}  // namespace nvvkgltf
