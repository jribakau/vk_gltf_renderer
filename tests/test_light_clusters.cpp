// The rasterizer's light clusters (shaders/light_clusters.h.slang) compiled as C++: that a lamp which
// lights a point is in the point's cluster, whatever the camera, and that the clusters do cull.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

using namespace glm;
#include <nvshaders/slang_types.h>
#include "../shaders/light_clusters.h.slang"
using namespace shaderio;

namespace {

constexpr float kWidth  = 1920.0F;
constexpr float kHeight = 1080.0F;

struct Lamp
{
  vec3  position;
  vec3  direction{0.0F, 0.0F, -1.0F};
  float power    = 100.0F;
  float range    = 0.0F;  // 0: none
  float radius   = 0.0F;
  float cosOuter = -1.0F;  // -1: a point light
};

// What it sends to `p`, facing it (KHR_lights_punctual, as nvshaders/light_contrib.h.slang has it; the
// cone's soft edge left out, which only lowers it)
float irradiance(const Lamp& l, const vec3& p)
{
  const vec3  to = p - l.position;
  const float d  = length(to);
  float       e  = l.power / max(d * d, l.radius * l.radius);
  if(l.range > 0.0F)
    e *= max(0.0F, 1.0F - std::pow(d / l.range, 4.0F));
  if(l.cosOuter > -1.0F && dot(to / d, l.direction) <= l.cosOuter)
    e = 0.0F;
  return e;
}

float reach(const LightClusterBox& box, const Lamp& l)
{
  const float sinOuter = l.cosOuter > -1.0F ? std::sqrt(1.0F - l.cosOuter * l.cosOuter) : 0.0F;
  return lightClusterReach(box, l.position, l.direction, l.power, l.range > 0.0F ? 1.0F / l.range : 0.0F, l.radius, l.cosOuter, sinOuter);
}

// The clusters' boxes for a projection, worked out as light_clusters.slang does
std::vector<LightClusterBox> boxesFor(const mat4& proj, bool orthographic)
{
  const mat4 inv  = inverse(proj);
  const auto view = [&](vec2 ndc, float z) {
    const vec4 v = inv * vec4(ndc, z, 1.0F);
    return vec3(v) / v.w;
  };
  std::vector<LightClusterBox> boxes;
  for(int c = 0; c < LC_CLUSTERS; c++)
  {
    const vec2 tile(c % LC_TILES_X, (c / LC_TILES_X) % LC_TILES_Y);
    vec3       a[4], b[4];
    for(int i = 0; i < 4; i++)
    {
      const vec2 side(i & 1, i >> 1);
      const vec2 ndc = (tile + side) * vec2(2.0F / LC_TILES_X, 2.0F / LC_TILES_Y) - 1.0F + (side * 2.0F - 1.0F) * vec2(2.0F / kWidth, 2.0F / kHeight);
      a[i] = view(ndc, 0.25F);
      b[i] = view(ndc, 0.75F);
    }
    boxes.push_back(lightClusterBox(a, b, c / (LC_TILES_X * LC_TILES_Y), orthographic));
  }
  return boxes;
}

int clusterOf(const mat4& proj, const vec3& p)
{
  const vec4 clip = proj * vec4(p, 1.0F);
  const vec2 px   = (vec2(clip) / clip.w * 0.5F + 0.5F) * vec2(kWidth, kHeight);
  return lightClusterIndex(px.x, px.y, kWidth, kHeight, -p.z);
}

std::vector<Lamp> randomLamps(std::mt19937& rng, int count, bool ranged)
{
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  std::vector<Lamp>                     lamps;
  for(int i = 0; i < count; i++)
  {
    Lamp l;
    l.position  = vec3(u(rng) * 40.0F - 20.0F, u(rng) * 20.0F - 10.0F, 5.0F - u(rng) * 60.0F);
    l.direction = normalize(vec3(u(rng), u(rng), u(rng)) - 0.5F + 1e-3F);
    l.power     = 1.0F + 500.0F * u(rng);
    l.range     = ranged ? 0.5F + 6.0F * u(rng) : 0.0F;
    l.radius    = u(rng) < 0.5F ? 0.0F : 0.3F * u(rng);
    l.cosOuter  = u(rng) < 0.5F ? -1.0F : std::cos(radians(5.0F + 84.0F * u(rng)));
    lamps.push_back(l);
  }
  return lamps;
}

TEST(LightClusters, TheSlicesCoverEveryDepthWithoutAGap)
{
  EXPECT_EQ(lightClusterSlice(-1.0F), 0);
  EXPECT_EQ(lightClusterSlice(0.0F), 0);
  EXPECT_EQ(lightClusterSlice(std::nanf("")), 0);
  EXPECT_EQ(lightClusterSlice(1.0e9F), LC_SLICES - 1);
  EXPECT_FLOAT_EQ(lightClusterSliceStart(1), LC_NEAR);
  EXPECT_NEAR(lightClusterSliceStart(LC_SLICES - 1), LC_FAR, 0.01F);
  int last = 0;
  for(float d = 0.01F; d < 2000.0F; d *= 1.003F)
  {
    const int s = lightClusterSlice(d);
    EXPECT_GE(s, last);
    EXPECT_LE(s, last + 1) << d;
    EXPECT_GE(d, lightClusterSliceStart(s) * 0.9999F);
    EXPECT_LE(d, lightClusterSliceStart(s + 1) * 1.0001F);
    last = s;
  }
  EXPECT_EQ(last, LC_SLICES - 1);
}

TEST(LightClusters, APixelsClusterStaysInTheTable)
{
  for(const vec3& p : {vec3(0.0F), vec3(kWidth, kHeight, 1.0e9F), vec3(-5.0F, -5.0F, 1.0F), vec3(kWidth - 0.5F, kHeight - 0.5F, 3.0F)})
  {
    const int c = lightClusterIndex(p.x, p.y, kWidth, kHeight, p.z);
    EXPECT_GE(c, 0);
    EXPECT_LT(c, LC_CLUSTERS);
  }
  // half precision, as the occlusion pass keeps a depth, moves it no further than the boxes' slack
  EXPECT_LT(1.0F / 2048.0F, LC_DEPTH_SLACK);
}

// The one thing culling must never do: lose a lamp that lights something
TEST(LightClusters, ALampThatLightsAPointIsInItsClusterAndNeverRatedTooLow)
{
  std::mt19937                          rng(7);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  const mat4 perspective  = perspectiveRH_ZO(radians(60.0F), kWidth / kHeight, 0.01F, 1000.0F);
  const mat4 orthographic = orthoRH_ZO(-16.0F, 16.0F, -9.0F, 9.0F, -50.0F, 100.0F);
  for(const bool ortho : {false, true})
  {
    const mat4                         proj  = ortho ? orthographic : perspective;
    const std::vector<LightClusterBox> boxes = boxesFor(proj, ortho);
    int                                lit   = 0;
    for(const bool ranged : {true, false})
    {
      const std::vector<Lamp> lamps = randomLamps(rng, 60, ranged);
      for(int i = 0; i < 4000; i++)
      {
        const vec2 ndc(u(rng) * 2.0F - 1.0F, u(rng) * 2.0F - 1.0F);
        const vec4 v = inverse(proj) * vec4(ndc, ortho ? u(rng) : 1.0F - std::pow(10.0F, -5.0F * u(rng)), 1.0F);
        const vec3 p = vec3(v) / v.w;
        const LightClusterBox& box = boxes[clusterOf(proj, p)];
        for(const Lamp& l : lamps)
        {
          const float e = irradiance(l, p);
          if(e <= 0.0F)
            continue;
          lit++;
          const float r = reach(box, l);
          ASSERT_GT(r, 0.0F) << (ortho ? "orthographic " : "perspective ") << p.x << "," << p.y << "," << p.z;
          // (a point within a centimetre of a lamp is rated as at a centimetre)
          ASSERT_GE(r * 1.001F, min(e, l.power * 1.0e4F));
        }
      }
    }
    EXPECT_GT(lit, 10000);
  }
}

TEST(LightClusters, LampsWithARangeAreCulled)
{
  std::mt19937                       rng(11);
  const mat4                         proj  = perspectiveRH_ZO(radians(60.0F), kWidth / kHeight, 0.01F, 1000.0F);
  const std::vector<LightClusterBox> boxes = boxesFor(proj, false);
  const std::vector<Lamp>            lamps = randomLamps(rng, 200, true);
  size_t                             total = 0;
  for(const LightClusterBox& box : boxes)
    for(const Lamp& l : lamps)
      total += reach(box, l) > 0.0F ? 1 : 0;
  const float mean = float(total) / float(boxes.size());
  EXPECT_LT(mean, 6.0F) << "of 200";
  EXPECT_GT(mean, 0.1F);
}

TEST(LightClusters, ASpotIsKeptToItsCone)
{
  LightClusterBox box{vec3(-0.5F, -0.5F, -10.5F), vec3(0.5F, 0.5F, -9.5F)};
  Lamp            l{.position = vec3(0.0F), .cosOuter = std::cos(radians(20.0F))};
  EXPECT_GT(reach(box, l), 0.0F);  // straight ahead
  l.direction = vec3(0.0F, 0.0F, 1.0F);
  EXPECT_EQ(reach(box, l), 0.0F);  // behind it
  l.direction = vec3(1.0F, 0.0F, 0.0F);
  EXPECT_EQ(reach(box, l), 0.0F);  // to its side
}

TEST(LightClusters, ALightIsFoundByItsIndexInItsOwnRowOnly)
{
  std::vector<uint32_t> table(size_t(LC_CLUSTERS) * LC_STRIDE, 0u);
  table[5 * LC_STRIDE]     = 2;
  table[5 * LC_STRIDE + 1] = 40;
  table[5 * LC_STRIDE + 2] = 7;
  EXPECT_EQ(lightClusterFind(table.data(), 5, 40), 0);
  EXPECT_EQ(lightClusterFind(table.data(), 5, 7), 1);
  EXPECT_EQ(lightClusterFind(table.data(), 5, 0), -1);
  EXPECT_EQ(lightClusterFind(table.data(), 6, 7), -1);
}

}  // namespace
