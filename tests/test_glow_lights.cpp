// The emitters as the rasterizer has them: the boxes fitted to them (glowBoxes, src/scene_gpu_tables.cpp), and what
// those light a surface with (shaders/glow_lights.h.slang compiled as C++), against the same sum done point by point.

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include <gtest/gtest.h>

using namespace glm;
#include <nvshaders/slang_types.h>
#include "scene_gpu_tables.hpp"
#include "../shaders/glow_lights.h.slang"
using namespace shaderio;

namespace {

constexpr float kPi = 3.14159265F;

GlowLight box(const vec3& half, const vec3& front = vec3(1.0F), const vec3& back = vec3(1.0F), const mat3& axes = mat3(1.0F))
{
  GlowLight g{};
  g.center   = {0.3F, 2.0F, -1.0F};
  g.radius   = length(half);
  g.axisX    = axes[0];
  g.axisY    = axes[1];
  g.halfSize = half;
  g.parts    = 1;
  g.radiance = vec3(1.0F);
  g.front    = front;
  g.back     = back;
  g.power    = 4.0F * length(vec3(half.y * half.z, half.z * half.x, half.x * half.y));
  return g;
}

// What the box sends a surface of normal `n` at `p`, over pi, added up over little squares of its sides; without `n`'s
// horizon if `whole`, as one vector's length along `n`
float summed(const GlowLight& g, const vec3& p, const vec3& n, bool whole = false)
{
  constexpr int kSteps = 200;
  const vec3    axis[3] = {g.axisX, g.axisY, cross(g.axisX, g.axisY)};
  double        sum     = 0.0;
  for(int a = 0; a < 3; a++)
    for(const float side : {1.0F, -1.0F})
    {
      const int   b = (a + 1) % 3, c = (a + 2) % 3;
      const vec3  out  = axis[a] * side;
      const float glow = side > 0.0F ? g.front[a] : g.back[a];
      const vec3  mid  = g.center + out * g.halfSize[a];
      if(dot(p - mid, out) <= 0.0F)
        continue;
      const double area = 4.0 * g.halfSize[b] * g.halfSize[c] / double(kSteps * kSteps);
      for(int i = 0; i < kSteps; i++)
        for(int j = 0; j < kSteps; j++)
        {
          const vec3 at = mid + axis[b] * (g.halfSize[b] * (2.0F * (float(i) + 0.5F) / kSteps - 1.0F))
                          + axis[c] * (g.halfSize[c] * (2.0F * (float(j) + 0.5F) / kSteps - 1.0F));
          const vec3  to = at - p;
          const float d2 = dot(to, to), received = dot(n, to);
          if(received > 0.0F || whole)
            sum += glow * area * double(received) * double(-dot(out, to)) / (double(kPi) * d2 * d2);
        }
    }
  return float(sum);
}

mat3 turned(std::mt19937& any)
{
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  const vec3 x = normalize(vec3(u(any), u(any), u(any) + 1.5F));
  const vec3 y = normalize(cross(vec3(0.0F, 1.0F, 0.1F), x));
  return mat3(x, y, cross(x, y));
}

// A box's twelve triangles, facing out
void addBox(std::vector<vec3>& at, std::vector<uint32_t>& of, const vec3& lo, const vec3& hi)
{
  for(int a = 0; a < 3; a++)
    for(const bool top : {false, true})
    {
      const int  b = (a + 1) % 3, c = (a + 2) % 3;
      const auto corner = [&](bool u, bool v) {
        vec3 p;
        p[a] = top ? hi[a] : lo[a];
        p[b] = u ? hi[b] : lo[b];
        p[c] = v ? hi[c] : lo[c];
        return p;
      };
      const uint32_t first = uint32_t(at.size());
      for(const vec3& p : {corner(false, false), corner(true, false), corner(true, true), corner(false, true)})
        at.push_back(p);
      for(const uint32_t i : top ? std::array<uint32_t, 6>{0, 1, 2, 0, 2, 3} : std::array<uint32_t, 6>{0, 2, 1, 0, 3, 2})
        of.push_back(first + i);
    }
}

}  // namespace

TEST(GlowLights, ABoxsLightIsTheSumOverItsSides)
{
  std::mt19937                          any(7);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  for(int i = 0; i < 60; i++)
  {
    const GlowLight g = box(vec3(0.02F, 0.02F, 0.02F) + vec3(u(any), u(any), u(any)) * 0.6F, vec3(u(any), u(any), 1.0F), vec3(u(any), 1.0F, u(any)), turned(any));
    const vec3 from = normalize(vec3(u(any), u(any), u(any)) - 0.5F);
    const vec3 p    = g.center + from * g.radius * (1.1F + 14.0F * u(any) * u(any));  // (near, and past where it is a point)
    const vec3 form = glowForm(g, p, vec3(0.0F), false);
    for(const vec3& n : {vec3(1.0F, 0.0F, 0.0F), vec3(0.0F, 1.0F, 0.0F), vec3(0.0F, 0.0F, 1.0F)})
      EXPECT_NEAR(dot(form, n), summed(g, p, n, true), 0.02F * length(form) + 1.0e-6F) << i;
  }
}

TEST(GlowLights, NothingInsideTheBoxAndNothingFromADarkSide)
{
  const GlowLight g = box({0.6F, 0.1F, 0.05F}, {0.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 0.0F});
  const auto at = [&](const vec3& from) { return length(glowForm(g, g.center + from, vec3(0.0F), false)); };
  EXPECT_EQ(at(vec3(0.0F)), 0.0F);
  EXPECT_GT(at({0.0F, 0.0F, 1.0F}), 0.0F);
  EXPECT_EQ(at({0.0F, 0.0F, -1.0F}), 0.0F);
  EXPECT_EQ(at({0.0F, 1.0F, 0.0F}), 0.0F);
}

// A sign that hangs on a wall, seen from the wall, the ceiling over it and the floor under it
TEST(GlowLights, ASurfaceUnderTheBoxsHorizonIsLitByWhatIsOverIt)
{
  const GlowLight g = box({0.6F, 0.125F, 0.05F});
  std::mt19937    any(3);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for(int i = 0; i < 80; i++)
  {
    const vec3     n = normalize(vec3(u(any), u(any), u(any)));
    const vec3     p = g.center + normalize(vec3(u(any), u(any), u(any))) * (0.75F + std::abs(u(any)) * 2.0F);
    const GlowSeen s = glowSeen(g, p, n, false);
    const float    f = length(glowForm(g, p, vec3(0.0F), false));
    EXPECT_NEAR(s.light * std::max(dot(n, s.dir), 0.0F) / kPi, summed(g, p, n), 0.02F * f) << i;
    if(s.light > 0.0F)
      EXPECT_GT(dot(n, s.dir), 0.0F);
  }
}

// A window sunk halfway into its wall: the wall gets what its thin sides send over it, and no more
TEST(GlowLights, AWindowLightsItsWallByWhatStandsOutOfIt)
{
  const GlowLight g = box({0.55F, 0.65F, 0.03F});
  const vec3      n(0.0F, 0.0F, 1.0F);
  for(const float away : {0.01F, 0.03F, 0.1F, 0.4F, 2.0F})
    for(const float along : {0.0F, 0.3F, 0.7F})
    {
      const vec3     p     = g.center + vec3(0.55F + away, along, 0.0F);
      const GlowSeen s     = glowSeen(g, p, n, false);
      const float    exact = summed(g, p, n);
      EXPECT_NEAR(s.light * std::max(dot(n, s.dir), 0.0F) / kPi, exact, 0.03F * exact + 2.0e-5F) << away << " " << along;
    }
}

// What the light lists go by (glowReach): never under what arrives anywhere in a cluster, and nothing behind a panel
TEST(GlowLights, AClusterHasTheBoxesThatLightIt)
{
  std::mt19937                          any(11);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  int                                   without = 0;
  for(int i = 0; i < 400; i++)
  {
    GlowLight g = box(vec3(0.02F) + vec3(u(any), u(any), u(any)) * 0.6F, vec3(u(any), 0.0F, 1.0F), vec3(0.0F, u(any), 0.0F), turned(any));
    if(i % 2 == 0)
    {
      g.halfSize.z = 0.0F;  // a panel
      g.radius     = length(g.halfSize);
      g.power      = 4.0F * g.halfSize.x * g.halfSize.y;
    }
    LightClusterBox in_;
    in_.lo            = g.center + (vec3(u(any), u(any), u(any)) - 0.5F) * 12.0F;
    in_.hi            = in_.lo + vec3(u(any), u(any), u(any)) * 3.0F;
    const float inv   = glowInvRange(g, 4.0F);
    const float reach = glowReach(in_, g.center, g.axisX, g.axisY, g, inv);
    float       most  = 0.0F;
    for(int k = 0; k < 60; k++)
    {
      const vec3 p = in_.lo + (in_.hi - in_.lo) * vec3(u(any), u(any), u(any));
      if(length(p - g.center) > g.radius)
        most = std::max(most, glowShare(g, p, 4.0F) * glowSeen(g, p, vec3(0.0F), true).light);
    }
    EXPECT_LE(most, reach * 1.02F) << i;
    without += reach == 0.0F ? 1 : 0;
  }
  EXPECT_GT(without, 60);
}

TEST(GlowLights, FadesToNothingAtItsRangeAndReachesFartherInTheDark)
{
  const GlowLight g = box({0.6F, 0.125F, 0.05F});
  for(const float scale : {1.0F, 100.0F})
  {
    const float range = 1.0F / glowInvRange(g, scale);
    EXPECT_GT(glowShare(g, g.center + vec3(0.0F, 0.0F, range * 0.3F), scale), 0.99F);
    EXPECT_GT(glowShare(g, g.center + vec3(0.0F, 0.0F, range * 0.9F), scale), 0.0F);
    EXPECT_EQ(glowShare(g, g.center + vec3(0.0F, 0.0F, range * 1.01F), scale), 0.0F);
    // what is cut off there is little, whatever the exposure
    EXPECT_NEAR(g.power / (range * range) * scale / 64.0F, GLOW_LEAST, 1e-4F);
  }
  EXPECT_NEAR(glowInvRange(g, 1.0F) / glowInvRange(g, 100.0F), 10.0F, 0.01F);
}

// The points the shadow rays go to are on the sides that can be seen, and as often as those send light
TEST(GlowLights, ShadowRaysGoToTheSidesThatFaceThePoint)
{
  const GlowLight g = box({0.5F, 0.2F, 0.1F}, vec3(1.0F), vec3(1.0F), mat3(1.0F));
  const vec3      p = g.center + vec3(1.5F, 0.1F, 1.0F);  // sees +x and +z
  std::mt19937                          any(5);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  for(int i = 0; i < 500; i++)
  {
    const vec3 at = glowPoint(g, p, {u(any), u(any), u(any)}) - g.center;
    EXPECT_TRUE(std::abs(at.x - 0.5F) < 1e-4F || std::abs(at.z - 0.1F) < 1e-4F);
    EXPECT_LE(std::abs(at.x), 0.5001F);
    EXPECT_LE(std::abs(at.y), 0.2001F);
    EXPECT_LE(std::abs(at.z), 0.1001F);
  }
}

TEST(GlowLights, AMeshOfOneBoxIsThatBox)
{
  std::vector<vec3>     at;
  std::vector<uint32_t> of;
  addBox(at, of, {-0.5F, -0.5F, -0.5F}, {0.5F, 0.5F, 0.5F});
  const mat4 world = translate(mat4(1.0F), {1.0F, 2.0F, 3.0F}) * rotate(mat4(1.0F), 0.7F, vec3(0.0F, 1.0F, 0.0F)) * scale(mat4(1.0F), {1.2F, 0.25F, 0.05F});
  const std::vector<GlowLight> boxes = nvvkgltf::glowBoxes({.renderNodeID = 9, .radiance = {1.0F, 4.0F, 2.0F}, .world = world, .positions = at, .indices = of});
  ASSERT_EQ(boxes.size(), 1u);
  const GlowLight& g = boxes[0];
  EXPECT_LT(length(g.center - vec3(1.0F, 2.0F, 3.0F)), 1e-4F);
  EXPECT_LT(length(g.halfSize - vec3(0.6F, 0.125F, 0.025F)), 1e-4F);
  EXPECT_LT(length(g.front - vec3(1.0F)), 1e-3F);
  EXPECT_LT(length(g.back - vec3(1.0F)), 1e-3F);
  EXPECT_EQ(g.renderNodeID, 9u);
  EXPECT_EQ(g.parts, 1u);
  // candela, by its strongest colour, along its corner at most
  EXPECT_NEAR(g.power, 4.0F * length(vec3(0.25F * 0.05F, 0.05F * 1.2F, 1.2F * 0.25F)), 1e-3F);
}

TEST(GlowLights, APanelLightsToItsFrontAlone)
{
  const std::vector<vec3>      at = {{-1.0F, -0.5F, 0.0F}, {1.0F, -0.5F, 0.0F}, {1.0F, 0.5F, 0.0F}, {-1.0F, 0.5F, 0.0F}};
  const std::vector<uint32_t>  of = {0, 1, 2, 0, 2, 3};
  nvvkgltf::Emitter            panel{.radiance = vec3(1.0F), .positions = at, .indices = of};
  const std::vector<GlowLight> one = nvvkgltf::glowBoxes(panel);
  ASSERT_EQ(one.size(), 1u);
  EXPECT_NEAR(one[0].front.z, 1.0F, 1e-4F);
  EXPECT_EQ(one[0].back.z, 0.0F);
  panel.doubleSided = true;
  EXPECT_NEAR(nvvkgltf::glowBoxes(panel)[0].back.z, 1.0F, 1e-4F);
  // half of it black
  const std::vector<float> lums = {1.0F, 0.0F};
  panel.triangleLuminance       = lums;
  EXPECT_NEAR(nvvkgltf::glowBoxes(panel)[0].front.z, 0.5F, 1e-4F);
}

// A house's windows are one mesh
TEST(GlowLights, PartsThatAreApartAreABoxEach)
{
  std::vector<vec3>     at;
  std::vector<uint32_t> of;
  for(int i = 0; i < 9; i++)
  {
    const vec3 lo(float(i % 3) * 3.0F, float(i / 3) * 3.2F, 0.0F);
    addBox(at, of, lo, lo + vec3(1.1F, 1.3F, 0.06F));
  }
  const std::vector<GlowLight> boxes = nvvkgltf::glowBoxes({.radiance = vec3(260.0F), .positions = at, .indices = of});
  ASSERT_EQ(boxes.size(), 9u);
  for(size_t i = 0; i < boxes.size(); i++)
  {
    EXPECT_LT(length(boxes[i].halfSize - vec3(0.55F, 0.65F, 0.03F)), 1e-4F);
    EXPECT_NEAR(boxes[i].front.z, 1.0F, 1e-3F);
    EXPECT_EQ(boxes[i].parts, 9u - uint32_t(i));
  }
}

// Every leaf of the light tree says where its boxes are
TEST(GlowLights, TheTreesLeavesHaveTheirBoxes)
{
  std::vector<vec3>     at;
  std::vector<uint32_t> of;
  addBox(at, of, vec3(0.0F), vec3(1.0F));
  addBox(at, of, vec3(6.0F, 0.0F, 0.0F), vec3(7.0F, 1.0F, 1.0F));
  std::vector<nvvkgltf::Emitter> emitters;
  for(uint32_t i = 0; i < 5; i++)
    emitters.push_back({.renderNodeID = 10 + i, .radiance = vec3(1.0F), .world = translate(mat4(1.0F), {0.0F, 0.0F, float(i) * 4.0F}), .positions = at, .indices = of});
  const nvvkgltf::EmissiveTable table = nvvkgltf::buildEmissiveTable(emitters, 3);
  EXPECT_EQ(table.glows.size(), 10u);
  int leaves = 0;
  for(const EmissiveGroup& g : table.groups)
  {
    if(g.left >= 0)
    {
      EXPECT_EQ(g.glow, -1);
      continue;
    }
    leaves++;
    ASSERT_LT(size_t(g.glow), table.glows.size());
    EXPECT_EQ(table.glows[size_t(g.glow)].renderNodeID, g.renderNodeID);
    EXPECT_EQ(table.glows[size_t(g.glow)].parts, 2u);
  }
  EXPECT_EQ(leaves, 5);
}
