// The rasterizer's bounced light: the probes' arithmetic (shaders/gi_probes.h.slang) compiled as C++, and
// which of them a frame updates (src/gi_schedule.hpp).

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <cmath>
#include <functional>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

using namespace glm;
#include <nvshaders/slang_types.h>
#include "../shaders/gi_probes.h.slang"
#include "../src/gi_schedule.hpp"
using namespace shaderio;

namespace {

const vec3  kEye{0.3F, 1.6F, -0.2F};
const float kSpacing = 0.5F;

// A table whose probes about kEye each hold what `light` and `depth` (a distance by direction) say
struct Table
{
  std::vector<uint32_t> words = std::vector<uint32_t>(size_t(GI_HEADER) + size_t(GI_PROBES) * GI_STRIDE, 0u);

  Table() { words[0] = giBits(kSpacing); }

  void fill(int cascade, const std::function<vec3(vec3 position, vec3 direction)>& radiance,
            const std::function<float(vec3 position, vec3 direction)>& distance, const std::function<bool(vec3)>& known)
  {
    const float s = giSpacing(kSpacing, cascade);
    for(int z = 0; z < GI_NZ; z++)
      for(int y = 0; y < GI_NY; y++)
        for(int x = 0; x < GI_NX; x++)
        {
          const int  cx = giFirst(kEye.x, s, GI_NX) + x, cy = giFirst(kEye.y, s, GI_NY) + y, cz = giFirst(kEye.z, s, GI_NZ) + z;
          const vec3 p = vec3(float(cx), float(cy), float(cz)) * s;
          if(!known(p))
            continue;
          uint32_t* row = words.data() + giRow(cascade, cx, cy, cz);
          row[0] = uint32_t(cx), row[1] = uint32_t(cy), row[2] = uint32_t(cz);
          row[GI_COUNT] = giBits(1.0F);
          vec3 sum[4]   = {};
          for(int i = 0; i < GI_RAYS; i++)
          {
            const vec3 d = giRayDirection(i);
            const vec3 l = radiance(p, d) / float(GI_RAYS);
            sum[0] += l, sum[1] += l * d.x, sum[2] += l * d.y, sum[3] += l * d.z;
          }
          for(int i = 0; i < 12; i++)
            row[GI_LIGHT + i] = giBits(sum[i / 3][i % 3]);
          for(int i = 0; i < GI_DEPTH_SIDE * GI_DEPTH_SIDE; i++)
          {
            const float t     = min(distance(p, giDepthDirection(i % GI_DEPTH_SIDE, i / GI_DEPTH_SIDE)), giMaxDepth(s));
            row[GI_DEPTH + i] = giPack(t, t * t);
          }
        }
  }
};

const auto kEverywhere = [](vec3) { return true; };
const auto kFar        = [](vec3, vec3) { return 1.0e6F; };

TEST(GiProbes, EveryProbeInAWindowHasItsOwnRow)
{
  for(const float eye : {-1000.2F, -0.1F, 0.0F, 3.7F, 5000.0F})
    for(int cascade = 0; cascade < GI_CASCADES; cascade++)
    {
      const float   s     = giSpacing(kSpacing, cascade);
      const int     first = giFirst(eye, s, GI_NX);
      std::set<int> rows;
      for(int slot = 0; slot < GI_NX; slot++)
      {
        const int point = giPointOfSlot(slot, first, GI_NX);
        EXPECT_GE(point, first);
        EXPECT_LT(point, first + GI_NX);
        EXPECT_EQ(giWrap(point, GI_NX), slot);
        rows.insert(giRow(cascade, point, 0, 0));
      }
      EXPECT_EQ(rows.size(), size_t(GI_NX));
      // the eye is in the middle, with a cell's corners on both sides of every point well within
      EXPECT_LE(float(first + GI_NX / 2 - 1) * s, eye);
      EXPECT_GT(float(first + GI_NX / 2) * s, eye);
    }
  EXPECT_EQ(giRow(GI_CASCADES - 1, GI_NX - 1, GI_NY - 1, GI_NZ - 1) + GI_STRIDE, GI_HEADER + GI_PROBES * GI_STRIDE);
}

TEST(GiProbes, TheRaysCoverTheSphereEvenlyAndATurnKeepsThem)
{
  std::mt19937                          rng(5);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  for(int round = 0; round < 20; round++)
  {
    const vec4 q = giRandomTurn(u(rng), u(rng), u(rng));
    EXPECT_NEAR(length(q), 1.0F, 1.0e-5F);
    vec3 mean{0.0F}, squares{0.0F};
    for(int i = 0; i < GI_RAYS; i++)
    {
      const vec3 d = giTurn(q, giRayDirection(i));
      EXPECT_NEAR(length(d), 1.0F, 1.0e-4F);
      mean += d / float(GI_RAYS);
      squares += d * d / float(GI_RAYS);
    }
    EXPECT_LT(length(mean), 0.02F);
    for(int a = 0; a < 3; a++)
      EXPECT_NEAR(squares[a], 1.0F / 3.0F, 0.01F);
  }
}

TEST(GiProbes, TheOctahedronComesBackAndFoldsAtItsEdges)
{
  for(int i = 0; i < 500; i++)
  {
    const vec3 d  = normalize(vec3(std::sin(float(i)), std::cos(1.7F * float(i)), std::sin(2.3F * float(i) + 1.0F)));
    const vec2 uv = giOctEncode(d);
    EXPECT_LT(length(giOctDecode(uv.x, uv.y) - d), 1.0e-4F);
  }
  // a texel one step over an edge is the one whose direction continues there
  const int n = GI_DEPTH_SIDE;
  for(int k = 0; k < n; k++)
    for(const auto& [ox, oy, ix, iy] : {std::array{-1, k, 0, k}, std::array{n, k, n - 1, k}, std::array{k, -1, k, 0}, std::array{k, n, k, n - 1}})
    {
      const int at = giDepthTexel(ox, oy);
      ASSERT_GE(at, 0);
      ASSERT_LT(at, n * n);
      EXPECT_GT(dot(giDepthDirection(at % n, at / n), giDepthDirection(ix, iy)), 0.85F) << ox << "," << oy;
    }
}

TEST(GiProbes, TheMeanAboutANormalKeepsTheLightsEnergyAndIsNeverNegative)
{
  EXPECT_FLOAT_EQ(giMean(0.7F, 0.0F, 0.0F, 0.0F, vec3(0.0F, 1.0F, 0.0F)), 0.7F);  // the same from every side
  EXPECT_EQ(giMean(0.0F, 0.0F, 0.0F, 0.0F, vec3(0.0F, 1.0F, 0.0F)), 0.0F);
  for(const float r : {0.1F, 0.4F, 0.8F, 1.0F})
  {
    double sum = 0.0;
    float  low = 1.0F, before = -1.0F;
    for(int i = 0; i < 4000; i++)  // over the sphere of normals
    {
      const float c = -1.0F + (2.0F * float(i) + 1.0F) / 4000.0F;
      const float e = giMean(1.0F, 0.0F, r, 0.0F, vec3(std::sqrt(1.0F - c * c), c, 0.0F));
      sum += double(e) / 4000.0;
      low = min(low, e);
      EXPECT_GE(e, before - 1.0e-5F);  // brighter the nearer it faces the light
      before = e;
    }
    EXPECT_NEAR(sum, 1.0, 0.002) << r;
    EXPECT_GE(low, 0.0F);
  }
  const vec3 up(0.0F, 1.0F, 0.0F);
  EXPECT_NEAR(giMean(0.5F, 0.0F, 0.25F, 0.0F, up), 1.0F, 1.0e-5F);    // under an open sky of 1, on black ground
  EXPECT_NEAR(giMean(0.5F, 0.0F, 0.25F, 0.0F, -up), 0.0F, 1.0e-5F);   // and under a ceiling's face
  EXPECT_NEAR(giMean(0.25F, 0.0F, 0.25F, 0.0F, up), 1.0F, 1.0e-5F);   // before one lamp that brings pi
  EXPECT_NEAR(giMean(1.0F, 0.0F, 0.5F, 0.0F, vec3(0.6F, 0.8F, 0.0F)), giMean(1.0F, 0.0F, 0.50001F, 0.0F, vec3(0.6F, 0.8F, 0.0F)), 1.0e-3F);
}

TEST(GiProbes, EvenLightIsGatheredWhole)
{
  Table table;
  for(int c = 0; c < GI_CASCADES; c++)
    table.fill(c, [](vec3, vec3) { return vec3(0.25F, 0.5F, 1.0F); }, kFar, kEverywhere);
  std::mt19937                          rng(9);
  std::uniform_real_distribution<float> u(-1.0F, 1.0F);
  for(int i = 0; i < 300; i++)
  {
    const vec3     p = kEye + vec3(u(rng), 0.25F * u(rng), u(rng)) * 30.0F;
    const vec3     n = normalize(vec3(u(rng), u(rng), u(rng)) + 1.0e-3F);
    const GiAround a = giAround(table.words.data(), kEye, p, n, normalize(kEye - p));
    EXPECT_LT(a.outside, 1.0e-3F);
    const vec3 e = giIrradiance(a.light, n);
    EXPECT_NEAR(e.x, 0.25F, 0.01F);
    EXPECT_NEAR(e.y, 0.5F, 0.02F);
    EXPECT_NEAR(e.z, 1.0F, 0.04F);
  }
  EXPECT_FLOAT_EQ(giAround(table.words.data(), kEye, kEye + vec3(500.0F, 0.0F, 0.0F), vec3(0, 1, 0), vec3(0, 1, 0)).outside, 1.0F);
}

// A dark room and a bright one, a thin wall between them at x = 0.75, half way between two probes
TEST(GiProbes, AWallKeepsALitRoomsLightOutOfTheDarkOne)
{
  const float wall = 0.75F;
  Table       table;
  for(int c = 0; c < GI_CASCADES; c++)
    table.fill(
        c, [&](vec3 p, vec3) { return vec3(p.x > wall ? 1.0F : 0.0F); },
        [&](vec3 p, vec3 d) {
          const float t = (wall - p.x) / d.x;
          return t > 0.0F ? t : 1.0e6F;
        },
        kEverywhere);
  const auto at = [&](vec3 p, vec3 n) { return giIrradiance(giAround(table.words.data(), kEye, p, n, n).light, n).x; };
  for(const float y : {1.1F, 1.3F, 1.52F, 1.75F})
  {
    EXPECT_LT(at(vec3(wall, y, 0.1F), vec3(-1.0F, 0.0F, 0.0F)), 0.02F) << y;       // the wall's dark face
    EXPECT_GT(at(vec3(wall, y, 0.1F), vec3(1.0F, 0.0F, 0.0F)), 0.98F) << y;        // its lit one
    EXPECT_LT(at(vec3(wall - 0.2F, y, 0.1F), vec3(0.0F, 1.0F, 0.0F)), 0.05F) << y;  // a floor by it
    EXPECT_LT(at(vec3(wall - 0.05F, y, 0.1F), vec3(0.0F, 1.0F, 0.0F)), 0.25F) << y;  // ...in the corner some leaks
  }
}

TEST(GiProbes, AProbeThatKnowsNothingLeavesItsLightToTheNextCascade)
{
  Table table;
  for(int c = 1; c < GI_CASCADES; c++)
    table.fill(c, [](vec3, vec3) { return vec3(2.0F); }, kFar, kEverywhere);
  const GiAround a = giAround(table.words.data(), kEye, kEye, vec3(0, 1, 0), vec3(0, 1, 0));
  EXPECT_NEAR(giIrradiance(a.light, vec3(0, 1, 0)).x, 2.0F, 0.05F);
  // and where none does, there is no light but no nonsense either
  Table empty;
  EXPECT_EQ(giIrradiance(giAround(empty.words.data(), kEye, kEye, vec3(0, 1, 0), vec3(0, 1, 0)).light, vec3(0, 1, 0)).x, 0.0F);
}

TEST(GiProbes, AProbeInsideSomethingLightsNothing)
{
  Table table;
  for(int c = 0; c < GI_CASCADES; c++)
    table.fill(c, [](vec3, vec3) { return vec3(1.0F); }, kFar, kEverywhere);
  for(int i = 0; i < GI_PROBES; i++)
    table.words[size_t(GI_HEADER) + size_t(i) * GI_STRIDE + GI_SOLID] = giBits(0.5F);
  EXPECT_EQ(giAround(table.words.data(), kEye, kEye, vec3(0, 1, 0), vec3(0, 1, 0)).light.weight, 0.0F);
}

// A probe's mean light over a run of rounds, blended as gi_probes.slang does
struct Held
{
  GiTrend trend{};
  float   mean = 0.0F, count = 0.0F;

  void round(float now)
  {
    trend            = giFollow(trend, now, mean, count == 0.0F);
    const float keep = giKeep(true, count, giChanging(trend, mean));
    mean += (now - mean) / (keep + 1.0F);
    count = keep + 1.0F;
  }
};

TEST(GiProbes, AChangedLightIsTakenUpAtOnceAndAnUnevenOneIsAveraged)
{
  EXPECT_EQ(giKeep(false, 8.0F, false), 0.0F);  // another point's
  EXPECT_EQ(giKeep(true, 0.0F, false), 0.0F);
  EXPECT_EQ(giKeep(true, 1000.0F, false), GI_MAX_COUNT - 1.0F);
  EXPECT_EQ(giKeep(true, GI_MAX_COUNT, true), GI_CHANGED_COUNT);

  std::mt19937                          rng(3);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  Held                                  probe;
  for(int i = 0; i < 40; i++)
    probe.round(1.0F + 0.2F * (u(rng) - 0.5F));
  EXPECT_NEAR(probe.mean, 1.0F, 0.05F);
  EXPECT_GT(probe.count, GI_MAX_COUNT - 1.0F);
  for(int i = 0; i < 16; i++)  // the lamp goes down by a third
    probe.round(0.7F + 0.14F * (u(rng) - 0.5F));
  EXPECT_NEAR(probe.mean, 0.7F, 0.05F);

  // a small bright thing one round in eight meets: the light is uneven, not changing
  Held  uneven;
  float low = 1.0e9F, high = 0.0F;
  int   cut = 0;
  for(int i = 0; i < 2000; i++)
  {
    uneven.round(u(rng) < 0.125F ? 8.0F : 0.0F);
    if(i < 100)
      continue;
    low = min(low, uneven.mean), high = max(high, uneven.mean);
    cut += uneven.count <= GI_CHANGED_COUNT + 1.0F ? 1 : 0;
  }
  EXPECT_LT(cut, 100);  // of 1900
  EXPECT_LT(high, 5.0F);
}

// A probe among buildings: of the lamps its rounds pick from, which all send alike, a tenth reach it. It must
// come to hold a tenth of their light. What is far brighter than the rest is still cut.
TEST(GiProbes, ALampFewPicksGetToIsNotLost)
{
  std::mt19937                          rng(11);
  std::uniform_real_distribution<float> u(0.0F, 1.0F);
  double                                sum    = 0.0;
  const int                             probes = 200;
  for(int p = 0; p < probes; p++)
  {
    Held probe;
    for(int i = 0; i < 300; i++)
    {
      vec3 now(0.02F);  // what bounces about besides
      for(int k = 0; k < GI_GLOWS; k++)
        now += giCapped(vec3(u(rng) < 0.1F ? 1.0F : 0.0F), probe.count > 0.0F ? probe.mean : 0.0F) / float(GI_GLOWS);
      probe.round(now.x);
    }
    sum += double(probe.mean) / probes;
  }
  EXPECT_NEAR(sum, 0.12, 0.015);

  EXPECT_EQ(giCapped(vec3(50.0F, 5.0F, 0.0F), 0.0F), vec3(50.0F, 5.0F, 0.0F));  // it holds nothing yet
  EXPECT_EQ(giCapped(vec3(50.0F, 5.0F, 0.0F), 1.0F), vec3(50.0F, 5.0F, 0.0F));
  const vec3 cut = giCapped(vec3(5000.0F, 500.0F, 0.0F), 1.0F);
  EXPECT_NEAR(cut.x, GI_BRIGHTEST_RAY, 1.0e-3F);
  EXPECT_NEAR(cut.y, GI_BRIGHTEST_RAY / 10.0F, 1.0e-3F);  // its colour kept
}

// Light that bounces about a room of albedo 0.8: each round brings what the last one held
TEST(GiProbes, TheBouncesOfALightAddUpInAFewDozenRounds)
{
  Held probe;
  for(int i = 0; i < 40; i++)
    probe.round(1.0F + 0.8F * probe.mean);
  EXPECT_NEAR(probe.mean, 5.0F, 0.25F);
}

//-------------------------------------------------------------------------------------------------------

std::vector<GiSchedule::Window> windowsAt(vec3 eye)
{
  std::vector<GiSchedule::Window> w;
  for(int c = 0; c < GI_CASCADES; c++)
  {
    const float s = giSpacing(kSpacing, c);
    w.push_back({giFirst(eye.x, s, GI_NX), giFirst(eye.y, s, GI_NY), giFirst(eye.z, s, GI_NZ)});
  }
  return w;
}

TEST(GiSchedule, EveryProbeIsReachedAndNoneTwiceInAFrame)
{
  GiSchedule            schedule(GI_CASCADES, GI_NX, GI_NY, GI_NZ);
  std::vector<uint32_t> places;
  std::vector<int>      updates(size_t(GI_PROBES), 0);
  schedule.next(windowsAt(kEye), 1536, places);
  EXPECT_GE(places[0], uint32_t((GI_CASCADES - 1) * GI_CASCADE_PROBES));  // the widest first
  int frames = 0;
  for(; frames < 200; frames++)
  {
    EXPECT_EQ(places.size(), 1536u);
    EXPECT_EQ(std::set<uint32_t>(places.begin(), places.end()).size(), places.size());
    for(const uint32_t p : places)
    {
      ASSERT_LT(p, uint32_t(GI_PROBES));
      updates[p]++;
    }
    schedule.next(windowsAt(kEye), 1536, places);
  }
  EXPECT_EQ(schedule.waiting(), 0);
  EXPECT_GT(*std::min_element(updates.begin(), updates.end()), 2);
  EXPECT_GT(updates[0], updates[size_t(GI_PROBES) - 1]);  // the finest cascade's most often
}

TEST(GiSchedule, AMovedEyeRenewsOnlyTheProbesThatCameIn)
{
  GiSchedule            schedule(GI_CASCADES, GI_NX, GI_NY, GI_NZ);
  std::vector<uint32_t> places;
  while(schedule.waiting() > 0)
    schedule.next(windowsAt(kEye), 4096, places);
  schedule.next(windowsAt(kEye + vec3(kSpacing, 0.0F, 0.0F)), 0, places);  // one cell of the finest cascade
  EXPECT_EQ(schedule.waiting(), GI_NY * GI_NZ);
  schedule.next(windowsAt(kEye + vec3(kSpacing, 0.0F, 0.0F)), 1536, places);
  EXPECT_EQ(schedule.waiting(), 0);
  schedule.next(windowsAt(kEye + vec3(10000.0F)), 0, places);  // a teleport
  EXPECT_EQ(schedule.waiting(), GI_PROBES);
}

TEST(GiSchedule, ASmallBudgetStillGoesRound)
{
  GiSchedule            schedule(GI_CASCADES, GI_NX, GI_NY, GI_NZ);
  std::vector<uint32_t> places;
  for(const int budget : {0, 1, 3})
  {
    schedule.next(windowsAt(kEye), budget, places);
    EXPECT_EQ(int(places.size()), budget);
  }
}

}  // namespace
