// Dynamic strand hair (figure/physics/hair/dynamic.hpp): the spring toward the pose's shape, the lag and
// swing of a moved strand and its coming back to rest, the state carried, the strands' points following
// their spans.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <set>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <figure/dson/dforce.hpp>
#include <figure/figure.hpp>
#include <figure/io/timing.hpp>
#include <figure/morph/morph_set.hpp>
#include <figure/physics/cloth/cloth.hpp>
#include <figure/physics/cloth/surface.hpp>
#include <figure/physics/collide/distance_field.hpp>
#include <figure/physics/hair/dynamic.hpp>

namespace {

using fv::physics::P3;
using fv::physics::hair::Dynamic;
using fv::physics::hair::DynamicOptions;
using fv::physics::hair::StrandSet;

constexpr std::array<float, 3> kGravity{0, -980, 0};
constexpr float                kFrame = 1.f / 60.f;

// `count` strands hanging straight down from `root` (one a cm apart along z), a point every `step` cm
StrandSet hanging(P3 root, int count, int points, float step)
{
  StrandSet s;
  s.start = {0};
  for(int c = 0; c < count; c++)
  {
    for(int p = 0; p < points; p++)
    {
      s.verts.push_back(int32_t(s.posed.size() / 3));
      s.posed.insert(s.posed.end(), {root.x, root.y - float(p) * step, root.z + float(c)});
    }
    s.start.push_back(int32_t(s.verts.size()));
    s.strength.push_back(1.f);
    s.offset.push_back(0.2f);
    s.friction.push_back(0.4f);
    s.shapeRoot.push_back(0.f);
    s.shapeTip.push_back(0.f);
    s.collide.push_back(1);
  }
  return s;
}

// The targets of `d` from a cage, moved by `by`
std::vector<float> targetsOf(const Dynamic& d, const std::vector<float>& cage, P3 by = {})
{
  std::vector<float> out;
  for(const int32_t v : d.simulated())
    out.insert(out.end(), {cage[size_t(v) * 3] + by.x, cage[size_t(v) * 3 + 1] + by.y, cage[size_t(v) * 3 + 2] + by.z});
  return out;
}

P3 pointOf(const std::vector<float>& a, size_t i)
{
  return {a[i * 3], a[i * 3 + 1], a[i * 3 + 2]};
}

float strandLength(const std::vector<float>& points)
{
  float l = 0;
  for(size_t i = 1; i < points.size() / 3; i++)
    l += len(pointOf(points, i) - pointOf(points, i - 1));
  return l;
}

// A closed sphere about `centre`, faces out
fv::physics::cloth::Surface sphere(P3 centre, float radius, int rings, int segments)
{
  std::vector<float>    pos;
  std::vector<uint32_t> tris;
  const float           pi = 3.14159265f;
  for(int r = 0; r <= rings; r++)
    for(int s = 0; s < segments; s++)
    {
      const float polar = pi * float(r) / float(rings), around = 2 * pi * float(s) / float(segments);
      pos.insert(pos.end(), {centre.x + radius * std::sin(polar) * std::cos(around), centre.y + radius * std::cos(polar),
                             centre.z + radius * std::sin(polar) * std::sin(around)});
    }
  const auto at = [&](int r, int s) { return uint32_t(r * segments + (s % segments)); };
  for(int r = 0; r < rings; r++)
    for(int s = 0; s < segments; s++)
      tris.insert(tris.end(), {at(r, s), at(r, s + 1), at(r + 1, s), at(r, s + 1), at(r + 1, s + 1), at(r + 1, s)});
  return fv::physics::cloth::Surface::collider(pos, pos, tris, fv::physics::cloth::kBodyLayer, 0.2f, 0.4f);
}

}  // namespace

TEST(HairDynamic, theSpringHoldsTheRootAndLetsTheTipTrail)
{
  const float h = 1.f / 120.f;
  EXPECT_GT(fv::physics::hair::dynamicPull(0, 1, h), 0.95f);
  EXPECT_LT(fv::physics::hair::dynamicPull(1, 1, h), 0.01f);
  EXPECT_GT(fv::physics::hair::dynamicPull(1, 1, h), 0.f);
  for(float t = 0.1f; t <= 1.f; t += 0.1f)
    EXPECT_LT(fv::physics::hair::dynamicPull(t, 1, h), fv::physics::hair::dynamicPull(t - 0.1f, 1, h)) << t;
  // stiffer pulls further, none pulls not at all
  EXPECT_GT(fv::physics::hair::dynamicPull(0.8f, 2, h), fv::physics::hair::dynamicPull(0.8f, 1, h));
  EXPECT_EQ(fv::physics::hair::dynamicPull(0.5f, 0, h), 0.f);
}

TEST(HairDynamic, aStrandLeftAloneHangsCloseToItsShapeAndComesToRest)
{
  const StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  Dynamic         d(s, 3);
  ASSERT_GE(d.simulated().size(), 10u);
  const std::vector<float> styled = d.points();
  float              moved = 0;
  for(int f = 0; f < 60 * 4; f++)
    moved = d.step(kFrame, nullptr, kGravity, {});
  EXPECT_LT(moved, 0.01f);
  const std::vector<float> p   = d.points();
  const P3                 tip = pointOf(p, d.simulated().size() - 1);
  // its weight against the spring: a little below its tip's target, never off to the side
  EXPECT_NEAR(tip.x, 0, 0.05);
  EXPECT_LT(tip.y, 70.01f);
  EXPECT_GT(tip.y, 69.f);
  EXPECT_NEAR(strandLength(p), strandLength(styled), 0.3);
}

TEST(HairDynamic, aMovedStrandTrailsSwingsPastAndComesBack)
{
  const StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  Dynamic         d(s, 3);
  const size_t    tip    = d.simulated().size() - 1;
  const float     length = strandLength(d.points());
  for(int f = 0; f < 120; f++)
    d.step(kFrame, nullptr, kGravity, {});
  const float hung = pointOf(d.points(), tip).x;
  // the head moves 10 cm along x in a tenth of a second
  for(int f = 1; f <= 6; f++)
  {
    d.setTargets(targetsOf(d, s.posed, {10.f * float(f) / 6.f, 0, 0}));
    d.step(kFrame, nullptr, kGravity, {});
  }
  const std::vector<float> end = d.points();
  EXPECT_NEAR(pointOf(end, 0).x, 10, 1e-4);
  // the tip lags well behind the root
  EXPECT_LT(pointOf(end, tip).x - hung, 7.f);
  EXPECT_NEAR(strandLength(end), length, length * 0.02f);
  // then swings past where it hangs, and is back within a few seconds
  float furthest = 0;
  for(int f = 0; f < 60 * 4; f++)
  {
    d.step(kFrame, nullptr, kGravity, {});
    furthest = std::max(furthest, pointOf(d.points(), tip).x - hung);
    EXPECT_NEAR(strandLength(d.points()), length, length * 0.02f) << f;
  }
  EXPECT_GT(furthest, 10.5f);
  EXPECT_NEAR(pointOf(d.points(), tip).x - hung, 10, 0.5);
  EXPECT_LT(d.step(kFrame, nullptr, kGravity, {}), 0.02f);
}

TEST(HairDynamic, moreDampingSettlesSooner)
{
  const StrandSet s     = hanging({0, 100, 0}, 1, 31, 1);
  const auto      swing = [&](float damping) {
    Dynamic        d(s, 3);
    DynamicOptions o;
    o.damping = damping;
    const size_t tip = d.simulated().size() - 1;
    for(int f = 1; f <= 6; f++)
    {
      d.setTargets(targetsOf(d, s.posed, {10.f * float(f) / 6.f, 0, 0}));
      d.step(kFrame, nullptr, kGravity, o);
    }
    for(int f = 0; f < 60; f++)
      d.step(kFrame, nullptr, kGravity, o);
    return std::fabs(pointOf(d.points(), tip).x - 10.f);
  };
  EXPECT_LT(swing(0.3f), swing(0.03f));
}

TEST(HairDynamic, turnedDownItsShapeGivesWayToo)
{
  // a strand styled straight out sideways, its file's shape stiff: as tuned it holds out a good way; turned
  // down to a tenth, both the spring and the lean toward the style's bends give way and it droops (the lean
  // alone, unscaled, held it out as styled whatever the stiffness)
  StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  for(size_t p = 0; p < 31; p++)
  {
    s.posed[p * 3]     = float(p);
    s.posed[p * 3 + 1] = 100;
  }
  s.shapeRoot = {1.f};
  s.shapeTip  = {1.f};
  const auto tipAt = [&](float stiffness) {
    Dynamic        d(s, 3);
    DynamicOptions o;
    o.stiffness = stiffness;
    o.damping   = 0.1f;
    for(int f = 0; f < 60 * 4; f++)
      d.step(kFrame, nullptr, kGravity, o);
    return pointOf(d.points(), d.simulated().size() - 1).y;
  };
  const float tuned = tipAt(1), soft = tipAt(0.1f);
  EXPECT_GT(tuned, 90.f);
  EXPECT_LT(soft, tuned - 8.f);
  EXPECT_EQ(fv::physics::hair::shapePull(true, 0.05f, 0), std::min(1.f, fv::physics::hair::kRootShape * 0.05f));
  EXPECT_EQ(fv::physics::hair::shapePull(false, 0.2f, 0), 0.f);
  EXPECT_FLOAT_EQ(fv::physics::hair::shapePull(false, 0.2f, 0.5f), 0.1f);
}

TEST(HairDynamic, aStiffShapeAddsNoSpeedSoItStillComesToRest)
{
  StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  s.shapeRoot = {2.f};
  s.shapeTip  = {2.f};
  Dynamic d(s, 3);
  for(int f = 1; f <= 6; f++)
  {
    d.setTargets(targetsOf(d, s.posed, {10.f * float(f) / 6.f, 0, 0}));
    d.step(kFrame, nullptr, kGravity, {});
  }
  float moved = 1;
  for(int f = 0; f < 60 * 5; f++)
    moved = d.step(kFrame, nullptr, kGravity, {});
  EXPECT_LT(moved, 0.02f);
}

TEST(HairDynamic, theStateIsCarriedToTheSameStrands)
{
  const StrandSet s = hanging({0, 100, 0}, 3, 31, 1);
  Dynamic         d(s, 3);
  for(int f = 1; f <= 6; f++)
  {
    d.setTargets(targetsOf(d, s.posed, {10.f * float(f) / 6.f, 0, 0}));
    d.step(kFrame, nullptr, kGravity, {});
  }
  // a new version of the same strands (a dial moved them a little): it goes on from where they were
  StrandSet reshaped = s;
  for(size_t v = 0; v < reshaped.posed.size() / 3; v++)
    reshaped.posed[v * 3] += 10.f;
  const Dynamic carried(reshaped, 3, &d);
  EXPECT_TRUE(carried.sameStrands(d));
  EXPECT_EQ(carried.points(), d.points());
  // and other strands start on their targets
  const StrandSet other = hanging({0, 100, 0}, 2, 31, 1);
  const Dynamic   fresh(other, 3, &d);
  EXPECT_FALSE(fresh.sameStrands(d));
  EXPECT_EQ(fresh.points(), targetsOf(fresh, other.posed));
}

TEST(HairDynamic, aFigureMovedInTheWorldLeavesItsHairBehindAMoment)
{
  const StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  Dynamic         d(s, 3);
  const size_t    tip = d.simulated().size() - 1;
  // the figure moved 5 cm along -x in the world: in its own space, what stood still is 5 cm along +x
  fv::Mat4 m;
  m.e[12] = 5;
  const std::vector<float> before = d.points();
  d.carry(m);
  const std::vector<float> after = d.points();
  EXPECT_NEAR(pointOf(after, tip).x, pointOf(before, tip).x + 5, 1e-4);
  // the targets didn't move in its space: the root is back on its target at once, the tip follows
  d.step(kFrame, nullptr, kGravity, {});
  EXPECT_NEAR(pointOf(d.points(), 0).x, 0, 1e-4);
  EXPECT_GT(pointOf(d.points(), tip).x, 2.f);
  for(int f = 0; f < 60 * 4; f++)
    d.step(kFrame, nullptr, kGravity, {});
  EXPECT_NEAR(pointOf(d.points(), tip).x, 0, 0.5);
}

TEST(HairDynamic, aRootThatJumpsPutsItsStrandOnItsTargets)
{
  const StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  Dynamic         d(s, 3);
  const auto      away = targetsOf(d, s.posed, {100, 0, 0});
  d.setTargets(away);
  d.step(kFrame, nullptr, kGravity, {});
  EXPECT_EQ(d.points(), away);
}

TEST(HairDynamic, aStrandSwungIntoAColliderStaysOutOfIt)
{
  // a strand hanging past a ball, then its root moved so its tip swings into the ball
  const float radius = 8;
  const P3    centre{-12, 80, 0};
  const auto  ball = sphere(centre, radius, 48, 48);
  StrandSet   s    = hanging({0, 100, 0}, 1, 31, 1);
  s.offset         = {0.5f};
  const fv::physics::DistanceField field({ball}, 0.5f, {-40, 50, -20}, {40, 110, 20});
  Dynamic                          d(s, 1);
  for(int f = 1; f <= 30; f++)
  {
    d.setTargets(targetsOf(d, s.posed, {-15.f * float(std::min(f, 10)) / 10.f, 0, 0}));
    d.step(kFrame, &field, kGravity, {});
    const std::vector<float> p = d.points();
    for(size_t i = 1; i < p.size() / 3; i++)
      // its offset off the ball, give or take the field's cells: never more than a few millimetres in
      EXPECT_GT(len(pointOf(p, i) - centre), radius - 0.25f) << f << " " << i;
  }
}

TEST(HairDynamic, itClingsToWhatItHangsOverEvenAgainstItsShape)
{
  // a strand styled straight out over a ball's top a few centimetres up (hair spanning from the head over
  // a shoulder), its spring as tuned: alone it holds its style there; clinging, the style itself is let
  // down onto the ball, and the strand with it
  const float radius = 30;
  const P3    centre{0, 60, 0};
  StrandSet   s = hanging({-15, 95, 0}, 1, 31, 1);
  for(size_t p = 0; p < 31; p++)
  {
    s.posed[p * 3]     = -15.f + float(p);
    s.posed[p * 3 + 1] = 95;
  }
  s.offset = {0.5f};
  const fv::physics::DistanceField field({sphere(centre, radius, 64, 64)}, 0.5f, {-50, 20, -40}, {50, 110, 40});
  const auto gapAt = [&](float cling, float damping = 0.1f) {
    Dynamic        d(s, 3);
    DynamicOptions o;
    o.damping   = damping;
    o.cling     = cling;
    float moved = 0;
    for(int f = 0; f < 60 * 6; f++)
      moved = d.step(kFrame, &field, kGravity, o);
    // and lies still there, even undamped
    EXPECT_LT(moved, 0.05f) << cling << " " << damping;
    // how far off the ball its point over the ball's top is
    const std::vector<float> p = d.points();
    float                    best = 1e9f, gap = 0;
    for(size_t i = 0; i < p.size() / 3; i++)
      if(const float dx = std::fabs(pointOf(p, i).x - centre.x); dx < best)
      {
        best = dx;
        gap  = len(pointOf(p, i) - centre) - radius;
      }
    return gap;
  };
  const float alone = gapAt(0), clinging = gapAt(1), some = gapAt(0.5f), undamped = gapAt(0.5f, 0);
  EXPECT_GT(alone, 3.5f);
  EXPECT_LT(clinging, 1.5f);
  EXPECT_GT(clinging, 0.25f);
  EXPECT_LT(some, alone - 1.f);
  EXPECT_LT(undamped, alone - 1.f);
  // only onto what faces up: a wall or a cheek holds nothing, nor does what is past the reach
  EXPECT_EQ(fv::physics::hair::clingMove(3, 0, 1), 0.f);
  EXPECT_EQ(fv::physics::hair::clingAim(3, 0, 1), 0.f);
  EXPECT_EQ(fv::physics::hair::clingMove(3, -0.9f, 1), 0.f);
  EXPECT_EQ(fv::physics::hair::clingAim(fv::physics::hair::kClingAimReach + 1, 1, 1), 0.f);
  EXPECT_EQ(fv::physics::hair::clingAim(3, 1, 0), 0.f);
  EXPECT_GT(fv::physics::hair::clingMove(3, 0.8f, 1), 0.f);
  EXPECT_GT(fv::physics::hair::clingAim(3, 0.8f, 1), 2.f);
}

TEST(HairDynamic, theStrandsFollowTheirSpansAndKeepTheirWaves)
{
  StrandSet s = hanging({0, 100, 0}, 2, 61, 0.5f);
  for(size_t v = 0; v < s.posed.size() / 3; v++)
    s.posed[v * 3 + 2] += 0.3f * std::sin(float(v) * 0.7f);
  s.strength = {1.f, 0.f};
  Dynamic d(s, 3);
  // on its targets: every point where the shape has it
  std::vector<float> out(s.posed.size(), -1.f);
  d.follow(d.points(), s.posed, out);
  for(size_t i = 0; i < out.size(); i++)
    EXPECT_NEAR(out[i], s.posed[i], 1e-4) << i;
  // moved 5 cm along x: every point of the first strand with it, its waves too; the second has no
  // strength and stays
  std::vector<float> moved = d.points();
  for(size_t p = 0; p < moved.size() / 3; p++)
    moved[p * 3] += 5;
  d.follow(moved, s.posed, out);
  for(int v = 0; v < 61; v++)
  {
    EXPECT_NEAR(out[size_t(v) * 3], s.posed[size_t(v) * 3] + 5, 1e-4) << v;
    EXPECT_NEAR(out[size_t(v) * 3 + 2], s.posed[size_t(v) * 3 + 2], 1e-4) << v;
  }
  for(size_t i = 61 * 3; i < out.size(); i++)
    EXPECT_NEAR(out[i], s.posed[i], 1e-4) << i;
}

namespace {

// A figure's scene with a styled strand hair on it (its Gravity off), hanging from y = 30 with no body:
// only dynamic hair moves it
struct HairScene
{
  fv::SceneGraph scene;
  int            rootNode = -1, hairNode = -1;
  StrandSet      strands;

  HairScene()
  {
    rootNode = scene.add(fv::Node{});
    strands  = hanging({0, 30, 0}, 2, 21, 1);
    fv::mesh::MeshInput in;
    in.positions = strands.posed;
    fv::mesh::Lines lines;
    lines.start    = strands.start;
    lines.verts    = strands.verts;
    lines.material = {0, 0};
    in.lines       = std::move(lines);
    fv::Mesh hair;
    hair.geo              = std::make_shared<fv::mesh::BuiltMesh>(fv::mesh::build(in));
    hair.materialGroups   = {"Default"};
    hair.materials        = {0};
    auto data             = std::make_shared<fv::dson::DforceData>();
    data->strandStart     = strands.start;
    data->strandVerts     = strands.verts;
    data->strandStrength  = strands.strength;
    data->strandOffset    = strands.offset;
    data->strandFriction  = strands.friction;
    data->strandShapeRoot = strands.shapeRoot;
    data->strandShapeTip  = strands.shapeTip;
    data->strandCollide   = strands.collide;
    data->strandsOn       = false;
    data->strandStyled    = true;
    hair.dforce           = data;
    scene.meshes.push_back(std::move(hair));
    scene.materials.push_back({});
    fv::Node n;
    n.kind   = fv::NodeKind::eMesh;
    n.mesh   = 0;
    hairNode = scene.add(n, rootNode);
  }
};

// A dForce garment under the hair: a sheet of 4 x 4 vertices 2 cm apart at y = 5, at the file's usual
// settings, which a settle would drape. Its mesh's index.
int addGarment(HairScene& h)
{
  fv::mesh::MeshInput in;
  const int           side = 4;
  for(int z = 0; z < side; z++)
    for(int x = 0; x < side; x++)
      in.positions.insert(in.positions.end(), {float(x) * 2.f - 3.f, 5.f, float(z) * 2.f - 3.f});
  in.polyStart = {0};
  for(int z = 0; z + 1 < side; z++)
    for(int x = 0; x + 1 < side; x++)
    {
      const int a = z * side + x;
      in.polyVerts.insert(in.polyVerts.end(), {a, a + 1, a + side + 1, a + side});
      in.polyStart.push_back(int32_t(in.polyVerts.size()));
      in.polyMaterial.push_back(0);
    }
  fv::Mesh m;
  m.geo            = std::make_shared<fv::mesh::BuiltMesh>(fv::mesh::build(in));
  m.materialGroups = {"Default"};
  m.materials      = {0};
  auto         d   = std::make_shared<fv::dson::DforceData>();
  const size_t n   = size_t(side * side);
  d->strength.assign(n, 1.f);
  d->stretch.assign(n, 1.f);
  d->shear.assign(n, 0.5f);
  d->bend.assign(n, 0.5f);
  d->buckling.assign(n, 0.f);
  d->bucklingRatio.assign(n, 0.f);
  d->density.assign(n, 180.f);
  d->contraction.assign(n, 1.f);
  d->damping.assign(n, 0.1f);
  d->friction.assign(n, 0.4f);
  d->offset.assign(n, 0.2f);
  d->layer.assign(n, 0);
  d->selfCollide.assign(n, 0);
  d->surfaceVisible.assign(n, 1);
  d->surfaceCollide.assign(n, 1);
  d->polyStart = in.polyStart;
  d->polyVerts = in.polyVerts;
  m.dforce     = d;
  h.scene.meshes.push_back(std::move(m));
  fv::Node node;
  node.kind = fv::NodeKind::eMesh;
  node.mesh = int(h.scene.meshes.size()) - 1;
  h.scene.add(node, h.rootNode);
  return node.mesh;
}

// Frames of 1/60 s on the cloth's clock, each until its step has landed
struct Frames
{
  fv::physics::Cloth&                   cloth;
  std::chrono::steady_clock::time_point at = std::chrono::steady_clock::now();
  int                                   landed = 0;

  explicit Frames(fv::physics::Cloth& c)
      : cloth(c)
  {
    cloth.clock = [this] { return at; };
  }
  // one frame; true when it wrote a drape
  bool frame()
  {
    at += std::chrono::microseconds(16667);
    // in real time, at most two seconds for a step on a busy machine
    const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while(std::chrono::steady_clock::now() < giveUp)
    {
      if(cloth.pump())
      {
        landed++;
        return true;
      }
      if(!cloth.hairAwake())
        return false;
      std::this_thread::yield();
    }
    return false;
  }
};

}  // namespace

TEST(HairDynamic, onAFigureTheHairTrailsAMoveAndComesBackToItsStyleThenRests)
{
  HairScene            h;
  fv::morph::MorphSet  morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth   d(h.scene, morphs, -1, h.rootNode);
  EXPECT_TRUE(d.hasStrandHair());
  // a styled hair with its Gravity off: nothing for the cloth, something for dynamic hair, and dForce off
  // as the host has it
  d.setEnabled(false);
  EXPECT_FALSE(d.active());
  d.setHairDynamic(true);
  EXPECT_FALSE(d.active());
  EXPECT_FALSE(d.enabled());
  Frames f(d);
  for(int i = 0; i < 30; i++)
    f.frame();
  ASSERT_GT(f.landed, 0);
  ASSERT_TRUE(d.hairAwake());
  const auto tipOf = [&] {
    const auto cage = morphs.morphedCage(0);
    return pointOf(cage, 20);
  };
  // hanging as styled, give or take its weight against the spring
  EXPECT_NEAR(tipOf().x, 0, 0.05);
  EXPECT_NEAR(tipOf().y, 10, 0.5);
  // the hair's node (as a bone would) moved 10 cm along x in a tenth of a second: its tip trails, in
  // the hair's own space behind it
  for(int i = 1; i <= 6; i++)
  {
    h.scene.nodes[size_t(h.hairNode)].position.x = 10.0 * i / 6;
    f.frame();
  }
  EXPECT_LT(tipOf().x, -3.f);
  // and is back within a few seconds, then rests
  for(int i = 0; i < 60 * 6 && d.hairAwake(); i++)
    f.frame();
  EXPECT_NEAR(tipOf().x, 0, 0.5);
  EXPECT_FALSE(d.hairAwake());
  // a new move wakes it, from where it rested
  h.scene.nodes[size_t(h.hairNode)].position.x = 0;
  f.frame();
  EXPECT_TRUE(d.hairAwake());
}

TEST(HairDynamic, onAFigureMovedInTheWorldTheHairStaysBehindAMoment)
{
  HairScene h;
  // as the host has it: the figure's root scaled to metres, its entity placed in metres
  h.scene.nodes[size_t(h.rootNode)].scale = {0.01, 0.01, 0.01};
  fv::morph::MorphSet morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth  d(h.scene, morphs, -1, h.rootNode);
  d.setHairDynamic(true);
  Frames f(d);
  for(int i = 0; i < 10; i++)
    f.frame();
  EXPECT_NEAR(pointOf(morphs.morphedCage(0), 20).x, 0, 0.05);
  // the figure's entity placed 10 cm along +x, as a gizmo drag does, in metres as the host draws
  for(int i = 1; i <= 6; i++)
  {
    fv::Mat4 placed;
    placed.e[12] = 0.1 * i / 6;
    d.setPlacement(placed);
    f.frame();
  }
  EXPECT_LT(pointOf(morphs.morphedCage(0), 20).x, -3.f);
  // then comes along
  for(int i = 0; i < 60 * 4; i++)
    f.frame();
  EXPECT_NEAR(pointOf(morphs.morphedCage(0), 20).x, 0, 0.5);
}

TEST(HairDynamic, turnedOffTheHairGoesBackToItsStyle)
{
  HairScene           h;
  fv::morph::MorphSet morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth  d(h.scene, morphs, -1, h.rootNode);
  d.setHairDynamic(true);
  Frames f(d);
  for(int i = 1; i <= 6; i++)
  {
    h.scene.nodes[size_t(h.hairNode)].position.x = 10.0 * i / 6;
    f.frame();
  }
  ASSERT_LT(pointOf(morphs.morphedCage(0), 20).x, -1.f);
  d.setHairDynamic(false);
  EXPECT_FALSE(d.hairAwake());
  EXPECT_FALSE(d.active());
  const auto cage = morphs.morphedCage(0);
  for(size_t i = 0; i < cage.size(); i++)
    EXPECT_NEAR(cage[i], h.strands.posed[i], 1e-4) << i;
}

TEST(HairDynamic, itsStiffnessAndDampingAreHeldWithinTheirRanges)
{
  HairScene           h;
  fv::morph::MorphSet morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth  d(h.scene, morphs, -1, h.rootNode);
  d.setHairMotion(9, -1);
  EXPECT_EQ(d.hairStiffness(), fv::physics::Cloth::kMostHairStiffness);
  EXPECT_EQ(d.hairDamping(), 0.f);
  d.setHairMotion(0.5f, 0.2f);
  EXPECT_EQ(d.hairStiffness(), 0.5f);
  EXPECT_EQ(d.hairDamping(), 0.2f);
}

// On a real figure and hair (DAZ_LIBRARY set; HAIR_FIGURE and HAIR_ITEM name them, Leyla 9 in Lena Festival
// Curls and Braid by default): how many strands and points, and what a frame of dynamic hair costs, the
// figure swaying in the world as a gizmo drag sways it. A measurement, printed; it fails only when nothing moves.
TEST(HairDynamicOnAFigure, ARealHairsFrameCost)
{
  const char* lib = std::getenv("DAZ_LIBRARY");
  if(!lib || !*lib)
    GTEST_SKIP() << "DAZ_LIBRARY not set";
  const std::string rel  = std::getenv("HAIR_FIGURE") ? std::getenv("HAIR_FIGURE") : "People/Genesis 9/Characters/Leyla 9.duf";
  const std::string item = std::getenv("HAIR_ITEM") ? std::getenv("HAIR_ITEM")
                                                    : "People/Genesis 9/Hair/Daz Originals/Lena Festival Long Curls Hair/Lena Festival Curls and Braid.duf";
  auto store = std::make_shared<fv::dson::Store>(std::make_shared<fv::dson::Library>(std::vector<std::filesystem::path>{std::filesystem::path(lib)}));
  auto fig   = fv::Figure::load(store, rel, {});
  ASSERT_TRUE(fig) << rel;
  fig->settle();
  fig->commitWear(fig->prepareWear(item, 1), item);
  fig->settle();
  fig->pump();
  const int body = fig->loaded.morphs.meshes[size_t(fig->loaded.morphs.mainMeshes[0])].mesh;
  // the hair's cage is what the GPU draws from, as in the app
  std::set<int> strandMeshes;
  size_t        strands = 0, points = 0;
  for(size_t m = 0; m < fig->loaded.scene.meshes.size(); m++)
    if(const auto& d = fig->loaded.scene.meshes[m].dforce; d && d->hasStrands())
    {
      strandMeshes.insert(int(m));
      strands += d->strandStart.size() - 1;
      points += d->strandVerts.size();
    }
  ASSERT_FALSE(strandMeshes.empty()) << item << " has no dForce strands";
  fig->morphs->cageOnly = [&](int m) { return strandMeshes.count(m) > 0; };
  fv::physics::Cloth d(fig->loaded.scene, *fig->morphs, body, fig->loaded.root);
  ASSERT_TRUE(d.hasStrandHair());
  // HAIR_GPU=1: as the app runs it, its steps asked of the GPU; what this side does a frame is measured
  const char* onGpu = std::getenv("HAIR_GPU");
  d.hairOnGpu       = onGpu && *onGpu && std::atoi(onGpu) != 0;
  d.setHairDynamic(true);
  // what it simulates of them, as dynamic hair picks it
  size_t simulatedStrands = 0, simulatedPoints = 0;
  if(const auto prepared = d.prepared())
    for(const auto& [mesh, set] : prepared->hairs)
    {
      const Dynamic sim(set, fv::physics::hair::StrandOptions{}.spacing);
      simulatedStrands += sim.simulatedStrands();
      simulatedPoints += sim.simulated().size();
    }

  std::vector<std::string> lines;
  std::mutex               linesLock;
  fv::timing::setSink([&](const std::string& l) {
    std::lock_guard lock(linesLock);
    lines.push_back(l);
  });
  // the process's CPU time, all threads, ms
  const auto cpuMs = [] {
#ifdef _WIN32
    FILETIME created, exited, kernel, user;
    GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
    const auto ms = [](FILETIME t) { return double((uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime) / 1e4; };
    return ms(kernel) + ms(user);
#else
    return 0.0;
#endif
  };
  Frames                f(d);
  double                pumpMs = 0, mostPumpMs = 0, cpuAtSway = 0;
  int                   frames = 0;
  const auto            start  = std::chrono::steady_clock::now();
  // a second to build it, then four of a sway of 20 cm either way, a second a swing
  for(int i = 0; i < 60 * 5; i++)
  {
    fv::Mat4 placed;
    // the figure root in centimetres here, as loaded (the host scales it to metres)
    placed.e[12] = i < 60 ? 0.0 : 20.0 * std::sin(float(i - 60) / 60.f * 3.14159265f);
    d.setPlacement(placed);
    if(i == 60)
      cpuAtSway = cpuMs();
    // HAIR_DENSITY: its strands drawn at that share, made again as the host makes them (keepHairDensity)
    if(const char* density = std::getenv("HAIR_DENSITY"); i == 30 && density && *density)
      for(const fv::WornItem& w : fig->items)
      {
        fv::WearQuality q = fv::qualityOf(fig->loaded.scene, w.meshes);
        q.strandKeep      = float(std::atof(density));
        if(auto remade = fig->remakeInputs(w.id, q))
        {
          fv::Figure::buildRemade(*remade);
          std::printf("[hair] %s made again at %.2f of its strands: %s\n", w.label.c_str(), q.strandKeep, fig->commitRemade(*remade, 1) ? "in" : "refused");
        }
      }
    const auto t0 = std::chrono::steady_clock::now();
    if(d.hairOnGpu)
    {
      // a frame's pump: the step asked of the GPU (nothing lands here)
      f.at += std::chrono::microseconds(16667);
      d.pump();
      if(!d.gpuHairs().empty())
        f.landed++;
    }
    else
      f.frame();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if(i >= 60)
    {
      pumpMs += ms;
      mostPumpMs = std::max(mostPumpMs, ms);
      frames++;
    }
  }
  const double cpu  = cpuMs() - cpuAtSway;
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  for(const std::string& l : fv::timing::takeSummary())
    lines.push_back(l);
  fv::timing::setSink({});
  std::printf("[hair] %s on %s: %zu strands, %zu cage points, %zu strands and %zu points simulated; %d frames landed in %.1f s\n", item.c_str(), rel.c_str(), strands, points, simulatedStrands, simulatedPoints, f.landed, wall);
  std::printf("[hair] a frame, waiting for its step and writing its drape: %.2f ms mean, %.2f ms most; %.1f ms of CPU a frame, all threads\n",
              pumpMs / std::max(1, frames), mostPumpMs, cpu / std::max(1, frames));
  for(const std::string& l : lines)
    if(l.find("dynamic hair") != std::string::npos)
      std::printf("%s\n", l.c_str());
  EXPECT_GT(f.landed, 100);
  // and once the sway stops, it comes to rest
  fv::Mat4 still;
  d.setPlacement(still);
  int restsAfter = -1;
  for(int i = 0; i < 60 * 10 && restsAfter < 0; i++)
  {
    if(d.hairOnGpu)
    {
      f.at += std::chrono::microseconds(16667);
      d.pump();
    }
    else
      f.frame();
    if(!d.hairAwake())
      restsAfter = i;
  }
  std::printf("[hair] at rest %.2f s after the sway stopped\n", restsAfter < 0 ? -1.0 : restsAfter / 60.0);
  // the step alone on the same hair and colliders, standing: how far it still moves, a second at a time
  if(const auto prepared = d.prepared())
  {
    float longest = 0, offset = 0;
    P3    lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    for(const auto& [mesh, set] : prepared->hairs)
      for(size_t i = 0; i + 1 < set.start.size(); i++)
      {
        float length = 0;
        for(int k = set.start[i] + 1; k < set.start[i + 1]; k++)
          length += len(fv::physics::pointAt(set.posed, set.verts[size_t(k)]) - fv::physics::pointAt(set.posed, set.verts[size_t(k - 1)]));
        longest       = std::max(longest, length);
        offset        = std::max(offset, set.offset[i] + fv::physics::hair::collisionLift(set, i));
        const P3 root = fv::physics::pointAt(set.posed, set.verts[size_t(set.start[i])]);
        lo            = {std::min(lo.x, root.x), std::min(lo.y, root.y), std::min(lo.z, root.z)};
        hi            = {std::max(hi.x, root.x), std::max(hi.y, root.y), std::max(hi.z, root.z)};
      }
    const fv::physics::DistanceField field(prepared->bodies, offset, lo - P3{longest, longest, longest}, hi + P3{longest, longest, longest});
    for(const auto& [mesh, set] : prepared->hairs)
    {
      Dynamic sim(set, fv::physics::hair::StrandOptions{}.spacing);
      std::printf("[hair] mesh %d standing, the furthest a point moves a frame and the strands moving of %zu, each second:", mesh, sim.simulatedStrands());
      for(int second = 0; second < 5; second++)
      {
        float most = 0;
        for(int k = 0; k < 60; k++)
          most = sim.step(kFrame, &field, kGravity, {});
        std::printf(" %.3f cm %zu,", most, sim.moving());
      }
      std::printf("\n");
    }
  }
}

TEST(HairDynamic, onItsOwnItLeavesTheClothOffAndTheGarmentsStill)
{
  HairScene           h;
  const int           garment = addGarment(h);
  fv::morph::MorphSet morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth  d(h.scene, morphs, -1, h.rootNode);
  // a garment to drape, but dForce off (as the host has it): only the hair's switch goes on
  d.setEnabled(false);
  ASSERT_TRUE(d.active());
  const std::vector<float> sheet = morphs.morphedCage(garment);
  d.setHairDynamic(true);
  EXPECT_FALSE(d.enabled());
  Frames f(d);
  for(int i = 1; i <= 30; i++)
  {
    h.scene.nodes[size_t(h.hairNode)].position.x = 10.0 * std::min(i, 6) / 6;
    f.frame();
    EXPECT_FALSE(d.busy()) << i;
  }
  // the hair moved, trailing its node
  EXPECT_GT(f.landed, 20);
  EXPECT_LT(pointOf(morphs.morphedCage(0), 20).x, -0.5f);
  // the cloth never settled: no drape of the garment, and it stands as it was
  EXPECT_FALSE(d.enabled());
  EXPECT_FALSE(morphs.has(fv::physics::clothChannel(garment)));
  EXPECT_EQ(morphs.morphedCage(garment), sheet);
}

TEST(HairDynamic, theHairGoesOnThroughTheClothsSwitchAndItsResimulate)
{
  // two of the same figure, swung alike; one has its cloth turned on, off and resimulated mid-swing
  struct One
  {
    HairScene           h;
    fv::morph::MorphSet morphs{[this](int m) { return h.scene.meshes[size_t(m)].geo.get(); }};
    fv::physics::Cloth  d{h.scene, morphs, -1, h.rootNode};
    Frames              f{d};
    One()
    {
      addGarment(h);
      d.setEnabled(false);
      d.setHairDynamic(true);
    }
    float tip() const { return pointOf(morphs.morphedCage(0), 20).x; }
    void  frame(int i)
    {
      h.scene.nodes[size_t(h.hairNode)].position.x = 10.0 * std::min(i, 6) / 6;
      f.frame();
    }
  };
  One toggled, alone;
  for(int i = 1; i <= 8; i++)
  {
    toggled.frame(i);
    alone.frame(i);
  }
  ASSERT_LT(toggled.tip(), -1.f);
  // the hair swings on as if nothing had happened to the cloth
  for(int i = 9; i <= 60 * 5; i++)
  {
    if(i == 10)
      toggled.d.setEnabled(true);
    if(i == 14)
      toggled.d.setEnabled(false);
    if(i == 18)
      toggled.d.resimulate();
    if(i == 24)
      toggled.d.setEnabled(false);
    toggled.frame(i);
    alone.frame(i);
    ASSERT_NEAR(toggled.tip(), alone.tip(), 1e-3) << i;
    ASSERT_EQ(toggled.d.hairAwake(), alone.d.hairAwake()) << i;
  }
  EXPECT_FALSE(toggled.d.hairAwake());
  EXPECT_NEAR(toggled.tip(), 0, 0.5);
}

TEST(HairDynamic, asManyStrandsAreSimulatedAsAskedAndTheRestFollowThem)
{
  const StrandSet s = hanging({0, 100, 0}, 100, 31, 1);
  const Dynamic   all(s, 3);
  EXPECT_EQ(all.simulatedStrands(), 100u);
  Dynamic few(s, 3, nullptr, 10);
  EXPECT_EQ(few.simulatedStrands(), 10u);
  // every simulated point moved 5 cm along x: every strand point with them
  std::vector<float> moved = few.points();
  for(size_t p = 0; p < moved.size() / 3; p++)
    moved[p * 3] += 5;
  std::vector<float> out(s.posed.size(), 0.f);
  few.follow(moved, s.posed, out);
  for(size_t v = 0; v < s.posed.size() / 3; v++)
    ASSERT_NEAR(out[v * 3], s.posed[v * 3] + 5, 1e-3) << v;
}

TEST(HairDynamic, aStrandBetweenTwoSimulatedOnesMovesBetweenThem)
{
  // three strands a centimetre apart; the outer two simulated, the middle one between them
  const StrandSet s = hanging({0, 100, 0}, 3, 31, 1);
  Dynamic         d(s, 3, nullptr, 2);
  ASSERT_EQ(d.simulatedStrands(), 2u);
  // the first strand's points moved 4 cm along x, the last's not at all
  std::vector<float> moved = d.points();
  const size_t       half  = moved.size() / 6;
  for(size_t p = 0; p < half; p++)
    moved[p * 3] += 4;
  std::vector<float> out(s.posed.size(), 0.f);
  d.follow(moved, s.posed, out);
  for(int k = 0; k < 31; k++)
  {
    const size_t v = size_t(31 + k);
    EXPECT_NEAR(out[v * 3], s.posed[v * 3] + 2, 0.05) << k;
  }
}

TEST(HairDynamic, itsSimulatedStrandsAreHeldWithinTheirRange)
{
  HairScene           h;
  fv::morph::MorphSet morphs([&](int m) { return h.scene.meshes[size_t(m)].geo.get(); });
  fv::physics::Cloth  d(h.scene, morphs, -1, h.rootNode);
  EXPECT_EQ(d.hairStrands(), fv::physics::hair::kMostSimulated);
  d.setHairStrands(10);
  EXPECT_EQ(d.hairStrands(), fv::physics::hair::kFewestSimulated);
  d.setHairStrands(1u << 20);
  EXPECT_EQ(d.hairStrands(), fv::physics::hair::kMostSimulatedAsked);
}

// ---- the GPU's step (shaders/hair_sim.h.slang) as C++, against the CPU's (hair::Dynamic)

#include "../../shaders/hair_sim.h.slang"

namespace {

// A hair on the GPU's tables, run a pass at a time over every thread as a dispatch would
struct GpuHair
{
  std::vector<shaderio::HairStrand> strands;
  std::vector<shaderio::HairPoint>  points;
  std::vector<glm::vec4>            x, prev, last, target, was, drawn;
  std::vector<glm::uvec2>           cageMap;
  std::vector<float>                cageAlong;
  std::vector<glm::uvec4>           cageLead;
  std::vector<glm::vec4>            cageShare;
  std::vector<glm::vec3>            posed, out;
  shaderio::HairBuffers             b{};

  GpuHair(const fv::physics::hair::GpuTables& t, const std::vector<float>& cage)
  {
    for(const auto& s : t.strands)
    {
      shaderio::HairStrand o{};
      o.span    = {s.first, s.count, s.collide, 0u};
      o.leads   = {s.leads[0], s.leads[1], s.leads[2], 0};
      o.weights = {s.weights[0], s.weights[1], s.weights[2], s.strength};
      o.contact = {s.offset, s.lift, s.friction, s.shapeRoot};
      o.shape   = {s.shapeTip, 0.f, 0.f, 0.f};
      strands.push_back(o);
    }
    for(const auto& p : t.points)
      points.push_back({glm::uvec4(p.vertex, p.at, p.strand, 0u), glm::vec4(p.along, p.length, 0.f, 0.f)});
    for(size_t v = 0; v < t.cageStrand.size(); v++)
    {
      cageMap.push_back({t.cageStrand[v], t.cageAt[v]});
      cageLead.push_back({t.cageLead[v][0], t.cageLead[v][1], t.cageLead[v][2], t.cageLead[v][3]});
      cageShare.push_back({t.cageShare[v][0], t.cageShare[v][1], t.cageShare[v][2], t.cageShare[v][3]});
    }
    cageAlong = t.cageAlong;
    x.assign(points.size(), glm::vec4(0.f));
    prev = last = target = was = drawn = x;
    out.assign(cageMap.size(), glm::vec3(0.f));
    setCage(cage);
    b.strands   = strands.data();
    b.points    = points.data();
    b.x         = x.data();
    b.prev      = prev.data();
    b.last      = last.data();
    b.target    = target.data();
    b.was       = was.data();
    b.drawn     = drawn.data();
    b.cageMap   = cageMap.data();
    b.cageAlong = cageAlong.data();
    b.cageLead  = cageLead.data();
    b.cageShare = cageShare.data();
    b.unused    = nullptr;
    b.posed     = posed.data();
    b.out       = out.data();
    b.field     = nullptr;
    b.counts    = {uint32_t(strands.size()), uint32_t(points.size()), uint32_t(cageMap.size()), 0u};
  }
  void setCage(const std::vector<float>& cage)
  {
    posed.resize(cage.size() / 3);
    for(size_t v = 0; v < posed.size(); v++)
      posed[v] = {cage[v * 3], cage[v * 3 + 1], cage[v * 3 + 2]};
  }
  // a frame of `steps` small steps of `h`, the drawn points at `share` past the last
  void frame(uint32_t steps, float h, bool start, float share = 1.f, const DynamicOptions& o = {})
  {
    shaderio::HairFrame f{};
    f.carry0  = {1, 0, 0, 0};
    f.carry1  = {0, 1, 0, 0};
    f.carry2  = {0, 0, 1, 0};
    f.gravity = {kGravity[0] * h * h, kGravity[1] * h * h, kGravity[2] * h * h, h};
    f.motion  = {std::pow(1.f - o.damping, h * 60.f), shaderio::kHairMostSpeed * h, o.stiffness, float(steps)};
    f.fieldOrigin = {0, 0, 0, 1};
    f.fieldSize   = {0u, 0u, 0u, 0u};
    f.fieldFrom0  = {1, 0, 0, 0};
    f.fieldFrom1  = {0, 1, 0, 0};
    f.fieldFrom2  = {0, 0, 1, 0};
    f.frame       = {share, start ? 1.f : 0.f, o.cling, 0.f};
    b.step        = f;
    for(uint32_t i = 0; i < b.counts.y; i++)
      shaderio::hairPreparePoint(&b, i);
    for(uint32_t s = 0; s < b.counts.x; s++)
      shaderio::hairStepStrand(&b, s);
    for(uint32_t i = 0; i < b.counts.y; i++)
      shaderio::hairDrawPoint(&b, i);
    for(uint32_t v = 0; v < b.counts.z; v++)
      out[v] = shaderio::hairFollowVertex(&b, v);
  }
};

}  // namespace

TEST(HairDynamicOnTheGpu, theLiftOffAColliderIsTheRootsAloneOnBothSides)
{
  // the volume's lift stands the roots off and is gone by kLiftReach: the rest of the strand keeps the
  // file's offset alone (long hair lies on the shoulders, not on a shell over them), the same on the GPU
  const float offset = 1.f, lift = 3.f;
  EXPECT_FLOAT_EQ(fv::physics::hair::collisionGap(offset, lift, 0.f), offset + lift);
  EXPECT_FLOAT_EQ(fv::physics::hair::collisionGap(offset, lift, fv::physics::hair::kLiftReach), offset);
  EXPECT_FLOAT_EQ(fv::physics::hair::collisionGap(offset, lift, 0.7f), offset);
  for(float along = 0.f; along <= 1.f; along += 0.05f)
    EXPECT_FLOAT_EQ(shaderio::hairGap(offset, lift, along), fv::physics::hair::collisionGap(offset, lift, along)) << along;
}

TEST(HairDynamicOnTheGpu, aGridBakedBeforeTheHeadMovedMeetsItWhereItIsNow)
{
  // the colliders' grid baked with the ball at its first place; the head (the bone the grid rides) then
  // turned 30 degrees and moved: a point 1 cm inside the ball where it is now comes out to the gap off it,
  // pushed the way out from the ball's centre now, as the CPU's grid pushes it at the first place
  const float radius = 8, gap = 0.5f;
  const P3    centre{0, 80, 0};
  const fv::physics::DistanceField field({sphere(centre, radius, 48, 48)}, gap, {-20, 60, -20}, {20, 100, 20});
  ASSERT_FALSE(field.empty());
  const float c = std::cos(0.5236f), sn = std::sin(0.5236f);
  const P3    t{5, -3, 2};
  // the move M: p -> R p + t (R a turn about y); the grid's rows are its inverse, R^T (p - t)
  const auto moved = [&](P3 p) { return P3{c * p.x + sn * p.z + t.x, p.y + t.y, -sn * p.x + c * p.z + t.z}; };
  const P3   back{-(c * t.x - sn * t.z), -t.y, -(sn * t.x + c * t.z)};
  shaderio::HairFrame f{};
  f.fieldOrigin = {field.origin().x, field.origin().y, field.origin().z, field.cell()};
  f.fieldSize   = {uint32_t(field.size()[0]), uint32_t(field.size()[1]), uint32_t(field.size()[2]), 1u};
  f.fieldFrom0  = {c, 0, -sn, back.x};
  f.fieldFrom1  = {0, 1, 0, back.y};
  f.fieldFrom2  = {sn, 0, c, back.z};
  float* grid   = const_cast<float*>(field.grid().data());
  const P3 nowCentre = moved(centre);
  for(const P3 way : {P3{1, 0, 0}, P3{0, 1, 0}, P3{0.6f, 0, -0.8f}, P3{-0.48f, 0.6f, 0.64f}})
  {
    const P3  inside = nowCentre + way * (radius - 1.f);
    glm::vec3 p{inside.x, inside.y, inside.z}, normal{0.f};
    ASSERT_TRUE(shaderio::hairPushOut(grid, f, p, gap, normal));
    const P3 out{p.x, p.y, p.z};
    EXPECT_NEAR(len(out - nowCentre), radius + gap, 0.25f);
    EXPECT_GT(dot(P3{normal.x, normal.y, normal.z}, way), 0.97f);
    // the CPU's grid at the first place, moved after: the same point (`way` turned back by R^T: the
    // point inside the ball as it was baked)
    const P3 w{c * way.x - sn * way.z, way.y, sn * way.x + c * way.z};
    P3       then = centre + w * (radius - 1.f), n0;
    ASSERT_TRUE(field.pushOut(then, gap, n0));
    EXPECT_LT(len(moved(then) - out), 1e-3f);
  }
}

TEST(HairDynamicOnTheGpu, itsStepIsTheCpusPointForPoint)
{
  // three strands, the middle one following, with a shape to keep; the targets swung 10 cm and back
  StrandSet s = hanging({0, 100, 0}, 3, 31, 1);
  s.shapeRoot = {0.8f, 0.8f, 0.8f};
  s.shapeTip  = {0.4f, 0.4f, 0.4f};
  Dynamic cpu(s, 3, nullptr, 2);
  ASSERT_EQ(cpu.simulatedStrands(), 2u);
  GpuHair gpu(cpu.gpuTables(s.posed.size() / 3), s.posed);
  const float          h = 1.f / 128.f;
  DynamicOptions       o;
  o.substep      = h;
  o.mostSubsteps = 2;
  gpu.frame(0, h, true);
  float worst = 0, worstDrawn = 0;
  for(int f = 1; f <= 120; f++)
  {
    StrandSet moved = s;
    const float x   = 10.f * std::sin(float(f) / 20.f);
    for(size_t v = 0; v < moved.posed.size() / 3; v++)
      moved.posed[v * 3] += x;
    cpu.setTargets(targetsOf(cpu, moved.posed));
    cpu.step(2 * h, nullptr, kGravity, o);
    gpu.setCage(moved.posed);
    gpu.frame(2, h, false);
    const std::vector<float> p = cpu.points();
    for(size_t i = 0; i < p.size() / 3; i++)
      worst = std::max(worst, len(pointOf(p, i) - P3{gpu.x[i].x, gpu.x[i].y, gpu.x[i].z}));
    std::vector<float> drawn(moved.posed.size(), 0.f);
    cpu.follow(p, moved.posed, drawn);
    for(size_t v = 0; v < drawn.size() / 3; v++)
      worstDrawn = std::max(worstDrawn, len(pointOf(drawn, v) - P3{gpu.out[v].x, gpu.out[v].y, gpu.out[v].z}));
  }
  std::printf("[hair] GPU step against the CPU's over 120 frames: %.6f cm at most a simulated point, %.6f cm a drawn one\n", worst, worstDrawn);
  EXPECT_LT(worst, 1e-3f);
  EXPECT_LT(worstDrawn, 1e-3f);
}

TEST(HairDynamicOnTheGpu, theDrawnHairIsBetweenItsLastTwoStepsAndItsRootOnTheScalp)
{
  const StrandSet s = hanging({0, 100, 0}, 1, 31, 1);
  Dynamic         cpu(s, 3);
  GpuHair         gpu(cpu.gpuTables(s.posed.size() / 3), s.posed);
  const float     h = 1.f / 120.f;
  gpu.frame(0, h, true);
  // the root moved 1 cm: a small step taken, and the frame half way to the next
  StrandSet moved = s;
  for(size_t v = 0; v < moved.posed.size() / 3; v++)
    moved.posed[v * 3] += 1.f;
  gpu.setCage(moved.posed);
  gpu.frame(1, h, false, 0.5f);
  // the root drawn on this frame's target, the tip between where it was and where the step put it
  EXPECT_NEAR(gpu.out[0].x, 1.f, 1e-5);
  const glm::vec3 tip = gpu.out[30];
  EXPECT_GT(tip.x, gpu.last[gpu.points.size() - 1].x - 1e-5f);
  EXPECT_LT(tip.x, gpu.x[gpu.points.size() - 1].x + 1e-5f);
}
