// A figure's gaits made from its skeleton (figure/pose/gait.hpp): the joints found, the feet on the floor,
// the legs and arms in turn, the channels that stand the bones where the gait put them, its clip, and the
// pace a cycle carries it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <figure/dson/rig.hpp>
#include <figure/pose/gait.hpp>
#include <figure/pose/pose_clip.hpp>
#include <figure/pose/pose_rig.hpp>

using fv::Vec3;
using fv::pose::Gait;
using fv::pose::GaitJoint;
using fv::pose::GaitPose;
using fv::pose::GaitRig;

namespace {

constexpr Gait kAllGaits[] = {Gait::eIdle, Gait::eWalk, Gait::eRun};

std::string triple(const char* key, Vec3 p)
{
  return std::string("\"") + key + R"(":[{"id":"x","value":)" + std::to_string(p.x) + R"(},{"id":"y","value":)" + std::to_string(p.y)
         + R"(},{"id":"z","value":)" + std::to_string(p.z) + "}]";
}
std::string channels(const char* kind, double range)
{
  return std::string("\"") + kind + R"(":[{"id":"x","min":)" + std::to_string(-range) + R"(,"max":)" + std::to_string(range) + R"(},{"id":"y","min":)"
         + std::to_string(-range) + R"(,"max":)" + std::to_string(range) + R"(},{"id":"z","min":)" + std::to_string(-range) + R"(,"max":)"
         + std::to_string(range) + "}]";
}
std::string bone(const std::string& id, const std::string& parent, Vec3 centre, Vec3 end, Vec3 orient, const char* order, bool moves = false)
{
  std::string s = R"({"id":")" + id + R"(","type":"bone","name":")" + id + R"(","parent":"#)" + parent + R"(",)" + triple("center_point", centre) + ","
                  + triple("end_point", end) + "," + triple("orientation", orient) + R"(,"rotation_order":")" + order + R"(",)" + channels("rotation", 180);
  if(moves)
    s += "," + channels("translation", 1000);
  return s + "}";
}

// Genesis 9's skeleton as its file has it (its joints, axes and rotation orders), the left side mirrored
// for the right: the bones a gait moves, with twist helpers it doesn't. `legs` false: none below the hip.
std::string genesis9(bool legs = true)
{
  std::vector<std::string> b;
  b.push_back(R"({"id":"Genesis9","type":"figure","name":"Genesis9",)" + triple("center_point", {}) + "}");
  b.push_back(bone("hip", "Genesis9", {0, 97.1, 0.5}, {0, 80.9, 0.2}, {}, "YZX", true));
  b.push_back(bone("pelvis", "hip", {0, 99.0, -0.3}, {0, 80.0, -0.3}, {}, "YZX"));
  const double spines[4][2] = {{98.9, -0.8}, {106.8, -1.1}, {114.3, -2.3}, {126.8, -3.5}};
  std::string  spine        = "hip";
  for(int s = 0; s < 4; s++)
  {
    const std::string id = "spine" + std::to_string(s + 1);
    b.push_back(bone(id, spine, {0, spines[s][0], spines[s][1]}, {0, spines[s][0] + 7, spines[s][1]}, {}, "YZX"));
    spine = id;
  }
  b.push_back(bone("neck1", spine, {0, 140.7, -3.0}, {0, 146.8, -1.9}, {8.5, 0, 0}, "YZX"));
  b.push_back(bone("neck2", "neck1", {0, 146.7, -0.7}, {0, 153.3, -0.3}, {8.5, 0, 0}, "YZX"));
  b.push_back(bone("head", "neck2", {0, 153.3, -0.6}, {0, 156.5, -0.5}, {0.7, 0, 0}, "YZX"));
  for(const char side : {'l', 'r'})
  {
    const double      x      = side == 'l' ? 1 : -1;
    const auto        at     = [&](double px, double py, double pz) { return Vec3{x * px, py, pz}; };
    const auto        turned = [&](double ox, double oy, double oz) { return Vec3{ox, x * oy, x * oz}; };
    const std::string s      = std::string(1, side) + "_";
    b.push_back(bone(s + "shoulder", spine, at(3.5, 135.5, -3.6), at(13.9, 137.2, -4.3), turned(0.1, 3.5, 1.8), "XYZ"));
    b.push_back(bone(s + "upperarm", s + "shoulder", at(16.2, 134.7, -4.4), at(33.0, 116.6, -3.9), turned(1.2, -1.2, -47.9), "XYZ"));
    b.push_back(bone(s + "upperarm_twist1", s + "upperarm", at(20.0, 130.0, -4.3), at(25.0, 125.0, -4.2), turned(1.2, -1.2, -47.9), "XYZ"));
    b.push_back(bone(s + "forearm", s + "upperarm", at(33.0, 116.6, -3.9), at(51.2, 100.1, 2.2), turned(1.2, -13.9, -42.2), "XZY"));
    b.push_back(bone(s + "hand", s + "forearm", at(51.5, 99.8, 2.3), at(58.2, 93.7, 4.5), turned(1.2, -13.9, -42.2), "XYZ"));
    if(!legs)
      continue;
    b.push_back(bone(s + "thigh", "pelvis", at(7.6, 88.7, -0.4), at(9.3, 48.2, -1.8), turned(1.9, 5.0, 2.5), "YZX"));
    // a twist helper between the thigh and the shin, as Genesis 8's Bend and Twist: the shin hangs from it
    b.push_back(bone(s + "thigh_twist1", s + "thigh", at(8.5, 70.0, -1.0), at(9.3, 48.2, -1.8), turned(1.9, 5.0, 2.5), "YZX"));
    b.push_back(bone(s + "shin", s + "thigh_twist1", at(9.3, 48.2, -1.8), at(10.9, 6.4, -4.7), turned(4.0, 6.8, 2.5), "YZX"));
    b.push_back(bone(s + "foot", s + "shin", at(11.0, 6.4, -4.6), at(14.0, 2.0, 7.2), turned(20.8, 14.1, 0.9), "ZYX"));
    b.push_back(bone(s + "toes", s + "foot", at(14.4, 1.7, 8.3), at(15.9, 1.7, 13.1), turned(0.0, 14.1, 0.9), "ZYX"));
  }
  std::string out = "[";
  for(size_t i = 0; i < b.size(); i++)
    out += (i ? "," : "") + b[i];
  return out + "]";
}

struct Figure
{
  fv::SceneGraph                     scene;
  std::unique_ptr<fv::pose::PoseRig> pose;
  std::optional<GaitRig>             gait;

  explicit Figure(bool legs = true)
  {
    auto built = fv::dson::buildRig(scene, fv::dson::Json::parse(genesis9(legs)), nullptr);
    EXPECT_TRUE(built);
    pose = std::make_unique<fv::pose::PoseRig>(scene, *built, std::vector<const fv::dson::Rig*>{});
    gait = GaitRig::of(*pose);
  }
  Vec3 at(int bone) const
  {
    const fv::Mat4 w = scene.world(pose->bones()[size_t(bone)].bone);
    return {w.e[12], w.e[13], w.e[14]};
  }
  const std::string& name(GaitJoint joint) const { return pose->bones()[size_t(gait->boneOf(joint))].name; }
  Vec3 rest(GaitJoint joint) const
  {
    const auto& c = scene.nodes[size_t(pose->bones()[size_t(gait->boneOf(joint))].bone)].joint->center;
    return {c[0], c[1], c[2]};
  }
  // The farthest any joint the gait moves stands from where the gait put it, once its channels pose the
  // bones, cm
  double farthestApart(const GaitPose& p)
  {
    pose->setMany(gait->values(p));
    const auto designed = gait->positions(p);
    double     farthest = 0;
    for(size_t j = 0; j < fv::pose::kGaitJoints; j++)
      if(gait->has(GaitJoint(j)))
        farthest = std::max(farthest, fv::length(at(gait->boneOf(GaitJoint(j))) - designed[j]));
    return farthest;
  }
};

}  // namespace

TEST(Gait, FindsTheJointsOfAGenesisRig)
{
  const Figure figure;
  ASSERT_TRUE(figure.gait);
  for(size_t j = 0; j < fv::pose::kGaitJoints; j++)
    EXPECT_TRUE(figure.gait->has(GaitJoint(j))) << j;
  // a limb's own bone, not the twist helper under it
  EXPECT_EQ(figure.name(GaitJoint::eThighL), "l_thigh");
  EXPECT_EQ(figure.name(GaitJoint::eUpperArmR), "r_upperarm");
  EXPECT_EQ(figure.name(GaitJoint::eCollarL), "l_shoulder");
  EXPECT_NEAR(figure.gait->hipHeight(), 88.7, 1e-6);
}

TEST(Gait, NoLegsNoGait)
{
  EXPECT_FALSE(Figure(false).gait);
}

TEST(Gait, StandsOnTheFloorAtRest)
{
  const Figure figure;
  EXPECT_NEAR(figure.gait->lowestSole(GaitPose{}), 0.0, 1e-9);
  EXPECT_NEAR(figure.gait->grounded(GaitPose{}).hipMove.y, 0.0, 1e-9);
  // and its channels at rest are as it loaded
  for(const fv::pose::ChannelValue& v : figure.gait->values(GaitPose{}))
    EXPECT_NEAR(v.value, 0.0, 1e-6) << v.bone << " " << v.axis;
}

TEST(Gait, ChannelsStandTheBonesAsTheGaitDoes)
{
  Figure figure;
  for(const Gait gait : kAllGaits)
    for(const double phase : {0.0, 0.13, 0.25, 0.4, 0.5, 0.68, 0.9})
      EXPECT_LT(figure.farthestApart(figure.gait->grounded(figure.gait->pose(gait, phase))), 1e-3) << int(gait) << " at " << phase;
}

TEST(Gait, WalksLegAndArmInTurn)
{
  const Figure   figure;
  const GaitRig& g = *figure.gait;
  for(const Gait gait : {Gait::eWalk, Gait::eRun})
  {
    // the left heel strikes ahead of the right foot, the left arm behind the right; half a cycle on, the
    // other way
    const auto strike = g.positions(g.grounded(g.pose(gait, 0.0)));
    EXPECT_GT(strike[size_t(GaitJoint::eFootL)].z, strike[size_t(GaitJoint::eFootR)].z + 20);
    EXPECT_LT(strike[size_t(GaitJoint::eHandL)].z, strike[size_t(GaitJoint::eHandR)].z);
    const auto half = g.positions(g.grounded(g.pose(gait, 0.5)));
    EXPECT_GT(half[size_t(GaitJoint::eFootR)].z, half[size_t(GaitJoint::eFootL)].z + 20);
    EXPECT_LT(half[size_t(GaitJoint::eHandR)].z, half[size_t(GaitJoint::eHandL)].z);
    // the swinging foot clears the floor
    const auto lifted = g.positions(g.grounded(g.pose(gait, gait == Gait::eWalk ? 0.75 : 0.7)));
    EXPECT_GT(lifted[size_t(GaitJoint::eFootL)].y, figure.rest(GaitJoint::eFootL).y + 3) << int(gait);
  }
}

TEST(Gait, TheFootDownStaysPut)
{
  // while the left foot is flat and alone on the floor, it stands on it and the hip passes over it at the
  // stride's pace: a figure moved a stride a cycle doesn't slide on it
  const Figure   figure;
  const GaitRig& g      = *figure.gait;
  const double   stride = g.stride(Gait::eWalk);
  const double   from = 0.1, to = 0.32;
  const double   start = g.positions(g.grounded(g.pose(Gait::eWalk, from)))[size_t(GaitJoint::eFootL)].z;
  for(double phase = from; phase <= to; phase += 0.02)
  {
    const auto at = g.positions(g.grounded(g.pose(Gait::eWalk, phase)));
    EXPECT_NEAR(at[size_t(GaitJoint::eFootL)].y, figure.rest(GaitJoint::eFootL).y, 0.5) << phase;
    EXPECT_NEAR(at[size_t(GaitJoint::eFootL)].z, start - stride * (phase - from), 1.0) << phase;
  }
}

TEST(Gait, StridesAtAWalkersAndARunnersPace)
{
  const Figure figure;
  EXPECT_EQ(figure.gait->stride(Gait::eIdle), 0.0);
  const double walk = figure.gait->speed(Gait::eWalk) / 100, run = figure.gait->speed(Gait::eRun) / 100;  // m/s
  EXPECT_GT(walk, 0.9);
  EXPECT_LT(walk, 1.8);
  EXPECT_GT(run, 2.2);
  EXPECT_LT(run, 4.5);
}

TEST(Gait, ARunLeavesTheFloor)
{
  const Figure   figure;
  const GaitRig& g      = *figure.gait;
  const GaitPose flying = g.grounded(g.pose(Gait::eRun, 0.44));  // after the left foot leaves the floor
  EXPECT_GT(flying.lift, 2.0);
  EXPECT_NEAR(g.lowestSole(flying), flying.lift, 1e-6);
  // a walk never does
  for(double phase = 0; phase < 1; phase += 0.05)
    EXPECT_NEAR(g.lowestSole(g.grounded(g.pose(Gait::eWalk, phase))), 0.0, 1e-6);
}

TEST(Gait, LoopsRound)
{
  const Figure   figure;
  const GaitRig& g = *figure.gait;
  for(const Gait gait : kAllGaits)
  {
    const auto start = g.values(g.grounded(g.pose(gait, 0.0)));
    const auto end   = g.values(g.grounded(g.pose(gait, 0.99999)));
    ASSERT_EQ(start.size(), end.size());
    for(size_t v = 0; v < start.size(); v++)
      EXPECT_NEAR(start[v].value, end[v].value, 0.05) << int(gait) << " " << start[v].bone << " " << start[v].axis;
  }
}

TEST(Gait, ItsClipIsALoopOfItsCycle)
{
  Figure                   figure;
  const fv::pose::PoseClip clip = figure.gait->clip(Gait::eWalk, 30);
  EXPECT_FLOAT_EQ(clip.duration, float(fv::pose::gaitCycle(Gait::eWalk)));
  EXPECT_TRUE(clip.skipped.empty());
  ASSERT_FALSE(clip.channels.empty());
  for(const fv::pose::PoseClip::Channel& c : clip.channels)
  {
    // a key each thirtieth of a second of its cycle, and its start again
    ASSERT_EQ(c.times.size(), size_t(std::lround(fv::pose::gaitCycle(Gait::eWalk) * 30)) + 1);
    EXPECT_EQ(c.values.front(), c.values.back());
    EXPECT_FLOAT_EQ(c.times.back(), clip.duration);
    EXPECT_EQ(c.target.kind, fv::pose::PresetTarget::Kind::eBone);
  }
  // its hip moves as well as turns
  EXPECT_TRUE(std::any_of(clip.channels.begin(), clip.channels.end(), [](const fv::pose::PoseClip::Channel& c) {
    return c.target.bone == "hip" && c.target.channel == fv::pose::ChannelKind::eTranslation && c.target.axis == "y";
  }));
  // played, a key's time stands the figure as the gait does there
  const float time = clip.channels.front().times[7];
  std::vector<fv::pose::ChannelValue> values;
  for(const auto& c : clip.channels)
    values.push_back({c.target.bone, c.target.channel, c.target.axis, fv::pose::sample(c, time)});
  figure.pose->setMany(values);
  const double keys     = double(clip.channels.front().times.size() - 1);
  const auto   designed = figure.gait->positions(figure.gait->grounded(figure.gait->pose(Gait::eWalk, 7.0 / keys)));
  EXPECT_LT(fv::length(figure.at(figure.gait->boneOf(GaitJoint::eFootR)) - designed[size_t(GaitJoint::eFootR)]), 1e-3);
}

TEST(Gait, NamesItsGaits)
{
  for(const Gait gait : kAllGaits)
    EXPECT_EQ(fv::pose::gaitOf(fv::pose::gaitId(gait)), gait);
  EXPECT_EQ(fv::pose::gaitId(Gait::eRun), "run");
  EXPECT_EQ(fv::pose::gaitLabel(Gait::eRun), "Light run");
  EXPECT_FALSE(fv::pose::gaitOf("swim"));
}

TEST(Gait, MixesPoses)
{
  const Figure   figure;
  const GaitPose walk = figure.gait->pose(Gait::eWalk, 0.3);
  const GaitPose idle = figure.gait->pose(Gait::eIdle, 0.3);
  const GaitPose none = fv::pose::mixGaitPoses(walk, idle, 0);
  const GaitPose all  = fv::pose::mixGaitPoses(walk, idle, 1);
  const auto     same = [](const fv::Quat& a, const fv::Quat& b) { return std::abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w); };
  for(size_t j = 0; j < fv::pose::kGaitJoints; j++)
  {
    EXPECT_NEAR(same(none.turns[j], walk.turns[j]), 1.0, 1e-9);
    EXPECT_NEAR(same(all.turns[j], idle.turns[j]), 1.0, 1e-9);
  }
  EXPECT_NEAR(fv::pose::mixGaitPoses(walk, idle, 0.5).hipMove.x, 0.5 * (walk.hipMove.x + idle.hipMove.x), 1e-9);
}
