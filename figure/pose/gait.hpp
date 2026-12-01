#pragma once

// A DAZ figure's gaits, made from its skeleton: standing at ease (the idle), a walk and a light run. Each
// is a cycle made in the figure's own axes (a DAZ figure's: +Y up, +Z ahead, +X its left; centimetres):
// the thighs swung (the one that is down solved so its foot doesn't slide), the knees bent, the feet
// rolled heel to toe, the pelvis turned and dropped, the chest turned against it, the arms swung. Each
// joint's turn becomes its bone's channels (PoseRig::rotationTotals), and the hip stands so the lowest
// foot is on the floor. Its joints are found by what their bones' names say they are (rig::parse), so a
// Genesis 8 "lShldrBend" and a Genesis 9 "l_upperarm" are both the left upper arm, and the shallowest of
// a kind is taken: a limb's Bend, not its Twist.
//
// A gait plays as a figure's DAZ animation (gaitClip: a loop of keys, as a pose file's), or is posed a
// frame at a time and mixed with the others by speed (play mode's third-person walk).

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <figure/pose/pose_clip.hpp>
#include <figure/pose/pose_rig.hpp>

namespace fv::pose {

enum class Gait : uint8_t
{
  eIdle,
  eWalk,
  eRun,
};
constexpr size_t kGaits = size_t(Gait::eRun) + 1;
// What a gait is called on the protocol ("idle", "walk", "run") and in the app ("Idle", "Walk", "Light run")
std::string_view gaitId(Gait gait);
std::string_view gaitLabel(Gait gait);
std::optional<Gait> gaitOf(std::string_view id);
// How long a cycle of `gait` lasts at its own pace, seconds: the idle's two breaths and its weight
// shifted over and back, a walk's two steps, a run's
double gaitCycle(Gait gait);

// The joints a gait moves, parents before children
enum class GaitJoint : uint8_t
{
  eHip,
  ePelvis,
  eSpine1,
  eSpine2,
  eSpine3,
  eSpine4,
  eNeck1,
  eNeck2,
  eHead,
  eCollarL,
  eCollarR,
  eUpperArmL,
  eUpperArmR,
  eForearmL,
  eForearmR,
  eHandL,
  eHandR,
  eThighL,
  eThighR,
  eShinL,
  eShinR,
  eFootL,
  eFootR,
  eToesL,
  eToesR,
};
constexpr size_t kGaitJoints = size_t(GaitJoint::eToesR) + 1;

// A pose of a gait's joints: each one's turn in its parent's axes at rest, and the hip's move
struct GaitPose
{
  std::array<Quat, kGaitJoints> turns{};  // identity at first
  Vec3                          hipMove;  // centimetres, in the figure
  double                        lift = 0;  // centimetres a run's flight holds the body over its lowest foot
};
// `a` and `b` mixed, `t` (0 to 1) of the way to `b`: each turn along the shorter arc
GaitPose mixGaitPoses(const GaitPose& a, const GaitPose& b, double t);

class GaitRig
{
public:
  // A leg as a stance solves it: its thigh's and shin's lengths (cm, joint to joint), and where its hip
  // joint stands about the pelvis's (across, ahead)
  struct Leg
  {
    double thigh = 0, shin = 0;
    double hipAcross = 0, hipAhead = 0;
  };

  // The gait joints among `rig`'s bones, where they stand now (a character's shape and formulas move
  // joint centres); none for a figure without a hip, thighs, shins and feet to walk on
  static std::optional<GaitRig> of(const PoseRig& rig);

  bool has(GaitJoint joint) const { return m_joints[size_t(joint)].bone >= 0; }
  // The PoseRig::bones() index of `joint`'s bone, -1 for one it hasn't
  int boneOf(GaitJoint joint) const { return m_joints[size_t(joint)].bone; }
  // How high its hip joints stand over the floor at rest, cm
  double hipHeight() const { return m_hipHeight; }
  // How far a cycle of `gait` at its own pace carries the figure, cm: what a foot covers while flat on
  // the floor, so a figure moved this far a cycle doesn't slide on it (0 for the idle)
  double stride(Gait gait) const { return m_strides[size_t(gait)]; }
  // Its pace at `gait`, cm a second
  double speed(Gait gait) const { return stride(gait) / gaitCycle(gait); }

  // `gait`'s pose `phase` (0 to 1, any number of cycles round) into its cycle, not yet grounded
  GaitPose pose(Gait gait, double phase) const;
  // `pose` with its hip raised or lowered so its lowest sole is on the floor, and its lift over that
  GaitPose grounded(GaitPose pose) const;
  // Each joint's turn in the figure, its parents' with its own
  std::array<Quat, kGaitJoints> worldTurns(const GaitPose& pose) const;
  // Where each joint stands, cm in the figure (one it hasn't at the origin)
  std::array<Vec3, kGaitJoints> positions(const GaitPose& pose) const;
  // The lowest point of its soles, cm over the floor
  double lowestSole(const GaitPose& pose) const;
  // The channel values that stand the figure so: each rotation channel its joints have, and the hip's
  // moves; `previous` (each joint's rotation channels, x y z) picks the Euler form nearest it and takes
  // what this pose has, for the next pose of a sequence to follow
  std::vector<ChannelValue> values(const GaitPose& pose, std::array<std::array<double, 3>, kGaitJoints>* previous = nullptr) const;
  // A loop of `gait` at its own pace as a DAZ animation: `fps` keys a second, its feet on the floor, the
  // last key the first again
  PoseClip clip(Gait gait, double fps) const;

private:
  struct Joint
  {
    int  bone   = -1;  // PoseRig::bones() index
    int  parent = -1;  // the nearest gait joint above it (a GaitJoint), -1 for none
    Vec3 center, end;  // cm at rest, as the figure stands now
    // the rotation axes it has (0 x, 1 y, 2 z), and the hip's move axes
    std::vector<int> rotations, moves;
    // a hinge's (a knee's, an elbow's, a foot's, the toes'): the axis in its parent's axes its bend
    // channel turns it about, signed so a bend goes the body's way
    Vec3 hinge;
  };
  // A foot's soles at rest, cm in the figure, on the floor: under its heel and its ball (moved by the
  // foot), and its toes' tip (moved by the toes where it has them)
  struct Sole
  {
    Vec3 heel, ball, tip;
  };

  GaitRig() = default;
  GaitPose stridePose(Gait gait, double phase) const;
  GaitPose idlePose(double phase) const;
  Quat     worldTurn(const GaitPose& pose, GaitJoint joint) const;
  // `joint` turned `world` in the figure, its parents as `pose` has them
  void turnInFigure(GaitPose& pose, GaitJoint joint, const Quat& world) const;
  // a hinge bent `degrees` about its own bend channel's axis
  void bendHinge(GaitPose& pose, GaitJoint joint, double degrees) const;
  // the arms hung down `out` degrees from the body and swung `swing` degrees forward (left, right), the
  // elbows bent `elbow`
  void hangArms(GaitPose& pose, const std::array<double, 2>& swing, const std::array<double, 2>& elbow, double out) const;
  // the spine leant `lean` degrees forward, turned `twist` and rolled `roll`, shared among its bones; the
  // neck and head turned back so the head looks level and ahead
  void bendSpine(GaitPose& pose, double lean, double twist, double roll) const;

  const PoseRig*                  m_rig = nullptr;
  std::array<Joint, kGaitJoints>  m_joints{};
  std::array<Sole, 2>             m_soles{};  // left, right
  std::array<Leg, 2>              m_legs{};
  double                          m_hipHeight = 0;
  std::array<double, kGaits>      m_strides{};
};

}  // namespace fv::pose
