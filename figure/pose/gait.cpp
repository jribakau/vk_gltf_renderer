#include <figure/pose/gait.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include <figure/rig/spec.hpp>

namespace fv::pose {

namespace {

constexpr double kPi         = std::numbers::pi;
constexpr double kCycleAngle = 2 * kPi;  // a cycle's angle, radians
// A DAZ figure's axes at rest
const Vec3 kUp{0, 1, 0};
const Vec3 kAhead{0, 0, 1};
const Vec3 kLeft{1, 0, 0};
const Vec3 kDown{0, -1, 0};

constexpr std::string_view kGaitIds[kGaits]    = {"idle", "walk", "run"};
constexpr std::string_view kGaitLabels[kGaits] = {"Idle", "Walk", "Light run"};
// How long a cycle lasts at its own pace, seconds: the idle two breaths of 4 s and its weight shifted over
// and back once; a relaxed walk of some 115 steps a minute; a jog of some 165
constexpr double kGaitCycles[kGaits] = {8.0, 1.05, 0.72};

// The heel's sole behind the ankle, as a share of the ankle's reach to the ball of the foot: a foot's
// heel stands some 5 cm behind its ankle, its ball 13 cm ahead
constexpr double kHeelBehind = 0.4;
// The toes' tip past the ball, as a share of the ankle's reach to the ball, where the figure has no
// toes' bone to say
constexpr double kTipBeyondBall = 0.35;
// The shortest a vector may be and still have a direction
constexpr double kShortest = 1e-6;
// A direction this close to straight along x is crossed with y, not x, for a side of it
constexpr double kNearlyX = 0.9;

// A walk's or a run's numbers, over a leg's cycle from its heel striking (its phase 0): degrees but where
// said. A leg's are its own phase; the left leg's is the cycle's, the right's half a cycle on.
struct Stride
{
  double stance;          // share of the cycle the foot is down
  double flatFrom;        // the share it is flat on the floor from (its heel down, its toes come down)
  double flatTo;          // and until (its heel rises)
  double thighFront;      // the thigh forward of upright as the heel strikes
  double thighBack;       // and behind it at its furthest, at `backAt`
  double backAt;          // the share of the cycle the thigh is furthest back
  double swingSlope;      // how much of the stance's sweep the swing keeps as it leaves (0: it stops and turns)
  double swingPeak;       // the share of the cycle the swinging thigh is furthest forward
  double swingOvershoot;  // and how far past thighFront, before it settles back for the heel's strike
  double kneeLeast;       // the knee's least bend
  double kneeLoad;        // its give as the foot takes the weight
  double kneeLoadAt;      // when it is most (share)
  double kneeLoadWidth;   // how long it lasts either side (share)
  double kneeSwing;       // its bend lifting the foot through the swing
  double kneeSwingAt;     // when it is most
  double kneeSwingWidth;  // how long it lasts either side
  double heelStrike;      // the foot's toes up as its heel strikes
  double pushOff;         // and down as it leaves the floor, on the tips of its toes (bent up as much)
  double toesClear;       // the share of the swing by which the ankle is bent as the heel will strike
  double toesBack;        // the share of the swing by which the toes are straight again
  double toeLift;         // the ankle bent up mid-swing, so the toes clear the floor passing the other foot
  double pelvisTurn;      // the pelvis turned to bring the leg forward
  double pelvisDrop;      // and dropped on the side whose leg swings
  double sway;            // centimetres the body shifts over the foot that is down
  double lean;            // the spine leant forward
  double chestTurn;       // the chest turned against the pelvis
  double armSwing;        // each arm swung forward and back of `armForward`
  double armForward;      // where it swings about, forward of hanging straight
  double armOut;          // the arms held out from the body
  double elbow;           // the elbows' bend
  double elbowSwing;      // and more of it with the arm forward
  double flight;          // centimetres the body rises off the floor between steps (a run's)
};
// A relaxed walk, as a gait lab's averages have it (the thigh some 20 degrees either side of upright, the
// knee's 15 degree give and 60 degree swing, the foot down six tenths of the cycle, its heel rising at a
// third, off the floor on its toes at 50 degrees), its arms and spine eyeballed
constexpr Stride kWalk{.stance         = 0.6,
                       .flatFrom       = 0.08,
                       .flatTo         = 0.34,
                       .thighFront     = 24,
                       .thighBack      = -21,
                       .backAt         = 0.5,
                       .swingSlope     = 0.6,
                       .swingPeak      = 0.87,
                       .swingOvershoot = 4,
                       .kneeLeast      = 4,
                       .kneeLoad       = 14,
                       .kneeLoadAt     = 0.13,
                       .kneeLoadWidth  = 0.13,
                       .kneeSwing      = 56,
                       .kneeSwingAt    = 0.72,
                       .kneeSwingWidth = 0.26,
                       .heelStrike     = 22,
                       .pushOff        = 50,
                       .toesClear      = 0.5,
                       .toesBack       = 0.3,
                       .toeLift        = 8,
                       .pelvisTurn     = 5,
                       .pelvisDrop     = 4,
                       .sway           = 2.0,
                       .lean           = 3,
                       .chestTurn      = 5,
                       .armSwing       = 16,
                       .armForward     = 4,
                       .armOut         = 9,
                       .elbow          = 14,
                       .elbowSwing     = 10,
                       .flight         = 0};
// A light run, a jog: the foot down under four tenths of the cycle and landing nearer flat, the knee bent
// more throughout, the body leant forward and off the floor between steps, the arms bent and swung harder
constexpr Stride kRun{.stance         = 0.38,
                      .flatFrom       = 0.05,
                      .flatTo         = 0.22,
                      .thighFront     = 30,
                      .thighBack      = -20,
                      .backAt         = 0.32,
                      .swingSlope     = 0.5,
                      .swingPeak      = 0.85,
                      .swingOvershoot = 6,
                      .kneeLeast      = 9,
                      .kneeLoad       = 28,
                      .kneeLoadAt     = 0.16,
                      .kneeLoadWidth  = 0.16,
                      .kneeSwing      = 92,
                      .kneeSwingAt    = 0.63,
                      .kneeSwingWidth = 0.31,
                      .heelStrike     = 7,
                      .pushOff        = 45,
                      .toesClear      = 0.5,
                      .toesBack       = 0.25,
                      .toeLift        = 0,
                      .pelvisTurn     = 7,
                      .pelvisDrop     = 3,
                      .sway           = 1.0,
                      .lean           = 8,
                      .chestTurn      = 9,
                      .armSwing       = 30,
                      .armForward     = 14,
                      .armOut         = 13,
                      .elbow          = 80,
                      .elbowSwing     = 12,
                      .flight         = 3.5};
// How far ahead of the swinging leg's lift the pelvis drops most, a share of the cycle: at the first sixth
// of the stance, as the other foot leaves the floor
constexpr double kDropLead = 0.1;
// How much of the spine's lean the neck and head take back, so the eyes look ahead rather than down
constexpr double kHeadLevel = 0.8;

// Standing at ease: degrees but where said, over its loop
struct Ease
{
  double breaths;       // breaths a loop
  double sway;          // centimetres the weight shifts to each side, once a loop
  double drop;          // the pelvis dropped on the side the weight leaves
  double knee;          // the knees' bend
  double relax;         // and more of it in the knee the weight leaves
  double relaxedThigh;  // the share of that knee's bend its thigh comes forward, keeping its foot down
  double lean;          // the spine leant forward
  double upright;       // the share of the pelvis's drop the spine takes back, the shoulders level
  double breath;        // the upper spine straightened with a breath in
  double shrug;         // the collars raised with it
  double look;          // the head turned to each side, once a loop
  double lookLead;      // where in the loop it looks furthest left (share)
  double nod;           // the head lifted with a breath in
  double armOut;        // the arms held out from the body
  double armForward;    // and forward of hanging straight
  double elbow;         // the elbows' bend
  double elbowBreath;   // and more of it with a breath in
};
// Weight on one leg and then the other, breathing slowly, the head now and then turned: small enough that
// a figure stands as posed for a still, alive enough to stand in a played scene
constexpr Ease kEase{.breaths      = 2,
                     .sway         = 1.4,
                     .drop         = 2,
                     .knee         = 3,
                     .relax        = 6,
                     .relaxedThigh = 0.5,
                     .lean         = 1.5,
                     .upright      = 0.6,
                     .breath       = 0.8,
                     .shrug        = 0.8,
                     .look         = 4,
                     .lookLead     = 0.3,
                     .nod          = 1,
                     .armOut       = 6,
                     .armForward   = 3,
                     .elbow        = 12,
                     .elbowBreath  = 2};

// The left and right of a joint that has both
struct Sided
{
  GaitJoint left, right;
  GaitJoint of(int side) const { return side == 0 ? left : right; }
};
constexpr Sided kCollar{GaitJoint::eCollarL, GaitJoint::eCollarR};
constexpr Sided kUpperArm{GaitJoint::eUpperArmL, GaitJoint::eUpperArmR};
constexpr Sided kForearm{GaitJoint::eForearmL, GaitJoint::eForearmR};
constexpr Sided kHand{GaitJoint::eHandL, GaitJoint::eHandR};
constexpr Sided kThigh{GaitJoint::eThighL, GaitJoint::eThighR};
constexpr Sided kShin{GaitJoint::eShinL, GaitJoint::eShinR};
constexpr Sided kFoot{GaitJoint::eFootL, GaitJoint::eFootR};
constexpr Sided kToes{GaitJoint::eToesL, GaitJoint::eToesR};
// Each side's sign along the figure's left: its left +1, its right -1
constexpr double    kSideSign[2] = {1, -1};
constexpr GaitJoint kSpine[]     = {GaitJoint::eSpine1, GaitJoint::eSpine2, GaitJoint::eSpine3, GaitJoint::eSpine4};
constexpr GaitJoint kNeckHead[]  = {GaitJoint::eNeck1, GaitJoint::eNeck2, GaitJoint::eHead};
// The gait joints a figure must have to walk
constexpr GaitJoint kNeeded[] = {GaitJoint::eHip,   GaitJoint::eThighL, GaitJoint::eThighR, GaitJoint::eShinL,
                                 GaitJoint::eShinR, GaitJoint::eFootL,  GaitJoint::eFootR};

// Each gait joint as the skeleton spec reads a bone's name: its joint and side
struct Slot
{
  GaitJoint        joint;
  std::string_view slot;
  char             side;
};
constexpr Slot kSlots[] = {
    {GaitJoint::eHip, "hip", 0},          {GaitJoint::ePelvis, "pelvis", 0},        {GaitJoint::eSpine1, "spine1", 0},
    {GaitJoint::eSpine2, "spine2", 0},    {GaitJoint::eSpine3, "spine3", 0},        {GaitJoint::eSpine4, "spine4", 0},
    {GaitJoint::eNeck1, "neck1", 0},      {GaitJoint::eNeck2, "neck2", 0},          {GaitJoint::eHead, "head", 0},
    {GaitJoint::eCollarL, "collar", 'l'}, {GaitJoint::eCollarR, "collar", 'r'},     {GaitJoint::eUpperArmL, "upperarm", 'l'},
    {GaitJoint::eUpperArmR, "upperarm", 'r'}, {GaitJoint::eForearmL, "forearm", 'l'}, {GaitJoint::eForearmR, "forearm", 'r'},
    {GaitJoint::eHandL, "hand", 'l'},     {GaitJoint::eHandR, "hand", 'r'},         {GaitJoint::eThighL, "thigh", 'l'},
    {GaitJoint::eThighR, "thigh", 'r'},   {GaitJoint::eShinL, "shin", 'l'},         {GaitJoint::eShinR, "shin", 'r'},
    {GaitJoint::eFootL, "foot", 'l'},     {GaitJoint::eFootR, "foot", 'r'},         {GaitJoint::eToesL, "toes", 'l'},
    {GaitJoint::eToesR, "toes", 'r'},
};

Vec3 cross(const Vec3& a, const Vec3& b)
{
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

double radians(double degrees)
{
  return degrees * kDeg;
}

double degrees(double radians)
{
  return radians / kDeg;
}

// A turn of `radians` about unit `axis`
Quat angleAxis(double radians, const Vec3& axis)
{
  const double s = std::sin(radians / 2);
  return {axis.x * s, axis.y * s, axis.z * s, std::cos(radians / 2)};
}

// A turn about one of the figure's axes, degrees. flex: a hanging limb forward, a foot's toes up, an
// upright bone back; turn: the front toward the figure's left; tilt: its left side up, a hanging limb's
// end toward its left
Quat flex(double deg)
{
  return angleAxis(radians(deg), kLeft * -1.0);
}
Quat turn(double deg)
{
  return angleAxis(radians(deg), kUp);
}
Quat tilt(double deg)
{
  return angleAxis(radians(deg), kAhead);
}

// `x`'s part past the last whole number
double fraction(double x)
{
  return x - std::floor(x);
}
// From 0 to 1 as `u` goes from 0 to 1, slow at both ends
double ease(double u)
{
  return 0.5 - 0.5 * std::cos(kPi * std::clamp(u, 0.0, 1.0));
}
// A raised cosine of height 1 at `at` (a share of the cycle), 0 `width` either side of it, round the cycle
double bump(double phase, double at, double width)
{
  const double off = std::abs(fraction(phase - at + 0.5) - 0.5);
  return off >= width ? 0.0 : 0.5 + 0.5 * std::cos(kPi * off / width);
}

// The shortest turn from unit vector `a` to unit vector `b`; straight back, a half turn about one across
Quat turnFromTo(const Vec3& a, const Vec3& b)
{
  const double along = dot(a, b);
  if(along < -1 + kShortest)
    return angleAxis(kPi, normalize(cross(a, std::abs(a.x) < kNearlyX ? kLeft : kUp)));
  const Vec3 c = cross(a, b);
  return Quat{c.x, c.y, c.z, 1 + along}.normalized();
}

// A vector's direction; `fallback` for one too short to have one
Vec3 directionOr(const Vec3& v, const Vec3& fallback)
{
  const double l = length(v);
  return l > kShortest ? v * (1 / l) : fallback;
}

Vec3 vec(const std::array<double, 3>& a)
{
  return {a[0], a[1], a[2]};
}

// How far apart the thigh's pitch is read to find its slope where the stance meets the swing, a share of
// the cycle: far below the curves' bends
constexpr double kSlopeStep = 1e-4;

// A leg's motion through a walk's or a run's cycle, from its heel's strike (its phase). Over the stance the
// thigh is solved so the ankle passes under the hip at an even pace (as the foot is down the knee gives
// and straightens again, which with the thigh swung evenly would stall the ankle and slide the foot);
// through the swing it is brought forward on Hermite curves, past its strike and back, meeting the
// stance's slopes at both ends.
class LegCycle
{
public:
  LegCycle(const Stride& stride, const GaitRig::Leg& leg, int side)
      : m_s(stride)
      , m_leg(leg)
      , m_side(side)
  {
    m_start  = hipAhead(0) + reach(m_s.thighFront, knee(0));
    m_end    = hipAhead(m_s.backAt) + reach(m_s.thighBack, knee(m_s.backAt));
    m_leave  = (thigh(m_s.backAt - kSlopeStep) - m_s.thighBack) / -kSlopeStep * m_s.swingSlope;
    m_strike = (thigh(kSlopeStep) - m_s.thighFront) / kSlopeStep;
  }

  // The thigh's pitch forward of upright
  double thigh(double phase) const
  {
    const Stride& s = m_s;
    if(phase < s.backAt)
    {
      const double ahead = m_start + (m_end - m_start) * phase / s.backAt;  // the ankle's, of the pelvis
      return thighFor(ahead - hipAhead(phase), knee(phase));
    }
    const double peak = s.thighFront + s.swingOvershoot;
    if(phase < s.swingPeak)
      return hermite(s.thighBack, m_leave, peak, 0, (phase - s.backAt) / (s.swingPeak - s.backAt), s.swingPeak - s.backAt);
    return hermite(peak, 0, s.thighFront, m_strike, (phase - s.swingPeak) / (1 - s.swingPeak), 1 - s.swingPeak);
  }
  // The knee's bend: its least, its give as the foot takes the weight, its swing
  double knee(double phase) const
  {
    const Stride& s = m_s;
    return s.kneeLeast + s.kneeLoad * bump(phase, s.kneeLoadAt, s.kneeLoadWidth) + s.kneeSwing * bump(phase, s.kneeSwingAt, s.kneeSwingWidth);
  }
  // The shin's pitch forward of upright: the thigh's less the knee's bend
  double shin(double phase) const { return thigh(phase) - knee(phase); }
  // The foot's pitch (toes up +): down from the heel's strike to flat, flat, rolled up onto its toes until
  // it leaves the floor; through the swing it hangs from the shin, the ankle going from how it left the
  // floor to how the heel will strike, bent up between them so the toes clear the floor
  double foot(double phase) const
  {
    const Stride& s = m_s;
    if(phase < s.flatFrom)
      return s.heelStrike * (1 - ease(phase / s.flatFrom));
    if(phase < s.flatTo)
      return 0;
    if(phase < s.stance)
      return -s.pushOff * ease((phase - s.flatTo) / (s.stance - s.flatTo));
    const double swing   = (phase - s.stance) / (1 - s.stance);
    const double leaving = -s.pushOff - shin(s.stance);  // the ankle as the toes leave the floor
    const double landing = s.heelStrike - shin(1);       // and as the heel will strike
    return shin(phase) + leaving + (landing - leaving) * ease(swing / s.toesClear) + s.toeLift * std::sin(kPi * swing);
  }
  // How far the toes are bent up from the foot: flat on the floor while the heel is up, then
  // straightening through the start of the swing
  double toes(double phase) const
  {
    const Stride& s = m_s;
    if(phase < s.stance)
      return std::max(0.0, -foot(phase));
    return s.pushOff * (1 - ease((phase - s.stance) / (1 - s.stance) / s.toesBack));
  }

private:
  // The ankle's reach ahead of the hip joint with the thigh and the knee so, cm
  double reach(double thighDeg, double kneeDeg) const
  {
    return m_leg.thigh * std::sin(radians(thighDeg)) + m_leg.shin * std::sin(radians(thighDeg - kneeDeg));
  }
  // The thigh's pitch that puts the ankle `ahead` of the hip joint with the knee bent `kneeDeg`
  double thighFor(double ahead, double kneeDeg) const
  {
    const double k = radians(kneeDeg);
    const double a = m_leg.thigh + m_leg.shin * std::cos(k), b = -m_leg.shin * std::sin(k);
    return degrees(std::asin(std::clamp(ahead / std::sqrt(a * a + b * b), -1.0, 1.0)) - std::atan2(b, a));
  }
  // The hip joint's reach ahead of the pelvis as it turns with the cycle, at the leg's phase
  double hipAhead(double phase) const
  {
    const double turned = radians(-m_s.pelvisTurn * std::cos(kCycleAngle * (phase - 0.5 * m_side)));
    return -m_leg.hipAcross * std::sin(turned) + m_leg.hipAhead * std::cos(turned);
  }
  // A cubic Hermite curve from `from` to `to` over `u` 0 to 1, its slopes (a share of the cycle's) at the
  // ends over a span `span` of the cycle
  static double hermite(double from, double fromSlope, double to, double toSlope, double u, double span)
  {
    const double u2 = u * u, u3 = u2 * u;
    return (2 * u3 - 3 * u2 + 1) * from + (u3 - 2 * u2 + u) * fromSlope * span + (3 * u2 - 2 * u3) * to + (u3 - u2) * toSlope * span;
  }

  const Stride&       m_s;
  const GaitRig::Leg& m_leg;
  int                 m_side   = 0;
  double              m_start  = 0;  // the ankle's reach ahead of the pelvis as the heel strikes
  double              m_end    = 0;  // and as the thigh is furthest back
  double              m_leave  = 0;  // the thigh's slope into the swing
  double              m_strike = 0;  // and out of it, into the stance
};

// How far a run's body is off the floor at the cycle's `phase`, a share of its flight: a sine over the
// time neither foot is down (after either leaves the floor, before the other strikes)
double flightAt(const Stride& s, double phase)
{
  if(s.stance >= 0.5)
    return 0;
  const double since = std::fmod(fraction(phase), 0.5);
  return since < s.stance ? 0.0 : std::sin(kPi * (since - s.stance) / (0.5 - s.stance));
}

const Stride& strideOf(Gait gait)
{
  return gait == Gait::eRun ? kRun : kWalk;
}

const char* const kAxisNames[3] = {"x", "y", "z"};

}  // namespace

std::string_view gaitId(Gait gait)
{
  return kGaitIds[size_t(gait)];
}

std::string_view gaitLabel(Gait gait)
{
  return kGaitLabels[size_t(gait)];
}

std::optional<Gait> gaitOf(std::string_view id)
{
  for(size_t g = 0; g < kGaits; g++)
    if(kGaitIds[g] == id)
      return Gait(g);
  return std::nullopt;
}

double gaitCycle(Gait gait)
{
  return kGaitCycles[size_t(gait)];
}

GaitPose mixGaitPoses(const GaitPose& a, const GaitPose& b, double t)
{
  GaitPose out;
  for(size_t j = 0; j < kGaitJoints; j++)
    out.turns[j] = slerp(a.turns[j], b.turns[j], t);
  out.hipMove = a.hipMove + (b.hipMove - a.hipMove) * t;
  out.lift    = a.lift + (b.lift - a.lift) * t;
  return out;
}

std::optional<GaitRig> GaitRig::of(const PoseRig& rig)
{
  const SceneGraph&            scene = rig.scene();
  const std::vector<PoseBone>& bones = rig.bones();
  const auto                   depthOf = [&](int node) {
    int depth = 0;
    for(int p = scene.nodes[size_t(node)].parent; p >= 0; p = scene.nodes[size_t(p)].parent)
      depth++;
    return depth;
  };
  // each joint's bone: the shallowest of its kind and side (a limb's Bend, not its Twist below it)
  GaitRig out;
  out.m_rig = &rig;
  for(size_t i = 0; i < bones.size(); i++)
  {
    const PoseBone& pb = bones[i];
    if(pb.bone < 0 || size_t(pb.bone) >= scene.nodes.size() || !scene.nodes[size_t(pb.bone)].joint)
      continue;
    const rig::Name name = rig::parse(pb.name.empty() ? pb.id : pb.name);
    if(name.twist)
      continue;
    for(const Slot& slot : kSlots)
    {
      if(slot.slot != name.slot || slot.side != name.side)
        continue;
      int& kept = out.m_joints[size_t(slot.joint)].bone;
      if(kept < 0 || depthOf(pb.bone) < depthOf(bones[size_t(kept)].bone))
        kept = int(i);
    }
  }
  if(std::any_of(std::begin(kNeeded), std::end(kNeeded), [&](GaitJoint j) { return !out.has(j); }))
    return std::nullopt;

  for(size_t j = 0; j < kGaitJoints; j++)
  {
    Joint& joint = out.m_joints[j];
    if(joint.bone < 0)
      continue;
    const PoseBone&  pb = bones[size_t(joint.bone)];
    const JointData& d  = *scene.nodes[size_t(pb.bone)].joint;
    joint.center        = vec(d.center);
    joint.end           = vec(d.endPoint);
    for(int a = 0; a < 3; a++)
    {
      if(pb.axis(ChannelKind::eRotation, a))
        joint.rotations.push_back(a);
      if(GaitJoint(j) == GaitJoint::eHip && pb.axis(ChannelKind::eTranslation, a))
        joint.moves.push_back(a);
    }
    // the nearest gait joint above it, which comes before it (a rig that hangs one otherwise has it stand
    // from the figure)
    for(int p = scene.nodes[size_t(pb.bone)].parent; p >= 0 && joint.parent < 0; p = scene.nodes[size_t(p)].parent)
      for(size_t k = 0; k < j; k++)
        if(out.m_joints[k].bone >= 0 && bones[size_t(out.m_joints[k].bone)].bone == p)
        {
          joint.parent = int(k);
          break;
        }
  }
  out.m_hipHeight = 0.5 * (out.m_joints[size_t(GaitJoint::eThighL)].center.y + out.m_joints[size_t(GaitJoint::eThighR)].center.y);
  // each hinge's bend: of the channels it has, the one that turns it most nearly about the body's hinge
  // (a knee and the toes across the body, an elbow across its forearm and ahead), so a bend lands on that
  // channel alone; signed so it takes the shin back, the forearm forward and the toes up
  const auto hinge = [&](Joint& joint, const Vec3& along, const Vec3& across, const Vec3& toward) {
    const Quat& orient = bones[size_t(joint.bone)].orient;
    Vec3        best   = across;
    double      most   = -1;
    for(const int a : joint.rotations)
    {
      const Vec3 about = rotate(Vec3{a == 0 ? 1.0 : 0.0, a == 1 ? 1.0 : 0.0, a == 2 ? 1.0 : 0.0}, orient);
      if(const double fit = std::abs(dot(about, across)); fit > most)
      {
        most = fit;
        best = about;
      }
    }
    joint.hinge = dot(cross(best, along), toward) < 0 ? best * -1.0 : best;
  };
  for(int side = 0; side < 2; side++)
  {
    Joint&       shin = out.m_joints[size_t(kShin.of(side))];
    Joint&       foot = out.m_joints[size_t(kFoot.of(side))];
    Joint&       toes = out.m_joints[size_t(kToes.of(side))];
    hinge(shin, directionOr(foot.center - shin.center, kDown), kLeft, kAhead * -1.0);
    hinge(foot, directionOr((toes.bone >= 0 ? toes.center : foot.end) - foot.center, kAhead), kLeft, kUp);
    if(toes.bone >= 0)
      hinge(toes, directionOr(toes.end - toes.center, kAhead), kLeft, kUp);
    if(Joint& fore = out.m_joints[size_t(kForearm.of(side))]; fore.bone >= 0)
    {
      const Joint& hand    = out.m_joints[size_t(kHand.of(side))];
      const Vec3   forearm = directionOr((hand.bone >= 0 ? hand.center : fore.end) - fore.center, kDown);
      hinge(fore, forearm, directionOr(cross(forearm, kAhead), kLeft), kAhead);
    }
  }
  // each leg's lengths and where its hip joint stands about the pelvis's, for the stance's solve
  const Vec3 pelvis = out.m_joints[size_t(out.has(GaitJoint::ePelvis) ? GaitJoint::ePelvis : GaitJoint::eHip)].center;
  for(int side = 0; side < 2; side++)
  {
    const Vec3 hip = out.m_joints[size_t(kThigh.of(side))].center, knee = out.m_joints[size_t(kShin.of(side))].center;
    const Vec3 ankle         = out.m_joints[size_t(kFoot.of(side))].center;
    out.m_legs[size_t(side)] = {.thigh = length(knee - hip), .shin = length(ankle - knee), .hipAcross = hip.x - pelvis.x, .hipAhead = hip.z - pelvis.z};
  }
  // each foot's soles, on the floor at rest under its heel, its ball and its toes' tip
  for(int side = 0; side < 2; side++)
  {
    const Joint& foot  = out.m_joints[size_t(kFoot.of(side))];
    const Joint& toes  = out.m_joints[size_t(kToes.of(side))];
    const Vec3   ball  = toes.bone >= 0 ? toes.center : foot.end;
    const Vec3   flat{ball.x - foot.center.x, 0, ball.z - foot.center.z};
    const Vec3   reach = directionOr(flat, kAhead) * std::max(length(flat), kShortest);
    const Vec3   tip   = toes.bone >= 0 && length(toes.end - toes.center) > kShortest ? toes.end : ball + reach * kTipBeyondBall;
    Sole&        sole  = out.m_soles[size_t(side)];
    sole.heel          = Vec3{foot.center.x, 0, foot.center.z} - reach * kHeelBehind;
    sole.ball          = {ball.x, 0, ball.z};
    sole.tip           = {tip.x, 0, tip.z};
  }
  // what a cycle carries it: the left foot's travel behind the hip while it is flat on the floor
  for(const Gait gait : {Gait::eWalk, Gait::eRun})
  {
    const Stride& s             = strideOf(gait);
    const double  from          = out.positions(out.pose(gait, s.flatFrom))[size_t(GaitJoint::eFootL)].z;
    const double  to            = out.positions(out.pose(gait, s.flatTo))[size_t(GaitJoint::eFootL)].z;
    out.m_strides[size_t(gait)] = std::max(0.0, (from - to) / (s.flatTo - s.flatFrom));
  }
  return out;
}

GaitPose GaitRig::pose(Gait gait, double phase) const
{
  return gait == Gait::eIdle ? idlePose(fraction(phase)) : stridePose(gait, fraction(phase));
}

Quat GaitRig::worldTurn(const GaitPose& pose, GaitJoint joint) const
{
  const Joint& of = m_joints[size_t(joint)];
  return of.parent >= 0 ? worldTurn(pose, GaitJoint(of.parent)) * pose.turns[size_t(joint)] : pose.turns[size_t(joint)];
}

void GaitRig::bendHinge(GaitPose& pose, GaitJoint joint, double deg) const
{
  if(has(joint))
    pose.turns[size_t(joint)] = angleAxis(radians(deg), m_joints[size_t(joint)].hinge);
}

void GaitRig::turnInFigure(GaitPose& pose, GaitJoint joint, const Quat& world) const
{
  if(!has(joint))
    return;
  const Joint& of           = m_joints[size_t(joint)];
  pose.turns[size_t(joint)] = of.parent >= 0 ? (worldTurn(pose, GaitJoint(of.parent)).inverse() * world).normalized() : world;
}

void GaitRig::bendSpine(GaitPose& pose, double lean, double twist, double roll) const
{
  const double spines = double(std::count_if(std::begin(kSpine), std::end(kSpine), [&](GaitJoint j) { return has(j); }));
  for(const GaitJoint j : kSpine)
    if(has(j))
      pose.turns[size_t(j)] = turn(twist / spines) * tilt(roll / spines) * flex(-lean / spines);
  // the neck and head turned back by what the spine turned, so the head looks level and ahead
  const double above = double(std::count_if(std::begin(kNeckHead), std::end(kNeckHead), [&](GaitJoint j) { return has(j); }));
  for(const GaitJoint j : kNeckHead)
    if(has(j))
      pose.turns[size_t(j)] = turn(-twist / above) * tilt(-roll / above) * flex(lean * kHeadLevel / above);
}

void GaitRig::hangArms(GaitPose& pose, const std::array<double, 2>& swing, const std::array<double, 2>& elbow, double out) const
{
  for(int side = 0; side < 2; side++)
  {
    const GaitJoint upper = kUpperArm.of(side), fore = kForearm.of(side), collar = kCollar.of(side);
    if(!has(upper))
      continue;
    const Joint& arm  = m_joints[size_t(upper)];
    const Vec3   rest = directionOr((has(fore) ? m_joints[size_t(fore)].center : arm.end) - arm.center, kDown);
    // hung by the shortest turn from how it rests (a T, an A) to down and out from the body, then swung
    // forward about the shoulders' line, both in the chest's axes
    const Vec3      hung  = rotate(kDown, tilt(kSideSign[side] * out));
    const Quat      hang  = turnFromTo(rest, hung);
    const GaitJoint above = has(collar) ? collar : upper;
    const int       chestJoint = m_joints[size_t(above)].parent;
    const Quat      chest      = chestJoint >= 0 ? worldTurn(pose, GaitJoint(chestJoint)) : Quat{};
    // swung about the hung arm's own front and back (across it, level), so the swing needs no twist of it
    const Vec3 across = directionOr(cross(hung, kAhead), kLeft * -1.0);
    turnInFigure(pose, upper, chest * angleAxis(radians(swing[size_t(side)]), across) * hang);
    // the elbow bent forward in the hanging arm's axes
    if(has(fore))
      bendHinge(pose, fore, elbow[size_t(side)]);
  }
}

GaitPose GaitRig::stridePose(Gait gait, double phase) const
{
  const Stride& s = strideOf(gait);
  GaitPose      pose;
  const double  wave = std::cos(kCycleAngle * phase);  // 1 as the left heel strikes, -1 as the right's does
  // the body over the foot that is down, the pelvis turned to bring the leg forward and dropped on the side
  // whose leg swings
  pose.hipMove.x          = s.sway * std::sin(kCycleAngle * phase);
  const double pelvisTurn = -s.pelvisTurn * wave;
  const double pelvisDrop = s.pelvisDrop * std::sin(kCycleAngle * (phase + kDropLead));
  if(has(GaitJoint::ePelvis))
    pose.turns[size_t(GaitJoint::ePelvis)] = turn(pelvisTurn) * tilt(pelvisDrop);
  // each leg in its own phase; tilted so its foot stays where it was as the body sways
  const double under = -degrees(std::asin(std::clamp(pose.hipMove.x / std::max(m_hipHeight, kShortest), -1.0, 1.0)));
  for(int side = 0; side < 2; side++)
  {
    const LegCycle  leg(s, m_legs[size_t(side)], side);
    const double    legPhase = fraction(phase + 0.5 * side);
    const GaitJoint foot     = kFoot.of(side);
    turnInFigure(pose, kThigh.of(side), turn(pelvisTurn) * tilt(under) * flex(leg.thigh(legPhase)));
    bendHinge(pose, kShin.of(side), leg.knee(legPhase));
    // the foot level with the floor while it is down; through the swing it hangs from the shin, bent by its
    // ankle's own channel, wholly so mid-swing (a knee bent far turns the shin about its own tilted axis, and
    // a foot held level then would be twisted against its ankle's limits)
    turnInFigure(pose, foot, flex(leg.foot(legPhase)));
    if(legPhase >= s.stance)
    {
      const double swing = (legPhase - s.stance) / (1 - s.stance);
      const Quat   hung  = angleAxis(radians(leg.foot(legPhase) - leg.shin(legPhase)), m_joints[size_t(foot)].hinge);
      pose.turns[size_t(foot)] = slerp(pose.turns[size_t(foot)], hung, std::sin(kPi * swing));
    }
    bendHinge(pose, kToes.of(side), leg.toes(legPhase));
  }
  pose.lift = s.flight * flightAt(s, phase);
  // the chest turned against the pelvis, the arms swung against the legs
  bendSpine(pose, s.lean, s.chestTurn * wave, 0);
  const std::array<double, 2> forward{-wave, wave};  // each arm's: forward as the other side's leg is
  hangArms(pose, {s.armForward + s.armSwing * forward[0], s.armForward + s.armSwing * forward[1]},
           {s.elbow + s.elbowSwing * (0.5 + 0.5 * forward[0]), s.elbow + s.elbowSwing * (0.5 + 0.5 * forward[1])}, s.armOut);
  return pose;
}

GaitPose GaitRig::idlePose(double phase) const
{
  const Ease&  e      = kEase;
  GaitPose     pose;
  const double breath = std::sin(kCycleAngle * e.breaths * phase);  // 1 breathed in
  const double shift  = std::sin(kCycleAngle * phase);              // 1 its weight over its left foot
  pose.hipMove.x      = e.sway * shift;
  const double drop   = e.drop * shift;
  if(has(GaitJoint::ePelvis))
    pose.turns[size_t(GaitJoint::ePelvis)] = tilt(drop);
  const double under = -degrees(std::asin(std::clamp(pose.hipMove.x / std::max(m_hipHeight, kShortest), -1.0, 1.0)));
  for(int side = 0; side < 2; side++)
  {
    // the knee the weight leaves bent, its thigh forward so its foot stays down
    const double knee = e.knee + e.relax * std::max(0.0, -kSideSign[side] * shift);
    turnInFigure(pose, kThigh.of(side), tilt(under) * flex(knee * e.relaxedThigh));
    bendHinge(pose, kShin.of(side), knee);
    turnInFigure(pose, kFoot.of(side), Quat{});
    turnInFigure(pose, kToes.of(side), Quat{});
  }
  bendSpine(pose, e.lean, 0, -drop * e.upright);
  // a breath in straightens the upper spine and lifts the collars and the head
  for(const GaitJoint j : {GaitJoint::eSpine3, GaitJoint::eSpine4})
    if(has(j))
      pose.turns[size_t(j)] = pose.turns[size_t(j)] * flex(e.breath * breath);
  for(int side = 0; side < 2; side++)
    if(has(kCollar.of(side)))
      pose.turns[size_t(kCollar.of(side))] = tilt(kSideSign[side] * e.shrug * breath);
  if(has(GaitJoint::eHead))
    pose.turns[size_t(GaitJoint::eHead)] =
        pose.turns[size_t(GaitJoint::eHead)] * turn(e.look * std::sin(kCycleAngle * (phase + e.lookLead))) * flex(e.nod * breath);
  hangArms(pose, {e.armForward, e.armForward}, {e.elbow + e.elbowBreath * breath, e.elbow + e.elbowBreath * breath}, e.armOut);
  return pose;
}

std::array<Quat, kGaitJoints> GaitRig::worldTurns(const GaitPose& pose) const
{
  std::array<Quat, kGaitJoints> world{};
  for(size_t j = 0; j < kGaitJoints; j++)
  {
    const Joint& joint = m_joints[j];
    world[j]           = joint.parent >= 0 ? world[size_t(joint.parent)] * pose.turns[j] : pose.turns[j];
  }
  return world;
}

std::array<Vec3, kGaitJoints> GaitRig::positions(const GaitPose& pose) const
{
  const std::array<Quat, kGaitJoints> world = worldTurns(pose);
  std::array<Vec3, kGaitJoints>       at{};
  for(size_t j = 0; j < kGaitJoints; j++)
  {
    const Joint& joint = m_joints[j];
    if(joint.bone < 0)
      continue;
    // what hangs from no gait joint stands from the figure, the hip's move with it
    if(joint.parent < 0)
      at[j] = joint.center + pose.hipMove;
    else
    {
      const size_t p = size_t(joint.parent);
      at[j]          = at[p] + rotate(joint.center - m_joints[p].center, world[p]);
    }
  }
  return at;
}

double GaitRig::lowestSole(const GaitPose& pose) const
{
  const std::array<Quat, kGaitJoints> world = worldTurns(pose);
  const std::array<Vec3, kGaitJoints> at    = positions(pose);
  double                              low   = std::numeric_limits<double>::max();
  for(int side = 0; side < 2; side++)
  {
    const size_t foot = size_t(kFoot.of(side)), toes = size_t(kToes.of(side));
    const Sole&  sole = m_soles[size_t(side)];
    const auto   on   = [&](size_t j, const Vec3& point) { return at[j] + rotate(point - m_joints[j].center, world[j]); };
    low = std::min({low, on(foot, sole.heel).y, on(foot, sole.ball).y, on(m_joints[toes].bone >= 0 ? toes : foot, sole.tip).y});
  }
  return low;
}

GaitPose GaitRig::grounded(GaitPose pose) const
{
  pose.hipMove.y = 0;
  pose.hipMove.y = pose.lift - lowestSole(pose);
  return pose;
}

std::vector<ChannelValue> GaitRig::values(const GaitPose& pose, std::array<std::array<double, 3>, kGaitJoints>* previous) const
{
  std::vector<ChannelValue>    out;
  const std::vector<PoseBone>& bones = m_rig->bones();
  for(size_t j = 0; j < kGaitJoints; j++)
  {
    const Joint& joint = m_joints[j];
    if(joint.bone < 0)
      continue;
    const PoseBone&             pb     = bones[size_t(joint.bone)];
    const std::string&          name   = pb.name.empty() ? pb.id : pb.name;
    const std::array<double, 3> totals = m_rig->rotationTotals(pb, pose.turns[j], previous ? (*previous)[j] : std::array<double, 3>{});
    if(previous)
      (*previous)[j] = totals;
    // what formulas add to a channel stays theirs
    for(const int a : joint.rotations)
      out.push_back({name, ChannelKind::eRotation, kAxisNames[a], totals[size_t(a)] - pb.driven[size_t(ChannelKind::eRotation)][size_t(a)]});
    const double move[3] = {pose.hipMove.x, pose.hipMove.y, pose.hipMove.z};
    for(const int a : joint.moves)
      out.push_back({name, ChannelKind::eTranslation, kAxisNames[a], move[a] - pb.driven[size_t(ChannelKind::eTranslation)][size_t(a)]});
  }
  return out;
}

PoseClip GaitRig::clip(Gait gait, double fps) const
{
  const double                                   cycle = gaitCycle(gait);
  const int                                      keys  = std::max(2, int(std::lround(cycle * fps)));
  std::array<std::array<double, 3>, kGaitJoints> previous{};
  PoseClip                                       out;
  out.duration = float(cycle);
  for(int k = 0; k < keys; k++)
  {
    const float                     time   = float(cycle * k / keys);
    const std::vector<ChannelValue> values = this->values(grounded(pose(gait, double(k) / keys)), &previous);
    // the same channels each key, in the same order
    if(out.channels.empty())
      for(const ChannelValue& v : values)
      {
        PoseClip::Channel c;
        c.target.kind    = PresetTarget::Kind::eBone;
        c.target.bone    = v.bone;
        c.target.channel = v.kind;
        c.target.axis    = v.axis;
        out.channels.push_back(std::move(c));
      }
    for(size_t c = 0; c < values.size() && c < out.channels.size(); c++)
    {
      out.channels[c].times.push_back(time);
      out.channels[c].values.push_back(values[c].value);
      out.channels[c].held.push_back(false);
    }
  }
  // the loop's end its start, so it plays round without a seam
  for(PoseClip::Channel& c : out.channels)
  {
    c.times.push_back(float(cycle));
    c.values.push_back(c.values.front());
    c.held.push_back(false);
  }
  return out;
}

}  // namespace fv::pose
