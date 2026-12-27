// Dynamic strand hair's passes (hair_sim.h.slang), in the order 0 (with 4), 5, 1, 3, 2: pass 0, 3 and 5 a thread per
// simulated point, pass 1 a thread per simulated strand, pass 2 a thread per cage vertex, pass 4 one per node of the
// crowd's grid. Every buffer is HairPushConstant::hair's.

#include "hair_sim.h.slang"

[[vk::push_constant]]
ConstantBuffer<HairPushConstant> pc;

[shader("compute")]
[numthreads(HAIR_WORKGROUP, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
  const uint i = tid.x;
  if(i >= pc.count)
    return;
  HairBuffers* hb = pc.hair;
  if(pc.pass == 0u)
    hairPreparePoint(hb, i);
  else if(pc.pass == 1u)
  {
    const uint s = uint(hb->strands[i].leads.w);  // the list of those that are simulated
    if(hb->step.whole.x > 0.5f)
      hairStepWhole(hb, s);
    else
      hairStepStrand(hb, s);
  }
  else if(pc.pass == 3u)
    hairDrawPoint(hb, i);
  else if(pc.pass == 4u)
    hairCrowdClear(hb, i);
  else if(pc.pass == 5u)
    hairCrowdAdd(hb, i);
  else
    hb->out[i] = hb->step.whole.x > 0.5f ? hairFollowWhole(hb, i) : hairFollowVertex(hb, i);
}
