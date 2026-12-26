#pragma once

#include <chrono>
#include <vector>

#include <nvvk/resources.hpp>

#include "exposure_adapt.hpp"
#include "resources.hpp"
#include "settings_registry.hpp"

//-------------------------------------------------------------------------------------------------------
// ExposureAdapt
//
// Exposure that adapts to the view (tmAdapt, the host's tonemap.adapt, a camera's; or play mode's eye,
// setEye; the arithmetic and its tunings in src/exposure_adapt.hpp). Each frame the tone mapper's histogram of the image it takes
// goes into a slot of a host-visible buffer, a slot per frame in flight; at a later frame's start,
// once the application has waited for the frame that filled it, the slot is read, and the
// adaptation eases toward what it asks for. It is a factor on the host's exposure,
// Resources::exposureAdapt, which Resources::shownTonemapper applies: the tone mapper, the HDR image,
// the still's adaptive stop and its denoiser's threshold, local exposure, an .exr and the pixel
// readout take the exposure as adapted, and the path tracer's firefly clamps follow it.
//
//   exposureAdapt.update(resources);                          // a frame's start, before the trace
//   exposureAdapt.cmdMeter(cmd, resources, image, out, size);  // in runTonemapPass, before the lens
//
// Off, the factor is 1, nothing is metered and nothing is allocated; on again, its first reading is
// taken at once rather than eased into.
//-------------------------------------------------------------------------------------------------------
class ExposureAdapt
{
public:
  void registerParameters(SettingsRegistry* settings);
  void deinit(Resources& resources);

  bool on() const { return m_on != 0 || m_eye; }
  // Play mode's eye: while on, the view adapts as the eye of the one who walks there does
  // (exposure_adapt::kEye), whatever tmAdapt says
  void setEye(bool eye) { m_eye = eye; }
  exposure_adapt::Tuning tuning() const
  {
    if(m_eye)
      return exposure_adapt::kEye;
    exposure_adapt::Tuning camera = exposure_adapt::kCamera;
    camera.mostUp                 = m_mostUp;
    return camera;
  }

  // A frame's start, before anything reads the exposure: Resources::exposureAdapt
  void update(Resources& resources);

  // The histogram of `image`, the tone mapper's input before the lens, bloom and local exposure, into
  // this frame's slot; `out` the tone mapper's output, which its passes' descriptors name
  void cmdMeter(VkCommandBuffer cmd, Resources& resources, const VkDescriptorImageInfo& image, const VkDescriptorImageInfo& out, VkExtent2D size);

  // The next frame is another shot (GltfRenderer::cameraCut): the frames already metered are of the last
  // one, and the first reading of the new one is taken at once. It comes a frame in flight or two later.
  void cut();

  // The stops the exposure is opened by now (closed: negative)
  float stops() const { return m_state.stops; }

private:
  struct Slot
  {
    bool  metered  = false;
    float exposure = 1.0F;   // the host's, shown, when it was metered: the bins' range follows it
    bool  eye      = false;  // and whose range it was
  };

  int                                   m_on     = 0;
  bool                                  m_eye    = false;
  float                                 m_mostUp = exposure_adapt::kCamera.mostUp;  // tmAdaptUp
  nvvk::Buffer                          m_readback;
  std::vector<Slot>                     m_slots;
  exposure_adapt::State                 m_state;
  std::chrono::steady_clock::time_point m_last{};
};
