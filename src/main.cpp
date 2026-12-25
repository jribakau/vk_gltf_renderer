/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.  All rights reserved.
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
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */

// Figure Viewer's render process: a headless run of the renderer (renderer_run.hpp) that serves its frames
// to the app and is driven by it over a local protocol.

#include <algorithm>
#include <memory>
#include <string>

#include <nvapp/application.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/parameter_registry.hpp>

#include "frame_present.hpp"
#include "frame_stream.hpp"
#include "fv_host.hpp"
#include "fv_protocol.hpp"
#include "renderer.hpp"
#include "renderer_run.hpp"

namespace {

// The frames served over HTTP (frame_stream.hpp), as the command line asks for them
struct Stream
{
  bool        on         = false;
  uint32_t    port       = 7672;
  int         quality    = 92;
  bool        fullChroma = false;
  int         maxFps     = 60;
  bool        background = false;
  std::string token;
  // Made after the start-up parse; quality and chroma can be changed at runtime
  // (nvpro_set_parameters), which forwards them to it. Before it exists the callbacks no-op and the
  // values go into its create info.
  std::shared_ptr<FrameStream> element;
};

void registerParameters(nvutils::ParameterRegistry& registry, Stream& s)
{
  registry.add({"stream", "Headless only: serve the rendered frames over HTTP (MJPEG) for a host application"}, &s.on, true);
  registry.add({"streamPort", "Port for the --stream endpoint (1-65535)"}, &s.port);
  registry.add({.name            = "streamQuality",
                .help            = "JPEG quality of the --stream frames (1-100); changeable at runtime",
                .callbackSuccess = [&s](const nvutils::ParameterBase* const) {
                  if(s.element)
                    s.element->setQuality(s.quality);
                }},
               &s.quality);
  registry.add({.name = "streamFullChroma",
                .help = "Encode every --stream frame with 4:4:4 chroma instead of 4:2:0 (slower; for a still view that refines)",
                .callbackSuccess = [&s](const nvutils::ParameterBase* const) {
                  if(s.element)
                    s.element->setFullChroma(s.fullChroma);
                }},
               &s.fullChroma);
  // The host's window is in the background (Figure Viewer's Preferences › Idle in the background): the
  // loop keeps to a frame a second, a refining still included, until it is set back. Runtime only.
  registry.add({.name            = "streamBackground",
                .help            = "The host's window is in the background: a --stream run keeps to a frame a second (a refining still too) until it is cleared; changeable at runtime",
                .callbackSuccess = [&s](const nvutils::ParameterBase* const) {
                  if(s.element)
                    s.element->setBackground(s.background);
                }},
               &s.background);
  registry.add({"streamFps", "Frame-rate cap of a --stream run"}, &s.maxFps);
  // Figure Viewer: its UI talks to the --stream server directly (fv_protocol.hpp); the token keeps
  // other local processes and pages out.
  registry.add({"fvToken", "Token every --stream request must carry (?t=); empty: none"}, &s.token);
}

void addElements(nvapp::Application& app, GltfRenderer& renderer, nvutils::ParameterRegistry& registry, Stream& s)
{
  if(s.port == 0 || s.port > 65535)
  {
    LOGE("--streamPort %u is not a valid TCP port (1-65535); frames are not served.\n", unsigned(s.port));
    return;
  }
  GltfRenderer* r        = &renderer;
  auto          protocol = std::make_shared<FvProtocol>();
  // native presentation into the app's window (frame_present.hpp): it tells the stream when the
  // app shows frames itself, so the stream it needs is set once that exists
  auto streamRef = std::make_shared<std::weak_ptr<FrameStream>>();
  auto present   = std::make_shared<FramePresent>(FramePresentCreateInfo{
      .image       = [r] { return r->presentImage(); },
      .imageSize   = [r] { return r->renderSize(); },
      // with the hover's outline, which changes the image without a frame drawn
      .drawn       = [r] { return r->shownVersion(); },
      .refining    = [r] { return r->isRefiningStill(); },
      .takeInput   = [streamRef]() -> int64_t {
        auto fs = streamRef->lock();
        return fs ? fs->takeFrameInput() : 0;
      },
      .localViewer = [streamRef](bool local) {
        if(auto fs = streamRef->lock())
          fs->setLocalViewer(local);
      },
      .gpuMs       = [r] { return r->frameGpuMs(); },
      .hdr         = [r](const DisplayHdr& display) { return r->setDisplayHdr(display); },
      .imageFormat = [r] { return r->presentFormat(); },
  });
  // after the renderer, so the copy sees the frame it just rendered
  s.element = std::make_shared<FrameStream>(FrameStreamCreateInfo{
      .port      = uint16_t(s.port),
      .quality   = std::clamp(s.quality, 1, 100),
      .maxFps    = std::clamp(s.maxFps, 1, 240),
      .image     = [r] { return r->tonemappedImage(); },
      .imageSize = [r] { return r->renderSize(); },
      .refining  = [r] { return r->isRefiningStill(); },
      .drawn     = [r] { return r->drawnFrameCount(); },
      .still     = [r] { return r->isStill(); },
      .token     = s.token,
      .routes    = [protocol, present](httplib::Server& http, const std::atomic<bool>& running) {
        protocol->registerRoutes(http, running);
        present->registerRoutes(http);
      },
      .stopping  = [protocol] { protocol->stop(); },
      .refuseSize = [r, present](VkExtent2D size) { return r->refuseFrameSize(size, present->bytesPerPixel()); },
      .profile    = [r] { return r->frameProfileJson(); },
      .frameGpuMs = [r] { return r->frameGpuMs(); },
  });
  s.element->setFullChroma(s.fullChroma);
  app.addElement(s.element);
  *streamRef = s.element;
  // after the stream: its pacing and GPU wait come first, and it hands the image back in GENERAL
  app.addElement(present);
  // the Figure Viewer's scene, driven over the protocol the stream serves
  app.addElement(std::make_shared<FvHost>(r, protocol, &registry));
  r->setStreamHost(true);
}

}  // namespace

int main(int argc, char** argv)
{
  Stream stream;
  return runRenderer(argc, argv,
                     {
                         .registerParameters = [&stream](nvutils::ParameterRegistry& registry) { registerParameters(registry, stream); },
                         .parsed =
                             [&stream](GltfRenderer& renderer) {
                               if(stream.on)
                                 renderer.setEditable(true);
                             },
                         .addElements =
                             [&stream](nvapp::Application& app, GltfRenderer& renderer, nvutils::ParameterRegistry& registry) {
                               if(stream.on)
                                 addElements(app, renderer, registry, stream);
                             },
                     });
}
