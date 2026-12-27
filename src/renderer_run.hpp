/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// One run of the renderer, from the command line to the last frame: the parameters, the Vulkan device,
// the application and its elements. Two programs share it. Figure Viewer's render process (main.cpp) is
// headless and driven over a protocol; the game (its own repository) opens a window and drives the
// renderer from C++. What only one of them has goes in through RendererRunInfo.

#include <functional>
#include <string>
#include <vector>

namespace nvapp {
class Application;
}
namespace nvutils {
class ParameterRegistry;
}
class GltfRenderer;

struct RendererRunInfo
{
  // The window's title, and the application's name in the log; empty: the executable's
  std::string name;
  // Opens a window unless --headless is given; off, the run is always headless
  bool windowed = false;
  // Requested anisotropy for trilinear material maps, applied when a scene's samplers are built.
  float materialAnisotropy = 1.0F;
  // Arguments that stand before the command line's own, which win: the program's defaults ("--name", "value")
  std::vector<std::string> defaults;
  // The program's own parameters, before the command line is read
  std::function<void(nvutils::ParameterRegistry& registry)> registerParameters;
  // The command line is read; there is no device yet
  std::function<void(GltfRenderer& renderer)> parsed;
  // The renderer is attached: the place for the program's own elements, before any scene loads
  std::function<void(nvapp::Application& app, GltfRenderer& renderer, nvutils::ParameterRegistry& registry)> addElements;
  // The start-up scene, if any, and the environment are in: the last call before the first frame
  std::function<void(GltfRenderer& renderer)> ready;
};

// Runs until the last frame or the window's close; the process's exit code
int runRenderer(int argc, char** argv, const RendererRunInfo& info);
