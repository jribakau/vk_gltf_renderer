/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, Figure Viewer contributors.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

//-------------------------------------------------------------------------------------------------------
// GiSchedule: which of the rasterizer's probes a frame updates (gi_probes.h.slang), worked out on the
// host from where the eye is. A probe that has just come into its cascade knows nothing, so those go
// first, the widest cascade's before the rest: it covers the others' ground until theirs are done.
// What is left of the frame's share goes round the probes that do know, the finest cascade's most often.
//
// The grid's own arithmetic is the shader header's; the caller passes each cascade's window (its lowest
// grid point), and this keeps the ones the probes were last placed for. No Vulkan (unit-tested).
//-------------------------------------------------------------------------------------------------------
class GiSchedule
{
public:
  using Window = std::array<int, 3>;

  GiSchedule(int cascades, int nx, int ny, int nz)
      : m_size{nx, ny, nz}
      , m_probes(nx * ny * nz)
      , m_windows(size_t(cascades))
      , m_fresh(size_t(cascades))
      , m_cursor(size_t(cascades))
  {
    clear();
  }

  // Nothing is known any more: every probe is to be updated
  void clear()
  {
    m_placed = false;
    for(size_t c = 0; c < m_fresh.size(); c++)
    {
      m_fresh[c].assign(size_t(m_probes), 1);
      m_cursor[c] = 0;
    }
  }

  // The places in the table (cascade by cascade) of up to `budget` probes to update, none twice, with the
  // cascades' windows at `windows`
  void next(const std::vector<Window>& windows, int budget, std::vector<uint32_t>& out)
  {
    out.clear();
    const int cascades = int(m_windows.size());
    if(m_placed)
      for(int c = 0; c < cascades; c++)
        if(windows[size_t(c)] != m_windows[size_t(c)])
          moved(c, windows[size_t(c)]);
    m_windows = windows;
    m_placed  = true;

    // new ones, but for a quarter of the budget: the rest must not stand still while the eye runs
    const int forNew = budget - budget / 4;
    for(int c = cascades - 1; c >= 0; c--)
    {
      std::vector<uint8_t>& fresh = m_fresh[size_t(c)];
      for(int i = 0; i < m_probes && int(out.size()) < forNew; i++)
        if(fresh[size_t(i)] == 1)
        {
          fresh[size_t(i)] = 2;  // in this frame's list
          out.push_back(uint32_t(c * m_probes + i));
        }
    }

    // round the others: half to the finest cascade, half of the rest to the next, the last two alike
    int left = budget - int(out.size());
    for(int c = 0; c < cascades && left > 0; c++)
    {
      const int             share = c + 1 < cascades ? (left + 1) / 2 : left;
      std::vector<uint8_t>& fresh = m_fresh[size_t(c)];
      int                   given = 0;
      for(int step = 0; step < m_probes && given < share; step++)
      {
        const int i = m_cursor[size_t(c)];
        m_cursor[size_t(c)] = (i + 1) % m_probes;
        if(fresh[size_t(i)] == 2)
          continue;  // in the list
        fresh[size_t(i)] = 0;
        out.push_back(uint32_t(c * m_probes + i));
        given++;
      }
      left -= given;
    }
    for(std::vector<uint8_t>& fresh : m_fresh)
      std::replace(fresh.begin(), fresh.end(), uint8_t(2), uint8_t(0));
  }

  int waiting() const
  {
    size_t n = 0;
    for(const std::vector<uint8_t>& fresh : m_fresh)
      n += size_t(std::count(fresh.begin(), fresh.end(), uint8_t(1)));
    return int(n);
  }

private:
  static int wrap(int i, int n) { return ((i % n) + n) % n; }

  // Cascade `c`'s window goes to `to`: the probes whose place now stands for another point are new
  void moved(int c, const Window& to)
  {
    const Window& from = m_windows[size_t(c)];
    const auto    point = [&](int slot, int first, int n) { return first + wrap(slot - first, n); };
    std::array<std::vector<uint8_t>, 3> other;
    for(size_t a = 0; a < 3; a++)
      for(int s = 0; s < m_size[a]; s++)
        other[a].push_back(point(s, from[a], m_size[a]) != point(s, to[a], m_size[a]) ? 1 : 0);
    for(int i = 0; i < m_probes; i++)
      if(other[0][size_t(i % m_size[0])] || other[1][size_t(i / m_size[0] % m_size[1])] || other[2][size_t(i / (m_size[0] * m_size[1]))])
        m_fresh[size_t(c)][size_t(i)] = 1;
  }

  std::array<int, 3>                m_size;
  int                               m_probes;
  std::vector<Window>               m_windows;
  std::vector<std::vector<uint8_t>> m_fresh;   // a cascade's probes: 1 knows nothing of where it stands
  std::vector<int>                  m_cursor;  // a cascade's next probe in the round
  bool                              m_placed = false;
};
