/* Copyright (c) 2026 Adithya Venkatarao
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vulkr
{

// Resolution of the resampled IES photometric LUT. Must match IES_PROFILE_VERTICAL_SAMPLES and
// IES_PROFILE_HORIZONTAL_SAMPLES in shaders/lighting.glsl.
inline constexpr uint32_t iesProfileResolutionVertical = 128u;
inline constexpr uint32_t iesProfileResolutionHorizontal = 128u;
inline constexpr uint32_t iesProfileSampleCount = iesProfileResolutionVertical * iesProfileResolutionHorizontal;

// Parses an IES LM-63 file (TILT=NONE) and resamples its normalized photometric distribution into a
// row-major vertical x horizontal LUT covering 0-180 degrees and 0-360 degrees. The peak value is 1.
bool loadIesProfile(const std::string &filePath, std::vector<float> &lut);

} // namespace vulkr
