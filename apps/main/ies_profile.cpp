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

#include "ies_profile.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <sstream>

#include "common/logger.h"

namespace vulkr
{
namespace
{
std::string readIesFile(const std::string &filePath)
{
	std::ifstream file(filePath, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		return {};
	}
	const std::streamoff fileSize = file.tellg();
	if (fileSize <= 0)
	{
		return {};
	}
	std::string contents(static_cast<size_t>(fileSize), '\0');
	file.seekg(0, std::ios::beg);
	file.read(contents.data(), fileSize);
	return contents;
}

bool readNumbersAfterTilt(const std::string &contents, std::vector<double> &numbers)
{
	std::istringstream lines(contents);
	std::string line;
	bool foundTilt = false;
	while (std::getline(lines, line))
	{
		const size_t first = line.find_first_not_of(" \t\r");
		if (first == std::string::npos || line.compare(first, 5u, "TILT=") != 0)
		{
			continue;
		}
		std::istringstream tiltStream(line.substr(first + 5u));
		std::string tiltMode;
		tiltStream >> tiltMode;
		if (tiltMode != "NONE")
		{
			LOGW("IES profile uses TILT={} which is not supported", tiltMode);
			return false;
		}
		foundTilt = true;
		break;
	}
	if (!foundTilt)
	{
		return false;
	}

	// The photometric data begins after the header and may contain commas between values
	std::string remainder((std::istreambuf_iterator<char>(lines)), std::istreambuf_iterator<char>());
	std::replace(remainder.begin(), remainder.end(), ',', ' ');
	std::istringstream numberStream(remainder);
	double value = 0.0;
	while (numberStream >> value)
	{
		numbers.push_back(value);
	}
	return numbers.size() >= 13u;
}

bool findAngleBracket(const std::vector<float> &angles, float target, size_t &lower, size_t &upper, float &fraction)
{
	if (angles.empty())
	{
		return false;
	}
	if (target <= angles.front())
	{
		lower = upper = 0u;
		fraction = 0.0f;
		return true;
	}
	if (target >= angles.back())
	{
		lower = upper = angles.size() - 1u;
		fraction = 0.0f;
		return true;
	}
	const auto upperIt = std::upper_bound(angles.begin(), angles.end(), target);
	upper = static_cast<size_t>(upperIt - angles.begin());
	lower = upper - 1u;
	const float span = angles[upper] - angles[lower];
	fraction = span > 1e-6f ? (target - angles[lower]) / span : 0.0f;
	return true;
}
} // namespace

bool loadIesProfile(const std::string &filePath, std::vector<float> &lut)
{
	lut.clear();
	const std::string contents = readIesFile(filePath);
	if (contents.empty())
	{
		LOGW("Failed to read IES profile {}", filePath);
		return false;
	}

	std::vector<double> numbers;
	if (!readNumbersAfterTilt(contents, numbers))
	{
		LOGW("Failed to parse IES profile {}", filePath);
		return false;
	}

	const int verticalCount = static_cast<int>(std::lround(numbers[3]));
	const int horizontalCount = static_cast<int>(std::lround(numbers[4]));
	if (verticalCount <= 0 || horizontalCount <= 0 || verticalCount > 10000 || horizontalCount > 10000)
	{
		LOGW("IES profile {} has invalid angle counts ({} vertical, {} horizontal)", filePath, verticalCount, horizontalCount);
		return false;
	}

	const size_t verticalCountSize = static_cast<size_t>(verticalCount);
	const size_t horizontalCountSize = static_cast<size_t>(horizontalCount);
	const size_t verticalOffset = 13u;
	const size_t horizontalOffset = verticalOffset + verticalCountSize;
	const size_t candelaOffset = horizontalOffset + horizontalCountSize;
	if (numbers.size() < candelaOffset + verticalCountSize * horizontalCountSize)
	{
		LOGW("IES profile {} is missing photometric data", filePath);
		return false;
	}

	std::vector<float> verticalAngles(verticalCountSize);
	for (size_t i = 0u; i < verticalCountSize; ++i)
	{
		verticalAngles[i] = static_cast<float>(numbers[verticalOffset + i]);
	}
	std::vector<float> horizontalAngles(horizontalCountSize);
	for (size_t i = 0u; i < horizontalCountSize; ++i)
	{
		horizontalAngles[i] = static_cast<float>(numbers[horizontalOffset + i]);
	}

	std::vector<float> candela(verticalCountSize * horizontalCountSize);
	float maxCandela = 0.0f;
	for (size_t i = 0u; i < candela.size(); ++i)
	{
		candela[i] = std::max(0.0f, static_cast<float>(numbers[candelaOffset + i]));
		maxCandela = std::max(maxCandela, candela[i]);
	}
	if (maxCandela <= 0.0f)
	{
		LOGW("IES profile {} has no non-zero candela values", filePath);
		return false;
	}
	for (float &value : candela)
	{
		value /= maxCandela;
	}

	const float horizontalSpan = horizontalAngles.back() - horizontalAngles.front();
	const float verticalLimit = verticalAngles.back();
	const auto sampleCandela = [&](float verticalAngle, float horizontalAngle) -> float
	{
		if (verticalAngle > verticalLimit + 1e-4f && verticalLimit < 180.0f - 1e-3f)
		{
			return 0.0f;
		}

		float foldedHorizontal = horizontalAngles.front();
		if (horizontalSpan > 1e-4f)
		{
			const float relativeAngle = horizontalAngle - horizontalAngles.front();
			if (horizontalSpan < 360.0f - 1e-3f)
			{
				// Partial horizontal coverage is mirrored around its end planes
				const float period = 2.0f * horizontalSpan;
				float wrapped = std::fmod(relativeAngle, period);
				if (wrapped < 0.0f)
				{
					wrapped += period;
				}
				if (wrapped > horizontalSpan)
				{
					wrapped = period - wrapped;
				}
				foldedHorizontal += wrapped;
			}
			else
			{
				float wrapped = std::fmod(relativeAngle, horizontalSpan);
				if (wrapped < 0.0f)
				{
					wrapped += horizontalSpan;
				}
				foldedHorizontal += wrapped;
			}
		}

		size_t v0 = 0u;
		size_t v1 = 0u;
		float fv = 0.0f;
		size_t h0 = 0u;
		size_t h1 = 0u;
		float fh = 0.0f;
		const float clampedVertical = std::clamp(verticalAngle, verticalAngles.front(), verticalAngles.back());
		findAngleBracket(verticalAngles, clampedVertical, v0, v1, fv);
		findAngleBracket(horizontalAngles, foldedHorizontal, h0, h1, fh);

		const float c00 = candela[h0 * verticalCountSize + v0];
		const float c01 = candela[h0 * verticalCountSize + v1];
		const float c10 = candela[h1 * verticalCountSize + v0];
		const float c11 = candela[h1 * verticalCountSize + v1];
		const float lowerRow = c00 + (c01 - c00) * fv;
		const float upperRow = c10 + (c11 - c10) * fv;
		return lowerRow + (upperRow - lowerRow) * fh;
	};

	lut.assign(iesProfileSampleCount, 0.0f);
	float lutMax = 0.0f;
	for (uint32_t row = 0u; row < iesProfileResolutionVertical; ++row)
	{
		const float verticalAngle = 180.0f * static_cast<float>(row) / static_cast<float>(iesProfileResolutionVertical - 1u);
		for (uint32_t column = 0u; column < iesProfileResolutionHorizontal; ++column)
		{
			const float horizontalAngle = 360.0f * static_cast<float>(column) / static_cast<float>(iesProfileResolutionHorizontal);
			const float value = sampleCandela(verticalAngle, horizontalAngle);
			lut[static_cast<size_t>(row) * iesProfileResolutionHorizontal + column] = value;
			lutMax = std::max(lutMax, value);
		}
	}
	if (lutMax <= 0.0f)
	{
		LOGW("IES profile {} resampled to zero", filePath);
		lut.clear();
		return false;
	}
	for (float &value : lut)
	{
		value /= lutMax;
	}
	return true;
}

} // namespace vulkr
