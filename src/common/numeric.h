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

#include "logger.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace vulkr
{

namespace detail
{

template <std::floating_point T>
inline bool isIntegerInU32Range(T value)
{
	// UINT32_MAX + 1 is the exclusive bound because casting UINT32_MAX to float rounds up to 2^32, which
	// would let 2^32 pass an inclusive check and overflow the subsequent conversion.
	const T upperBound = static_cast<T>(static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) + 1u);
	return value >= T(0) && value < upperBound && std::trunc(value) == value;
}

} // namespace detail

/* Convert an engine-controlled numeric value to uint32_t.
 * The range check is a debug assertion only; release builds rely on the value already being bounded by
 * construction. Use to_u32_checked when the value originates from an asset, scene file, OS/window callback,
 * or other external source. */
template <std::integral T>
uint32_t to_u32(T value)
{
	VULKR_ASSERT(std::in_range<uint32_t>(value));
	return static_cast<uint32_t>(value);
}

template <std::floating_point T>
uint32_t to_u32(T value)
{
	VULKR_ASSERT(detail::isIntegerInU32Range(value));
	return static_cast<uint32_t>(value);
}

/* Checked narrowing conversion for externally controlled values.
 * Unlike to_u32, the check remains active in release builds and aborts with a diagnostic when the value would
 * overflow uint32_t, be negative, or (for floating-point inputs) not be an integer. */
template <std::integral T>
uint32_t to_u32_checked(T value)
{
	if (!std::in_range<uint32_t>(value))
	{
		if constexpr (std::signed_integral<T>)
		{
			LOGEANDABORT("to_u32_checked() failed: {} is outside the uint32_t range", static_cast<int64_t>(value));
		}
		else
		{
			LOGEANDABORT("to_u32_checked() failed: {} is outside the uint32_t range", static_cast<uint64_t>(value));
		}
	}
	return static_cast<uint32_t>(value);
}

template <std::floating_point T>
uint32_t to_u32_checked(T value)
{
	if (!detail::isIntegerInU32Range(value))
	{
		LOGEANDABORT("to_u32_checked() failed: {} is outside the uint32_t range or is not an integer", static_cast<double>(value));
	}
	return static_cast<uint32_t>(value);
}

/* Round x up to the next multiple of a. */
template <std::integral T>
constexpr T align_up(T x, size_t a) noexcept
{
	const T alignment = static_cast<T>(a);
	return static_cast<T>((x + (alignment - 1)) & ~(alignment - 1));
}

} // namespace vulkr
