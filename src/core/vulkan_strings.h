/* Copyright (c) 2018-2020, Arm Limited and Contributors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 the "License";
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
 */

#pragma once

#include <string>
#include <string_view>

#include <volk.h>

#include <spdlog/fmt/fmt.h>

namespace vulkr
{

std::string_view to_string(VkFormat format);
std::string_view to_string(VkPresentModeKHR present_mode);
std::string_view to_string(VkSurfaceTransformFlagBitsKHR transform_flag);
std::string to_string(VkSurfaceFormatKHR surface_format);
std::string_view to_string(VkCompositeAlphaFlagBitsKHR composite_alpha);
std::string_view to_string(VkImageUsageFlagBits image_usage);

} // namespace vulkr

namespace fmt
{

template <typename T>
struct vulkan_enum_formatter : formatter<std::string_view>
{
	template <typename FormatContext>
	auto format(T value, FormatContext &ctx) const
	{
		return formatter<std::string_view>::format(vulkr::to_string(value), ctx);
	}
};

template <>
struct formatter<::VkFormat> : vulkan_enum_formatter<::VkFormat>
{
};

template <>
struct formatter<::VkPresentModeKHR> : vulkan_enum_formatter<::VkPresentModeKHR>
{
};

template <>
struct formatter<::VkSurfaceTransformFlagBitsKHR> : vulkan_enum_formatter<::VkSurfaceTransformFlagBitsKHR>
{
};

template <>
struct formatter<::VkCompositeAlphaFlagBitsKHR> : vulkan_enum_formatter<::VkCompositeAlphaFlagBitsKHR>
{
};

template <>
struct formatter<::VkImageUsageFlagBits> : vulkan_enum_formatter<::VkImageUsageFlagBits>
{
};

template <>
struct formatter<::VkSurfaceFormatKHR> : formatter<std::string_view>
{
	template <typename FormatContext>
	auto format(const ::VkSurfaceFormatKHR &value, FormatContext &ctx) const
	{
		const std::string text = vulkr::to_string(value);
		return formatter<std::string_view>::format(text, ctx);
	}
};

} // namespace fmt
