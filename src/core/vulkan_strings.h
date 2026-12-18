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

#include <volk.h>

namespace vulkr
{

std::string to_string(VkFormat format);
std::string to_string(VkPresentModeKHR present_mode);
std::string to_string(VkSurfaceTransformFlagBitsKHR transform_flag);
std::string to_string(VkSurfaceFormatKHR surface_format);
std::string to_string(VkCompositeAlphaFlagBitsKHR composite_alpha);
std::string to_string(VkImageUsageFlagBits image_usage);

} // namespace vulkr
