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

#include <volk.h>

namespace vulkr
{

inline VkSemaphoreSubmitInfo makeSemaphoreSubmitInfo(VkSemaphore semaphore, VkPipelineStageFlags2 stageMask)
{
	VkSemaphoreSubmitInfo info{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	info.semaphore = semaphore;
	info.value = 0u; // ignored for binary semaphores
	info.stageMask = stageMask;
	info.deviceIndex = 0u;
	return info;
}

inline VkCommandBufferSubmitInfo makeCommandBufferSubmitInfo(VkCommandBuffer commandBuffer)
{
	VkCommandBufferSubmitInfo info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	info.commandBuffer = commandBuffer;
	info.deviceMask = 0u;
	return info;
}

inline VkSubmitInfo2 makeSubmitInfo(
	const VkSemaphoreSubmitInfo &wait,
	const VkCommandBufferSubmitInfo &commandBuffer,
	const VkSemaphoreSubmitInfo &signal)
{
	VkSubmitInfo2 info{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	info.waitSemaphoreInfoCount = 1u;
	info.pWaitSemaphoreInfos = &wait;
	info.commandBufferInfoCount = 1u;
	info.pCommandBufferInfos = &commandBuffer;
	info.signalSemaphoreInfoCount = 1u;
	info.pSignalSemaphoreInfos = &signal;
	return info;
}

inline VkImageSubresourceRange colorSubresourceRange()
{
	VkImageSubresourceRange range{};
	range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	range.levelCount = 1u;
	range.layerCount = 1u;
	return range;
}

} // namespace vulkr
