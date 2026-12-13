/* Copyright (c) 2020 Adithya Venkatarao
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

#include "common/vulkan_common.h"

namespace vulkr
{

class CommandPool;
class Device;
class Queue;
class Buffer;
class Image;
class RenderPass;
class Framebuffer;
class Subpass;

/* Describes a layout transition of one image, including the stage and access scopes that bracket it */
VkImageMemoryBarrier2 imageMemoryBarrier(
	VkImage image,
	const VkImageSubresourceRange &subresourceRange,
	VkImageLayout oldLayout,
	VkImageLayout newLayout,
	VkPipelineStageFlags2 srcStageMask,
	VkAccessFlags2 srcAccessMask,
	VkPipelineStageFlags2 dstStageMask,
	VkAccessFlags2 dstAccessMask,
	uint32_t srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
	uint32_t dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED);

class CommandBuffer
{
public:
	enum class State
	{
		Invalid,
		Initial,
		Recording,
		Executable,
	};

	CommandBuffer(CommandPool &commandPool, VkCommandBufferLevel level);
	~CommandBuffer();

	CommandBuffer(const CommandBuffer &) = delete;
	CommandBuffer(CommandBuffer &&) = delete;
	CommandBuffer &operator=(const CommandBuffer &) = delete;
	CommandBuffer &operator=(CommandBuffer &&) = delete;

	Device &getDevice();

	const VkCommandBuffer &getHandle() const;

	const VkCommandBufferLevel getLevel() const;

	bool isRecording() const;

	void begin(VkCommandBufferUsageFlags flags, CommandBuffer *primary_cmd_buf = nullptr);

	void end();

	void beginRenderPass(RenderPass &renderPass, Framebuffer &framebuffer, const VkExtent2D extent, const std::vector<VkClearValue> &clearValues, VkSubpassContents subpassContents = VK_SUBPASS_CONTENTS_INLINE);

	void endRenderPass();

	void reset();

	/* Submits the ended command buffer to the queue and waits until the queue is idle */
	void submitAndWait(Queue &queue, VkFence fence = VK_NULL_HANDLE);

	/* Inserts a global memory barrier */
	void memoryBarrier(VkPipelineStageFlags2 srcStageMask, VkAccessFlags2 srcAccessMask, VkPipelineStageFlags2 dstStageMask, VkAccessFlags2 dstAccessMask);

	/* Transitions one image between layouts and synchronizes the accesses on either side */
	void imageBarrier(
		VkImage image,
		const VkImageSubresourceRange &subresourceRange,
		VkImageLayout oldLayout,
		VkImageLayout newLayout,
		VkPipelineStageFlags2 srcStageMask,
		VkAccessFlags2 srcAccessMask,
		VkPipelineStageFlags2 dstStageMask,
		VkAccessFlags2 dstAccessMask);

	/* Submits several image barriers in one pipeline barrier call */
	void imageBarriers(const std::vector<VkImageMemoryBarrier2> &barriers);

	/* Records a buffer-to-buffer copy into the command buffer */
	void copyBuffer(const Buffer &srcBuffer, const Buffer &dstBuffer, VkDeviceSize size);

	/* Records a buffer-to-image copy into the command buffer; the image must already be in the transfer destination layout */
	void copyBufferToImage(const Buffer &srcBuffer, const Image &dstImage, uint32_t width, uint32_t height);
private:
	VkCommandBuffer handle{ VK_NULL_HANDLE };

	State state{ State::Initial };

	CommandPool &commandPool;

	const VkCommandBufferLevel level;

	uint32_t maxPushConstantsSize;

	//std::vector<uint8_t> stored_push_constants;

	//VkExtent2D last_framebuffer_extent{};

	//VkExtent2D last_render_area_extent{};
};

} // namespace vulkr