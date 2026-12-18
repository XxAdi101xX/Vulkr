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

#include "render_pass.h"
#include "rendering/subpass.h"

#include <memory>
#include <vector>

namespace vulkr
{

class Device;

class RenderPassBuilder
{
public:
	RenderPassBuilder() = default;

	uint32_t addColorAttachment(
		VkFormat format,
		VkImageLayout initialLayout,
		VkImageLayout finalLayout,
		VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_LOAD);

	uint32_t addDepthAttachment(
		VkFormat format,
		VkImageLayout initialLayout,
		VkImageLayout finalLayout,
		VkAttachmentStoreOp storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE);

	uint32_t addAttachment(const Attachment &attachment, VkImageLayout referenceLayout);

	void addSubpass(
		std::vector<uint32_t> colorAttachments = {},
		std::vector<uint32_t> depthStencilAttachments = {},
		std::vector<uint32_t> inputAttachments = {},
		std::vector<uint32_t> resolveAttachments = {},
		std::vector<uint32_t> preserveAttachments = {},
		VkPipelineBindPoint bindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
		VkSubpassDescriptionFlags descriptionFlags = 0u);

	void addSubpassDependency(const VkSubpassDependency2 &dependency);

	void setExternalSubpassDependencies(
		VkPipelineStageFlags2 firstSrcStageMask,
		VkAccessFlags2 firstSrcAccessMask,
		VkPipelineStageFlags2 firstDstStageMask,
		VkAccessFlags2 firstDstAccessMask);

	std::unique_ptr<RenderPass> build(Device &device) const;

private:
	VkAttachmentReference2 makeReference(uint32_t attachmentIndex) const;

	std::vector<Attachment> attachments;
	std::vector<VkImageLayout> referenceLayouts;
	std::vector<Subpass> subpasses;
	std::vector<VkSubpassDependency2> explicitDependencies;

	bool hasExternalDependencies{ false };
	VkPipelineStageFlags2 firstSrcStageMask{ 0u };
	VkAccessFlags2 firstSrcAccessMask{ 0u };
	VkPipelineStageFlags2 firstDstStageMask{ 0u };
	VkAccessFlags2 firstDstAccessMask{ 0u };
};

} // namespace vulkr
