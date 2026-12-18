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

#include "render_pass_builder.h"

#include "common/logger.h"
#include "device.h"

namespace vulkr
{

uint32_t RenderPassBuilder::addColorAttachment(VkFormat format, VkImageLayout initialLayout, VkImageLayout finalLayout, VkAttachmentLoadOp loadOp)
{
	return addAttachment(Attachment::color(format, initialLayout, finalLayout, loadOp), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
}

uint32_t RenderPassBuilder::addDepthAttachment(VkFormat format, VkImageLayout initialLayout, VkImageLayout finalLayout, VkAttachmentStoreOp storeOp)
{
	return addAttachment(Attachment::depth(format, initialLayout, finalLayout, storeOp), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
}

uint32_t RenderPassBuilder::addAttachment(const Attachment &attachment, VkImageLayout referenceLayout)
{
	const uint32_t index = static_cast<uint32_t>(attachments.size());
	attachments.push_back(attachment);
	referenceLayouts.push_back(referenceLayout);
	return index;
}

VkAttachmentReference2 RenderPassBuilder::makeReference(uint32_t attachmentIndex) const
{
	VULKR_ASSERT(attachmentIndex < referenceLayouts.size());

	VkAttachmentReference2 reference{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	reference.attachment = attachmentIndex;
	reference.layout = referenceLayouts[attachmentIndex];
	return reference;
}

void RenderPassBuilder::addSubpass(
	std::vector<uint32_t> colorAttachments,
	std::vector<uint32_t> depthStencilAttachments,
	std::vector<uint32_t> inputAttachments,
	std::vector<uint32_t> resolveAttachments,
	std::vector<uint32_t> preserveAttachments,
	VkPipelineBindPoint bindPoint,
	VkSubpassDescriptionFlags descriptionFlags)
{
	auto toReferences = [this](const std::vector<uint32_t> &indices)
	{
		std::vector<VkAttachmentReference2> references;
		references.reserve(indices.size());
		for (const uint32_t index : indices)
		{
			references.push_back(makeReference(index));
		}
		return references;
	};

	subpasses.emplace_back(
		toReferences(inputAttachments),
		toReferences(colorAttachments),
		toReferences(resolveAttachments),
		toReferences(depthStencilAttachments),
		std::move(preserveAttachments),
		bindPoint,
		descriptionFlags);
}

void RenderPassBuilder::addSubpassDependency(const VkSubpassDependency2 &dependency)
{
	explicitDependencies.push_back(dependency);
}

void RenderPassBuilder::setExternalSubpassDependencies(
	VkPipelineStageFlags2 firstSrcStageMask,
	VkAccessFlags2 firstSrcAccessMask,
	VkPipelineStageFlags2 firstDstStageMask,
	VkAccessFlags2 firstDstAccessMask)
{
	this->firstSrcStageMask = firstSrcStageMask;
	this->firstSrcAccessMask = firstSrcAccessMask;
	this->firstDstStageMask = firstDstStageMask;
	this->firstDstAccessMask = firstDstAccessMask;
	hasExternalDependencies = true;
}

std::unique_ptr<RenderPass> RenderPassBuilder::build(Device &device) const
{
	std::vector<VkSubpassDependency2> dependencies = explicitDependencies;

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	if (hasExternalDependencies)
	{
		firstBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		firstBarrier.srcStageMask = firstSrcStageMask;
		firstBarrier.srcAccessMask = firstSrcAccessMask;
		firstBarrier.dstStageMask = firstDstStageMask;
		firstBarrier.dstAccessMask = firstDstAccessMask;

		lastBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
		lastBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		lastBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		lastBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
		lastBarrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;

		VkSubpassDependency2 incoming{ VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2 };
		incoming.pNext = &firstBarrier;
		incoming.srcSubpass = VK_SUBPASS_EXTERNAL;
		incoming.dstSubpass = 0u;
		incoming.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

		VkSubpassDependency2 outgoing{ VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2 };
		outgoing.pNext = &lastBarrier;
		outgoing.srcSubpass = 0u;
		outgoing.dstSubpass = VK_SUBPASS_EXTERNAL;
		outgoing.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

		dependencies.push_back(incoming);
		dependencies.push_back(outgoing);
	}

	return std::make_unique<RenderPass>(device, attachments, subpasses, dependencies);
}

} // namespace vulkr
