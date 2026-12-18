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

#include "subpass.h"

namespace vulkr
{

Subpass::Subpass(
	std::vector<VkAttachmentReference2> inputAttachments,
	std::vector<VkAttachmentReference2> colorAttachments,
	std::vector<VkAttachmentReference2> resolveAttachments,
	std::vector<VkAttachmentReference2> depthStencilAttachments,
	std::vector<uint32_t> preserveAttachments,
	VkPipelineBindPoint bindPoint,
	VkSubpassDescriptionFlags descriptionFlags) :
	inputAttachments{ std::move(inputAttachments) },
	colorAttachments{ std::move(colorAttachments) },
	resolveAttachments{ std::move(resolveAttachments) },
	depthStencilAttachments{ std::move(depthStencilAttachments) },
	preserveAttachments{ std::move(preserveAttachments) },
	bindPoint{ bindPoint },
	descriptionFlags{ descriptionFlags }
{
}

const std::vector<VkAttachmentReference2> &Subpass::getInputAttachments() const
{
	return inputAttachments;
}

const std::vector<VkAttachmentReference2> &Subpass::getColorAttachments() const
{
	return colorAttachments;
}

const std::vector<VkAttachmentReference2> &Subpass::getResolveAttachments() const
{
	return resolveAttachments;
}

const std::vector<VkAttachmentReference2> &Subpass::getDepthStencilAttachments() const
{
	return depthStencilAttachments;
}

const std::vector<uint32_t> &Subpass::getPreserveAttachments() const
{
	return preserveAttachments;
}

VkPipelineBindPoint Subpass::getBindPoint() const
{
	return bindPoint;
}

VkSubpassDescriptionFlags Subpass::getDescriptionFlags() const
{
	return descriptionFlags;
}

} // namespace vulkr