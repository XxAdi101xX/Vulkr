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

#include "graphics_pipeline_builder.h"

#include "common/logger.h"
#include "core/device.h"
#include "core/pipeline.h"
#include "core/pipeline_layout.h"
#include "core/render_pass.h"
#include "rendering/shader_module.h"

namespace vulkr
{

GraphicsPipelineBuilder::GraphicsPipelineBuilder(Device &device, RenderPass &renderPass) :
	device{ device },
	renderPass{ renderPass }
{
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::shaders(const std::vector<ShaderModule> &shaderModules)
{
	m_shaderModules = &shaderModules;
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::descriptorSetLayouts(const std::vector<VkDescriptorSetLayout> &descriptorSetLayouts)
{
	m_descriptorSetLayouts = &descriptorSetLayouts;
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::pushConstantRanges(const std::vector<VkPushConstantRange> &pushConstantRanges)
{
	m_pushConstantRanges = &pushConstantRanges;
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::vertexInput(VertexInputState vertexInputState)
{
	this->vertexInputState = std::move(vertexInputState);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::viewport(VkExtent2D extent)
{
	viewportState = ViewportState::fromExtent(extent);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::rasterization(VkCullModeFlags cullMode)
{
	rasterizationState = RasterizationState::defaults(cullMode);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::rasterization(RasterizationState rasterizationState)
{
	this->rasterizationState = std::move(rasterizationState);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::depthTest(bool depthTestEnabled)
{
	depthStencilState = DepthStencilState::defaults(depthTestEnabled);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::depthStencil(DepthStencilState depthStencilState)
{
	this->depthStencilState = std::move(depthStencilState);
	return *this;
}

GraphicsPipelineBuilder &GraphicsPipelineBuilder::colorBlend(uint32_t attachmentCount)
{
	colorBlendState = ColorBlendState::forAttachments(attachmentCount);
	return *this;
}

GraphicsPipelineBuilder::Result GraphicsPipelineBuilder::build()
{
	VULKR_ASSERT(m_shaderModules != nullptr);
	VULKR_ASSERT(m_descriptorSetLayouts != nullptr);
	VULKR_ASSERT(m_pushConstantRanges != nullptr);

	std::unique_ptr<GraphicsPipelineState> pipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(device, *m_shaderModules, *m_descriptorSetLayouts, *m_pushConstantRanges),
		renderPass,
		std::move(vertexInputState),
		std::move(inputAssemblyState),
		std::move(viewportState),
		std::move(rasterizationState),
		std::move(multisampleState),
		std::move(depthStencilState),
		std::move(colorBlendState),
		std::vector<VkDynamicState>{});
	std::unique_ptr<GraphicsPipeline> pipeline = std::make_unique<GraphicsPipeline>(device, *pipelineState, nullptr);

	return Result{ std::move(pipeline), std::move(pipelineState) };
}

} // namespace vulkr
