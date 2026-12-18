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

#include "core/pipeline.h"
#include "rendering/pipeline_state.h"

#include <memory>
#include <utility>
#include <vector>

namespace vulkr
{

class Device;
class RenderPass;
class ShaderModule;

class GraphicsPipelineBuilder
{
public:
	struct Result
	{
		std::unique_ptr<GraphicsPipeline> pipeline;
		std::unique_ptr<GraphicsPipelineState> pipelineState;
	};

	GraphicsPipelineBuilder(Device &device, RenderPass &renderPass);

	GraphicsPipelineBuilder &shaders(const std::vector<ShaderModule> &shaderModules);
	GraphicsPipelineBuilder &descriptorSetLayouts(const std::vector<VkDescriptorSetLayout> &descriptorSetLayouts);
	GraphicsPipelineBuilder &pushConstantRanges(const std::vector<VkPushConstantRange> &pushConstantRanges);
	GraphicsPipelineBuilder &vertexInput(VertexInputState vertexInputState);
	GraphicsPipelineBuilder &viewport(VkExtent2D extent);
	GraphicsPipelineBuilder &rasterization(VkCullModeFlags cullMode);
	GraphicsPipelineBuilder &rasterization(RasterizationState rasterizationState);
	GraphicsPipelineBuilder &depthTest(bool depthTestEnabled);
	GraphicsPipelineBuilder &depthStencil(DepthStencilState depthStencilState);
	GraphicsPipelineBuilder &colorBlend(uint32_t attachmentCount);

	Result build();

private:
	Device &device;
	RenderPass &renderPass;
	const std::vector<ShaderModule> *m_shaderModules{ nullptr };
	const std::vector<VkDescriptorSetLayout> *m_descriptorSetLayouts{ nullptr };
	const std::vector<VkPushConstantRange> *m_pushConstantRanges{ nullptr };
	VertexInputState vertexInputState{};
	InputAssemblyState inputAssemblyState{ InputAssemblyState::triangleList() };
	ViewportState viewportState{};
	RasterizationState rasterizationState{ RasterizationState::defaults(VK_CULL_MODE_BACK_BIT) };
	MultisampleState multisampleState{ MultisampleState::disabled() };
	DepthStencilState depthStencilState{ DepthStencilState::defaults(true) };
	ColorBlendState colorBlendState{ ColorBlendState::forAttachments(0u) };
};

} // namespace vulkr
