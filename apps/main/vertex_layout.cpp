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

#include "vertex_layout.h"

#include <cstddef>

#include "rendering/gltf_loader.h"
#include "rendering/obj_loader.h"

namespace vulkr
{

VertexInputState createObjVertexInputState(bool includeColor)
{
	VertexInputState state{};

	VkVertexInputBindingDescription binding{};
	binding.binding = 0u;
	binding.stride = sizeof(VertexObj);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	state.bindingDescriptions.push_back(binding);

	state.attributeDescriptions =
	{
		{ 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, position) },
		{ 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, normal) },
	};
	if (includeColor)
	{
		state.attributeDescriptions.push_back({ 2u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, color) });
	}
	state.attributeDescriptions.push_back({ 3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(VertexObj, textureCoordinate) });
	return state;
}

VertexInputState createObjShadowVertexInputState()
{
	VertexInputState state{};

	VkVertexInputBindingDescription binding{};
	binding.binding = 0u;
	binding.stride = sizeof(VertexObj);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	state.bindingDescriptions.push_back(binding);
	state.attributeDescriptions.push_back({ 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(VertexObj, position) });
	return state;
}

VertexInputState createGltfVertexInputState()
{
	using GltfVertex = vulkr::gltf::SceneAsset::Vertex;

	VertexInputState state{};

	VkVertexInputBindingDescription binding{};
	binding.binding = 0u;
	binding.stride = sizeof(GltfVertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	state.bindingDescriptions.push_back(binding);

	state.attributeDescriptions =
	{
		{ 0u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GltfVertex, pos) },
		{ 1u, 0u, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GltfVertex, normal) },
		{ 2u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GltfVertex, uv0) },
		{ 3u, 0u, VK_FORMAT_R32G32_SFLOAT, offsetof(GltfVertex, uv1) },
		{ 4u, 0u, VK_FORMAT_R32G32B32A32_UINT, offsetof(GltfVertex, joint0) },
		{ 5u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(GltfVertex, weight0) },
		{ 6u, 0u, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(GltfVertex, color) },
	};
	return state;
}

} // namespace vulkr
