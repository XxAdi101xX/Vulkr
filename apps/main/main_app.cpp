/* Copyright (c) 2023 Adithya Venkatarao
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

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "main_app.h"
#include "ies_profile.h"
#include "platform/platform.h"

#include "core/debug_util.h"
#include "core/pipeline_layout.h"
#include "core/vulkan_formats.h"
#include "rendering/shader_module.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <utility>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glaze/json.hpp>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

namespace
{
VkInstance g_instanceHandle{ VK_NULL_HANDLE };

PFN_vkVoidFunction loadFunction(const char *function_name, void *user_data)
{
	return vkGetInstanceProcAddr(g_instanceHandle, function_name);
}

VkSemaphoreSubmitInfo semaphoreSubmitInfo(VkSemaphore semaphore, VkPipelineStageFlags2 stageMask)
{
	VkSemaphoreSubmitInfo info{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	info.pNext = nullptr;
	info.semaphore = semaphore;
	info.value = 0u; // ignored for binary semaphores
	info.stageMask = stageMask;
	info.deviceIndex = 0u;
	return info;
}

VkCommandBufferSubmitInfo commandBufferSubmitInfo(VkCommandBuffer commandBuffer)
{
	VkCommandBufferSubmitInfo info{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	info.pNext = nullptr;
	info.commandBuffer = commandBuffer;
	info.deviceMask = 0u;
	return info;
}

VkSubmitInfo2 submitInfo(const VkSemaphoreSubmitInfo &wait, const VkCommandBufferSubmitInfo &commandBuffer, const VkSemaphoreSubmitInfo &signal)
{
	VkSubmitInfo2 info{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	info.pNext = nullptr;
	info.flags = 0u;
	info.waitSemaphoreInfoCount = 1u;
	info.pWaitSemaphoreInfos = &wait;
	info.commandBufferInfoCount = 1u;
	info.pCommandBufferInfos = &commandBuffer;
	info.signalSemaphoreInfoCount = 1u;
	info.pSignalSemaphoreInfos = &signal;
	return info;
}

VkImageSubresourceRange colorSubresourceRange()
{
	VkImageSubresourceRange range{};
	range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	range.baseMipLevel = 0u;
	range.levelCount = 1u;
	range.baseArrayLayer = 0u;
	range.layerCount = 1u;
	return range;
}

vulkr::Attachment createColorAttachment(VkFormat format, VkImageLayout initialLayout, VkImageLayout finalLayout, VkAttachmentLoadOp loadOp)
{
	vulkr::Attachment attachment{};
	attachment.format = format;
	attachment.samples = VK_SAMPLE_COUNT_1_BIT;
	attachment.loadOp = loadOp;
	attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	attachment.initialLayout = initialLayout;
	attachment.finalLayout = finalLayout;
	return attachment;
}

vulkr::Attachment createDepthAttachment(VkFormat format, VkImageLayout initialLayout, VkImageLayout finalLayout)
{
	vulkr::Attachment attachment{};
	attachment.format = format;
	attachment.samples = VK_SAMPLE_COUNT_1_BIT;
	attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	attachment.initialLayout = initialLayout;
	attachment.finalLayout = finalLayout;
	return attachment;
}

VkAttachmentReference2 attachmentReference(uint32_t attachment, VkImageLayout layout)
{
	VkAttachmentReference2 reference{ VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2 };
	reference.pNext = nullptr;
	reference.attachment = attachment;
	reference.layout = layout;
	reference.aspectMask = 0u;
	return reference;
}

void addAttachment(std::vector<vulkr::Attachment> &attachments, std::vector<VkAttachmentReference2> &references, const vulkr::Attachment &attachment, VkImageLayout layout)
{
	references.push_back(attachmentReference(static_cast<uint32_t>(attachments.size()), layout));
	attachments.push_back(attachment);
}

/* Builds the pair of external subpass dependencies every render pass in this app uses: the first one
 * describes what the incoming work produced, the last one publishes the attachment writes. The barrier
 * structs must outlive the render pass creation call, so the caller owns them. */
std::vector<VkSubpassDependency2> makeSubpassDependencies(
	VkMemoryBarrier2 &firstBarrier,
	VkMemoryBarrier2 &lastBarrier,
	VkPipelineStageFlags2 firstSrcStageMask,
	VkAccessFlags2 firstSrcAccessMask,
	VkPipelineStageFlags2 firstDstStageMask,
	VkAccessFlags2 firstDstAccessMask)
{
	firstBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	firstBarrier.pNext = nullptr;
	firstBarrier.srcStageMask = firstSrcStageMask;
	firstBarrier.srcAccessMask = firstSrcAccessMask;
	firstBarrier.dstStageMask = firstDstStageMask;
	firstBarrier.dstAccessMask = firstDstAccessMask;

	lastBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	lastBarrier.pNext = nullptr;
	lastBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	lastBarrier.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	lastBarrier.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
	lastBarrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;

	std::vector<VkSubpassDependency2> dependencies(2);
	dependencies[0].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[0].pNext = &firstBarrier;
	dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[0].dstSubpass = 0u;
	dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	dependencies[1].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
	dependencies[1].pNext = &lastBarrier;
	dependencies[1].srcSubpass = 0u;
	dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
	dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	return dependencies;
}

VkAccelerationStructureGeometryKHR tlasInstanceGeometry(VkDeviceAddress instanceAddress)
{
	VkAccelerationStructureGeometryInstancesDataKHR instances{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR };
	instances.arrayOfPointers = VK_FALSE;
	instances.data.deviceAddress = instanceAddress;

	VkAccelerationStructureGeometryKHR geometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	geometry.geometry.instances = instances;
	return geometry;
}
} // namespace

// TODO move this into raytracing helpers file when it's created
VkTransformMatrixKHR toTransformMatrixKHR(glm::mat4 matrix)
{
	glm::mat4 temp = glm::transpose(matrix);
	VkTransformMatrixKHR outMatrix;
	memcpy(&outMatrix, &temp, sizeof(VkTransformMatrixKHR));
	return outMatrix;
}

namespace vulkr
{

namespace
{
std::string toLowerAscii(std::string value)
{
	for (char &character : value)
	{
		if (character >= 'A' && character <= 'Z')
		{
			character = static_cast<char>(character - 'A' + 'a');
		}
	}
	return value;
}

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

// Shared shadow-camera culling. The same six-plane test is used for both shadow representations:
//   - CSM: viewProj is one cascade's orthographic light matrix, so the frustum is that cascade's light-space box.
//   - Point cube maps: viewProj is one 90-degree perspective face matrix, so the frustum is that cube face's cone.
// Culling therefore happens per cascade for directional lights and per cube face for point lights.
using ShadowFrustum = std::array<glm::vec4, 6>;

glm::vec4 normalizedPlane(const glm::vec4 &plane)
{
	const float length = glm::length(glm::vec3(plane));
	return length > 0.0f ? plane / length : plane;
}

// Extracts the six clip planes from a Vulkan zero-to-one depth projection. Callers pass either a CSM
// cascade's orthographic light matrix or a point-light cube face's perspective matrix.
ShadowFrustum createShadowFrustum(const glm::mat4 &viewProj)
{
	const glm::mat4 rows = glm::transpose(viewProj);
	const glm::vec4 row0 = rows[0];
	const glm::vec4 row1 = rows[1];
	const glm::vec4 row2 = rows[2];
	const glm::vec4 row3 = rows[3];

	return ShadowFrustum{
		normalizedPlane(row3 + row0), // left
		normalizedPlane(row3 - row0), // right
		normalizedPlane(row3 + row1), // bottom
		normalizedPlane(row3 - row1), // top
		normalizedPlane(row2),        // near (z >= 0)
		normalizedPlane(row3 - row2)  // far (z <= w)
	};
}

// Conservative AABB-vs-shadow-frustum test shared by CSM cascades and point-light cube faces.
bool boundsIntersectFrustum(const ShadowFrustum &frustum, const glm::vec3 &localMin, const glm::vec3 &localMax, const glm::mat4 &transform)
{
	glm::vec3 worldMin(std::numeric_limits<float>::max());
	glm::vec3 worldMax(std::numeric_limits<float>::lowest());
	for (uint32_t corner = 0u; corner < 8u; ++corner)
	{
		const glm::vec3 localCorner{
			(corner & 1u) ? localMax.x : localMin.x,
			(corner & 2u) ? localMax.y : localMin.y,
			(corner & 4u) ? localMax.z : localMin.z
		};
		const glm::vec3 worldCorner = glm::vec3(transform * glm::vec4(localCorner, 1.0f));
		worldMin = glm::min(worldMin, worldCorner);
		worldMax = glm::max(worldMax, worldCorner);
	}

	for (const glm::vec4 &plane : frustum)
	{
		const glm::vec3 positiveVertex{
			plane.x >= 0.0f ? worldMax.x : worldMin.x,
			plane.y >= 0.0f ? worldMax.y : worldMin.y,
			plane.z >= 0.0f ? worldMax.z : worldMin.z
		};
		if (glm::dot(glm::vec3(plane), positiveVertex) + plane.w < 0.0f)
		{
			return false;
		}
	}

	return true;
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

ViewportState createViewportState(VkExtent2D extent)
{
	ViewportState state{};

	VkViewport viewport{ 0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f };
	state.viewports.push_back(viewport);

	VkRect2D scissor{};
	scissor.offset = { 0, 0 };
	scissor.extent = extent;
	state.scissors.push_back(scissor);

	return state;
}

InputAssemblyState createInputAssemblyState()
{
	InputAssemblyState state{};
	state.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	state.primitiveRestartEnable = VK_FALSE;
	return state;
}

RasterizationState createRasterizationState(VkCullModeFlags cullMode)
{
	RasterizationState state{};
	state.depthClampEnable = VK_FALSE;
	state.rasterizerDiscardEnable = VK_FALSE;
	state.polygonMode = VK_POLYGON_MODE_FILL;
	state.cullMode = cullMode;
	state.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	state.lineWidth = 1.0f;
	state.depthBiasEnable = VK_FALSE;
	return state;
}

MultisampleState createMultisampleState()
{
	MultisampleState state{};
	state.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	state.sampleShadingEnable = VK_FALSE;
	return state;
}

DepthStencilState createDepthStencilState(bool depthTestEnabled)
{
	DepthStencilState state{};
	state.depthTestEnable = depthTestEnabled ? VK_TRUE : VK_FALSE;
	state.depthWriteEnable = depthTestEnabled ? VK_TRUE : VK_FALSE;
	// TODO: change this to VK_COMPARE_OP_GREATER: https://developer.nvidia.com/content/depth-precision-visualized , will need to also change the depthStencil clearValue to 0.0f instead of 1.0f
	state.depthCompareOp = depthTestEnabled ? VK_COMPARE_OP_LESS : VK_COMPARE_OP_ALWAYS;
	state.depthBoundsTestEnable = VK_FALSE;
	state.stencilTestEnable = VK_FALSE;
	return state;
}

ColorBlendState createColorBlendState(uint32_t attachmentCount)
{
	ColorBlendState state{};
	state.logicOpEnable = VK_FALSE;
	state.logicOp = VK_LOGIC_OP_COPY;
	state.attachments.resize(attachmentCount);
	state.blendConstants[0] = 0.0f;
	state.blendConstants[1] = 0.0f;
	state.blendConstants[2] = 0.0f;
	state.blendConstants[3] = 0.0f;
	return state;
}

PipelineData createGraphicsPipeline(
	Device &device,
	RenderPass &renderPass,
	const std::vector<ShaderModule> &shaderModules,
	const std::vector<VkDescriptorSetLayout> &descriptorSetLayouts,
	const std::vector<VkPushConstantRange> &pushConstantRanges,
	VertexInputState vertexInputState,
	ViewportState viewportState,
	RasterizationState rasterizationState,
	DepthStencilState depthStencilState,
	ColorBlendState colorBlendState)
{
	std::unique_ptr<GraphicsPipelineState> pipelineState = std::make_unique<GraphicsPipelineState>(
		std::make_unique<PipelineLayout>(device, shaderModules, descriptorSetLayouts, pushConstantRanges),
		renderPass,
		std::move(vertexInputState),
		createInputAssemblyState(),
		std::move(viewportState),
		rasterizationState,
		createMultisampleState(),
		depthStencilState,
		colorBlendState,
		std::vector<VkDynamicState>{}
	);
	std::unique_ptr<GraphicsPipeline> pipeline = std::make_unique<GraphicsPipeline>(device, *pipelineState, nullptr);

	return PipelineData{ std::move(pipeline), std::move(pipelineState) };
}

const glz::generic *sceneJsonGet(const glz::generic &object, std::string_view key)
{
	if (!object.holds<glz::generic::object_t>())
	{
		return nullptr;
	}
	const auto &members = object.get<glz::generic::object_t>();
	const auto it = members.find(key);
	return it == members.end() ? nullptr : &it->second;
}

bool sceneJsonGetNumber(const glz::generic &object, std::string_view key, float &out)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<double>())
	{
		return false;
	}
	out = static_cast<float>(value->get<double>());
	return true;
}

bool sceneJsonGetFloatArray(const glz::generic &object, std::string_view key, float *out, size_t count)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<glz::generic::array_t>())
	{
		return false;
	}
	const auto &values = value->get<glz::generic::array_t>();
	if (values.size() != count)
	{
		return false;
	}
	for (size_t i = 0u; i < count; ++i)
	{
		if (!values[i].holds<double>())
		{
			return false;
		}
		out[i] = static_cast<float>(values[i].get<double>());
	}
	return true;
}

bool sceneJsonGetVec3(const glz::generic &object, std::string_view key, glm::vec3 &out)
{
	float values[3]{};
	if (!sceneJsonGetFloatArray(object, key, values, 3u))
	{
		return false;
	}
	out = glm::vec3(values[0], values[1], values[2]);
	return true;
}

bool sceneJsonGetQuaternion(const glz::generic &object, std::string_view key, glm::quat &out)
{
	// Scene files store quaternions as [x, y, z, w]
	float values[4]{};
	if (!sceneJsonGetFloatArray(object, key, values, 4u))
	{
		return false;
	}
	out = glm::quat(values[3], values[0], values[1], values[2]);
	return true;
}

std::string sceneJsonGetString(const glz::generic &object, std::string_view key)
{
	const glz::generic *value = sceneJsonGet(object, key);
	if (!value || !value->holds<std::string>())
	{
		return {};
	}
	return value->get<std::string>();
}

void parseSceneDirectionalLight(const glz::generic &node, LightData &light)
{
	light = LightData{};
	light.type = LightType::Directional;
	light.color = glm::vec3(1.0f);
	sceneJsonGetVec3(node, "color", light.color);

	// The file authors directional irradiance, while the engine's directional shader applies
	// directionalIntensityShaderScale, so pre-multiply to keep the effective irradiance equal to the scene
	// file's value.
	float irradiance = 1.0f;
	sceneJsonGetNumber(node, "irradiance", irradiance);
	light.intensity = irradiance / directionalIntensityShaderScale;

	// The scene format orients the light by the direction it travels (-Z in its local space). The engine's
	// directional light stores the direction toward the light as azimuth/elevation angles.
	glm::quat rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
	sceneJsonGetQuaternion(node, "rotation", rotation);
	const glm::vec3 towardLight = glm::normalize(glm::mat3_cast(rotation) * glm::vec3(0.0f, 0.0f, 1.0f));
	float azimuth = std::atan2(towardLight.x, towardLight.z);
	if (azimuth < 0.0f)
	{
		azimuth += tau;
	}
	const float elevation = std::asin(glm::clamp(towardLight.y, -1.0f, 1.0f));
	light.rotation = glm::vec2(glm::degrees(azimuth), glm::degrees(elevation));
	// The angular size drives the PCSS penumbra estimate.
	float angularSize = defaultDirectionalAngularSizeDegrees;
	sceneJsonGetNumber(node, "angularSize", angularSize);
	light.lightSize.y = glm::radians(std::max(angularSize, 0.0f));
}

void parseSceneSpotLight(const glz::generic &node, LightData &light, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	light = LightData{};
	light.type = LightType::Spot;
	light.position = glm::vec3(0.0f);
	sceneJsonGetVec3(node, "translation", light.position);
	light.color = glm::vec3(1.0f);
	sceneJsonGetVec3(node, "color", light.color);
	light.intensity = 1.0f;
	sceneJsonGetNumber(node, "intensity", light.intensity);

	// Local -Z is the direction the light travels
	glm::quat rotation{ 1.0f, 0.0f, 0.0f, 0.0f };
	sceneJsonGetQuaternion(node, "rotation", rotation);
	light.direction = glm::normalize(glm::mat3_cast(rotation) * glm::vec3(0.0f, 0.0f, -1.0f));

	float innerAngle = 0.0f;
	float outerAngle = defaultSpotOuterAngleDegrees;
	sceneJsonGetNumber(node, "innerAngle", innerAngle);
	sceneJsonGetNumber(node, "outerAngle", outerAngle);
	outerAngle = glm::clamp(outerAngle, 0.0f, maxSpotOuterAngleDegrees);
	innerAngle = glm::clamp(innerAngle, 0.0f, outerAngle);
	light.coneCos = glm::vec2(std::cos(glm::radians(innerAngle)), std::cos(glm::radians(outerAngle)));

	float range = 0.0f;
	sceneJsonGetNumber(node, "range", range);
	light.range = std::max(range, 0.0f);

	float radius = defaultLightEmitterRadius;
	sceneJsonGetNumber(node, "radius", radius);
	light.lightSize.x = std::max(radius, 0.0f);

	const std::string profile = sceneJsonGetString(node, "profile");
	if (!profile.empty())
	{
		const auto profileIt = iesProfiles.find(toLowerAscii(profile));
		if (profileIt != iesProfiles.end())
		{
			light.iesProfileAddress = profileIt->second;
		}
		else
		{
			LOGW("scene.json references unknown IES profile '{}'", profile);
		}
	}
}

void collectSceneLights(const glz::generic &node, std::vector<NamedLight> &lights, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	if (!node.holds<glz::generic::object_t>())
	{
		return;
	}

	// Accept both a scene root with a "graph" array and a bare node with "children"
	if (const glz::generic *graph = sceneJsonGet(node, "graph"); graph && graph->holds<glz::generic::array_t>())
	{
		for (const glz::generic &child : graph->get<glz::generic::array_t>())
		{
			collectSceneLights(child, lights, iesProfiles);
		}
		return;
	}

	const std::string type = sceneJsonGetString(node, "type");
	if (type == "Directional")
	{
		NamedLight namedLight;
		namedLight.name = sceneJsonGetString(node, "name");
		parseSceneDirectionalLight(node, namedLight.light);
		lights.push_back(std::move(namedLight));
	}
	else if (type == "Spot")
	{
		NamedLight namedLight;
		namedLight.name = sceneJsonGetString(node, "name");
		parseSceneSpotLight(node, namedLight.light, iesProfiles);
		lights.push_back(std::move(namedLight));
	}

	if (const glz::generic *children = sceneJsonGet(node, "children"); children && children->holds<glz::generic::array_t>())
	{
		for (const glz::generic &child : children->get<glz::generic::array_t>())
		{
			collectSceneLights(child, lights, iesProfiles);
		}
	}
}

std::vector<NamedLight> loadSceneLighting(const std::string &sceneFilePath, const std::unordered_map<std::string, uint64_t> &iesProfiles)
{
	std::vector<NamedLight> lights;
	std::ifstream file(sceneFilePath, std::ios::binary | std::ios::ate);
	if (!file.is_open())
	{
		return lights;
	}
	const std::streamoff fileSize = file.tellg();
	std::string json;
	if (fileSize > 0)
	{
		json.resize(static_cast<size_t>(fileSize));
		file.seekg(0, std::ios::beg);
		file.read(json.data(), fileSize);
	}
	file.close();

	glz::generic root{};
	const glz::error_ctx error = glz::read_json(root, json);
	if (error)
	{
		LOGE("Failed to parse scene lighting file {} at byte {}; no lights imported", sceneFilePath, error.count);
		return lights;
	}

	collectSceneLights(root, lights, iesProfiles);
	LOGI("Imported {} lights from {}", lights.size(), sceneFilePath);
	return lights;
}
} // namespace

MainApp::MainApp(Platform &platform, std::string name) : Application{ platform, name } {}

MainApp::~MainApp()
{
	device->waitIdle();

	semaphorePool.reset();
	fencePool.reset();

	cleanupSwapchain();

	textureSampler.reset();
	gBufferSampler.reset();
	taaSampler.reset();
	shadowSampler.reset();
	shadowDepthSampler.reset();

	globalDescriptorSetLayout.reset();
	objectDescriptorSetLayout.reset();
	textureDescriptorSetLayout.reset();
	postProcessingDescriptorSetLayout.reset();
	taaDescriptorSetLayout.reset();
	particleComputeDescriptorSetLayout.reset();
	gltfMaterialSamplersDescriptorSetLayout.reset();
	allGltfMaterialSamplersDescriptorSetLayout.reset();
	gltfNodeDescriptorSetLayout.reset();
	gltfMaterialDescriptorSetLayout.reset();
	geometryBufferDescriptorSetLayout.reset();

	for (auto &it : objModelRenderingDataList)
	{
		it.indexBuffer.reset();
		it.vertexBuffer.reset();
		it.materialsBuffer.reset();
		it.materialsIndexBuffer.reset();
	}
	objModelRenderingDataList.clear();
	objInstances.clear();
	objInstanceDynamicShadow.clear();
	gltfInstances.clear();

	for (auto &it : gltfModelRenderingDataList)
	{
		it.gltfModel.destroy(device.get());
		it.materialsBuffer.reset();
	}
	gltfModelRenderingDataList.clear();

	for (auto &it : textureImageViews)
	{
		it.reset();
	}

	m_gltfDynamicMeshes.clear();
	m_blas.clear();
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		m_gltfDynamicScratchBuffers[frame].reset();
		m_tlases[frame].reset();
		m_instBuffers[frame].reset();
		m_tlasScratchBuffers[frame].reset();
		m_gltfPrimitiveBuffers[frame].reset();
		m_rtInstanceBuffers[frame].reset();
	}
	m_rtSBTBuffer.reset();

	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandPools[i].reset();
	}

	ImGui_ImplVulkan_Shutdown();
	ImGui_ImplGlfw_Shutdown();
	ImGui::DestroyContext();

	imguiPool.reset();

	if (m_frameTimeQueryPool != VK_NULL_HANDLE)
	{
		vkDestroyQueryPool(device->getHandle(), m_frameTimeQueryPool, nullptr);
		m_frameTimeQueryPool = VK_NULL_HANDLE;
	}

	device.reset();

	if (m_surface != VK_NULL_HANDLE)
	{
		vkDestroySurfaceKHR(m_instance->getHandle(), m_surface, nullptr);
	}

	m_instance.reset();
}

void MainApp::cleanupSwapchain()
{
	// Command buffers
	for (uint32_t i = 0u; i < maxFramesInFlight; ++i)
	{
		for (uint32_t j = 0u; j < commandBufferCountForFrame; ++j)
		{
			frameData.commandBuffers[i][j].reset();
		}
	}

	// Framebuffers
	for (uint32_t i = 0u; i < maxFramesInFlight; ++i)
	{
		frameData.offscreenFramebuffers[i].reset();
		frameData.postProcessFramebuffers[i].reset();
		frameData.geometryBufferFramebuffers[i].reset();
		frameData.deferredShadingFramebuffers[i].reset();
		for (uint32_t cascade = 0u; cascade < shadowCascadeCount; ++cascade)
		{
			csmShadowFramebuffers[i][cascade].reset();
		}
		for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
		{
			pointShadowFramebuffers[i][face].reset();
		}
		for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
		{
			spotShadowFramebuffers[i][layer].reset();
		}
	}
	for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
	{
		staticPointShadowFramebuffers[face].reset();
	}
	for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
	{
		staticSpotShadowFramebuffers[layer].reset();
	}

	// Depth images, after the framebuffers that reference their views. Layer views are released before the
	// array views that own their images.
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		depthImageViews[frame].reset();
		for (uint32_t cascade = 0u; cascade < shadowCascadeCount; ++cascade)
		{
			csmShadowLayerViews[frame][cascade].reset();
		}
		for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
		{
			pointShadowLayerViews[frame][face].reset();
		}
		for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
		{
			spotShadowLayerViews[frame][layer].reset();
		}
		csmShadowViews[frame].reset();
		pointShadowViews[frame].reset();
		spotShadowViews[frame].reset();
	}
	for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
	{
		staticPointShadowLayerViews[face].reset();
	}
	for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
	{
		staticSpotShadowLayerViews[layer].reset();
	}
	staticPointShadowView.reset();
	staticSpotShadowView.reset();

	// Pipelines
	pipelines.pbr.pipeline.reset();
	pipelines.pbr.pipelineState.reset();
	pipelines.pbrDoubleSided.pipeline.reset();
	pipelines.pbrDoubleSided.pipelineState.reset();
	pipelines.offscreen.pipeline.reset();
	pipelines.offscreen.pipelineState.reset();
	pipelines.postProcess.pipeline.reset();
	pipelines.postProcess.pipelineState.reset();
	pipelines.computeParticleCalculate.pipeline.reset();
	pipelines.computeParticleCalculate.pipelineState.reset();
	pipelines.computeParticleIntegrate.pipeline.reset();
	pipelines.computeParticleIntegrate.pipelineState.reset();
	pipelines.rayTracing.pipeline.reset();
	pipelines.rayTracing.pipelineState.reset();
	pipelines.mrtGeometryBuffer.pipeline.reset();
	pipelines.mrtGeometryBuffer.pipelineState.reset();
	pipelines.mrtGeometryBufferObj.pipeline.reset();
	pipelines.mrtGeometryBufferObj.pipelineState.reset();
	pipelines.mrtGeometryBufferDoubleSided.pipeline.reset();
	pipelines.mrtGeometryBufferDoubleSided.pipelineState.reset();
	pipelines.mrtGeometryBufferAlphaTest.pipeline.reset();
	pipelines.mrtGeometryBufferAlphaTest.pipelineState.reset();
	pipelines.mrtGeometryBufferAlphaTestDoubleSided.pipeline.reset();
	pipelines.mrtGeometryBufferAlphaTestDoubleSided.pipelineState.reset();
	pipelines.deferredShading.pipeline.reset();
	pipelines.deferredShading.pipelineState.reset();
	pipelines.shadowGltf.pipeline.reset();
	pipelines.shadowGltf.pipelineState.reset();
	pipelines.shadowGltfStatic.pipeline.reset();
	pipelines.shadowGltfStatic.pipelineState.reset();
	pipelines.shadowGltfPoint.pipeline.reset();
	pipelines.shadowGltfPoint.pipelineState.reset();
	pipelines.shadowGltfStaticPoint.pipeline.reset();
	pipelines.shadowGltfStaticPoint.pipelineState.reset();
	pipelines.shadowGltfSpot.pipeline.reset();
	pipelines.shadowGltfSpot.pipelineState.reset();
	pipelines.shadowGltfStaticSpot.pipeline.reset();
	pipelines.shadowGltfStaticSpot.pipelineState.reset();
	pipelines.shadowObj.pipeline.reset();
	pipelines.shadowObj.pipelineState.reset();
	pipelines.shadowObjPoint.pipeline.reset();
	pipelines.shadowObjPoint.pipelineState.reset();
	pipelines.shadowObjSpot.pipeline.reset();
	pipelines.shadowObjSpot.pipelineState.reset();

	// Renderpasses
	mainRenderPass.reset();
	mrtGeometryBufferRenderPass.reset();
	deferredShadingRenderPass.reset();
	shadowRenderPass.reset();
	postRenderPass.reset();
	postProcessUiRenderPass.reset();

	// Swapchain
	swapchain.reset();

	// Buffers
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		lightBuffers[frame].reset();
		cameraBuffers[frame].reset();
		shadowDataBuffers[frame].reset();
		shadowDrawDataBuffers[frame].reset();
		shadowIndirectBuffers[frame].reset();
		objInstanceBuffers[frame].reset();
		particleBuffers[frame].reset();
	}
	for (uint32_t historyIndex = 0u; historyIndex < taaFrameCount; ++historyIndex)
	{
		previousFrameCameraBuffers[historyIndex].reset();
		previousFrameObjInstanceBuffers[historyIndex].reset();
	}
	gltfInstanceBuffer.reset();
	gltfMaterialsBuffer.reset();
	iesProfileBuffer.reset();

	// Descriptor Sets
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		globalDescriptorSets[frame].reset();
		objectDescriptorSets[frame].reset();
		raytracingDescriptorSets[frame].reset();
		particleComputeDescriptorSets[frame].reset();
		geometryBufferDescriptorSets[frame].reset();
	}
	for (uint32_t i = 0u; i < postProcessSetCount; ++i)
	{
		postProcessingDescriptorSets[i].reset();
	}
	for (uint32_t i = 0u; i < taaFrameCount; ++i)
	{
		taaDescriptorSets[i].reset();
	}
	// textureDescriptorSet.reset(); // Don't need to reset textureDescriptorSet this one up on recreate since the texture data is the same across different swapchain configurations
	allGltfMaterialSamplersDescriptorSet.reset();
	gltfMaterialDescriptorSet.reset();

	// Render targets
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		outputImageViews[frame].reset();
		postProcessImageViews[frame].reset();
		velocityImageViews[frame].reset();
		positionImageViews[frame].reset();
		normalImageViews[frame].reset();
		uv0ImageViews[frame].reset();
		uv1ImageViews[frame].reset();
		color0ImageViews[frame].reset();
		materialIndexImageViews[frame].reset();
	}
	for (uint32_t historyIndex = 0u; historyIndex < taaFrameCount; ++historyIndex)
	{
		historyImageViews[historyIndex].reset();
	}

	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandPools[i].reset();
	}

	descriptorPool.reset();

	m_rtDescSetLayout.reset();
	m_rtDescPool.reset();

	cameraController.reset();
}

void MainApp::prepare()
{
	Application::prepare();

	// Default to forward rendering
	activeRenderingTechnique = RenderingTechnique::FORWARD;

	setupTimer();
	initializeHaltonSequenceArray();

	createInstance();
	createSurface();
	createDevice();

	// For simplicity, we will try to get a queue that supports graphics, compute, transfer and present
	int32_t desiredQueueFamilyIndex = device->getQueueFamilyIndexByFlags(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, true);

	// TODO: check if ray tracing requires a compute queue, currently it is just using the graphics queue and not checking for compute capabilities
	if (desiredQueueFamilyIndex < 0)
	{
		// TODO: add concurrency with separate transfer queues
		LOGEANDABORT("TODO: Devices where a queue supporting graphics, compute and transfer do not exist are not supported yet");
	}

	m_graphicsQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
	m_computeQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
	m_presentQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);
	m_transferQueue = device->getQueue(to_u32(desiredQueueFamilyIndex), 0u);

	createFrameTimeQueryPool();

	createSwapchain();
	createCommandPools();
	createCommandBuffers();
	createImageResourcesForFrames();
	createDepthResources();
	createMainRenderPass();
	createPostRenderPass();
	createPostProcessUiRenderPass();
	createMrtGeometryBufferRenderPass();
	createDeferredShadingRenderPass();
	createShadowRenderPass();
	createFramebuffers();
	createShadowResources();
	createShadowFramebuffers();

	initializeImGui();
	createIesProfiles();
	loadModels();

	createDescriptorSetLayouts();
	createMainRasterizationPipeline();
	createPostProcessingPipeline();
	createPbrRasterizationPipeline();
	createMrtGeometryBufferPipeline();
	createDeferredShadingPipeline();
	createShadowPipelines();
	createTextureSampler();
	createGBufferSampler();
	createTaaSampler();
	createUniformBuffers();
	createSSBOs();
	prepareParticleData();
	createSceneInstances();
	createSceneLights();
	createShadowBatchBuffers();
	createParticleCalculateComputePipeline();
	createParticleIntegrateComputePipeline();
	createDescriptorPool();
	createDescriptorSets();
	setupCamera();

	buildBlas();
	buildTlas();
	createRaytracingInstanceBuffers();
	updateParticleTlasDescriptorSets();
	createRaytracingDescriptorPool();
	createRaytracingDescriptorLayout();
	createRaytracingDescriptorSets();
	createRaytracingPipeline();
	createRaytracingShaderBindingTable();

	createSemaphoreAndFencePools();
	setupSynchronizationObjects();

	initializeBufferData();

	// Ensure that the first tick is with respect to the time after all of the steup
	drawingTimer->tick();
}

void MainApp::update()
{
	cameraController->update(getDeltaTime());

	fencePool->wait(&frameData.inFlightFences[currentFrame]);
	fencePool->reset(&frameData.inFlightFences[currentFrame]);

	// Now that we are sure that the commands finished executing, we can safely reset the command buffers for the frame to begin recording again
	for (uint32_t i = 0u; i < commandBufferCountForFrame; ++i)
	{
		frameData.commandBuffers[currentFrame][i]->reset();
	}

	uint32_t swapchainImageIndex;
	VkResult result = vkAcquireNextImageKHR(device->getHandle(), swapchain->getHandle(), std::numeric_limits<uint64_t>::max(), frameData.imageAvailableSemaphores[currentFrame], VK_NULL_HANDLE, &swapchainImageIndex);
	if (result == VK_ERROR_OUT_OF_DATE_KHR)
	{
		recreateSwapchain();
		return;
	}
	else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
	{
		LOGEANDABORT("Failed to acquire swap chain image");
	}

	if (imagesInFlight[swapchainImageIndex] != VK_NULL_HANDLE)
	{
		// TODO: enabling this check causes errors on swapchain recreation, will need to eventually resolve this for correctness
		fencePool->wait(&imagesInFlight[swapchainImageIndex]);
	}
	imagesInFlight[swapchainImageIndex] = frameData.inFlightFences[currentFrame];

	readFrameTime();

	// Measure the work done after the acquire wait and before presentation, so the title can report both the
	// presented rate and an estimate of what the renderer could sustain without the presentation cap.
	const auto frameWorkStart = std::chrono::steady_clock::now();

	// Maintain the deltaTime for both frames in flight
	if (currentFrame == 0)
	{
		computeParticlesPushConstants.deltaTime = static_cast<float>(drawingTimer->tick());
	}
	drawImGuiInterface();
	animateWusonInstances();
	updateGltfAnimations(getDeltaTime());
	dataUpdatePerFrame();
	const bool rasterizedRenderingTechnique = activeRenderingTechnique == RenderingTechnique::FORWARD || activeRenderingTechnique == RenderingTechnique::DEFERRED;
	if (rasterizedRenderingTechnique)
	{
		updateShadowData();
		if (!shadowMapsDisabled)
		{
			renderStaticShadowMaps();
		}
	}

	if (activeRenderingTechnique == RenderingTechnique::RAY_TRACING)
	{
		updateTlasInstances();
	}

	const bool taaActive = temporalAntiAliasingEnabled && activeRenderingTechnique == RenderingTechnique::FORWARD;
	glm::vec2 jitterPixels{ 0.0f }; // Screen space jitter in pixels, x right and y up
	if (taaActive)
	{
		// The history is invalid on the frame the view changed, so jittering it would only add sub-pixel wobble
		// without any temporal samples to average. Subsequent frames cycle through the Halton sequence and
		// accumulate, which is what turns the jitter into anti-aliasing.
		const int historyFrames = std::max(taaPushConstants.frameSinceViewChange, 0);
		if (historyFrames > 0)
		{
			jitterPixels = haltonSequence[historyFrames % static_cast<int>(taaDepth)];
			const float extentX = static_cast<float>(swapchain->getProperties().imageExtent.width);
			const float extentY = static_cast<float>(swapchain->getProperties().imageExtent.height);
			// One pixel spans 2 units in normalized device coordinates
			taaPushConstants.jitter = glm::vec2(jitterPixels.x * 2.0f / extentX, jitterPixels.y * 2.0f / extentY);
		}
		else
		{
			taaPushConstants.jitter = glm::vec2(0.0f);
		}

		// Ramp the current frame's contribution down as the history accumulates, but never below 1/(taaMaxHistoryFrames+1)
		const int accumulatedFrames = std::min(historyFrames, static_cast<int>(taaMaxHistoryFrames));
		postProcessPushConstants.historyWeight = 1.0f - 1.0f / static_cast<float>(accumulatedFrames + 1);
	}
	else
	{
		taaPushConstants.jitter = glm::vec2(0.0f);
		postProcessPushConstants.historyWeight = 0.0f;
	}
	// The shader works in framebuffer space, where y grows downwards
	postProcessPushConstants.currentJitter = glm::vec2(jitterPixels.x, -jitterPixels.y);
	postProcessPushConstants.previousJitter = previousTaaJitter;

	// Begin command buffer for offscreen pass
	frameData.commandBuffers[currentFrame][0]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	if (m_frameTimeQueryPool != VK_NULL_HANDLE)
	{
		vkCmdResetQueryPool(frameData.commandBuffers[currentFrame][0]->getHandle(), m_frameTimeQueryPool, to_u32(currentFrame) * 2u, 2u);
		vkCmdWriteTimestamp(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_frameTimeQueryPool, to_u32(currentFrame) * 2u);
	}

	// The depth image is cleared by every render pass, so discard its previous contents and order the layout transition
	// after all of the work submitted before this frame, including the previous frame's depth store
	VkImageAspectFlags depthAspectMask = isDepthStencilFormat(depthImageViews[currentFrame]->getFormat())
		? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT
		: VK_IMAGE_ASPECT_DEPTH_BIT;

	VkImageSubresourceRange depthSubresourceRange{ depthAspectMask, 0u, 1u, 0u, 1u };
	frameData.commandBuffers[currentFrame][0]->imageBarrier(
		depthImageViews[currentFrame]->getImage()->getHandle(),
		depthSubresourceRange,
		VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	// The forward pass reads the previous frame's transform snapshots in its vertex shader. Those snapshots are
	// written by the previous frame's transfer copies, so order that write before the read in this pass.
	frameData.commandBuffers[currentFrame][0]->memoryBarrier(
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
		VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);

	// Invoke compute shader to compute particle positions and velocity
	computeParticles();

	// The particle integrate dispatch wrote the instance buffer that the scene pass reads
	const VkPipelineStageFlags2 sceneStage = activeRenderingTechnique == RenderingTechnique::RAY_TRACING
		? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
		: VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
	frameData.commandBuffers[currentFrame][0]->memoryBarrier(
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		sceneStage, VK_ACCESS_2_SHADER_READ_BIT);

	if (rasterizedRenderingTechnique && !shadowMapsDisabled)
	{
		renderShadowMaps();
	}

	if (activeRenderingTechnique == RenderingTechnique::RAY_TRACING)
	{
		recordTlasBuild(*frameData.commandBuffers[currentFrame][0]);
		raytrace();
	}
	else if (activeRenderingTechnique == RenderingTechnique::FORWARD)
	{
		frameData.commandBuffers[currentFrame][0]->beginRenderPass(*mainRenderPass.renderPass, *(frameData.offscreenFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, offscreenFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);
		rasterizeObj();
		rasterizeGltf();
		frameData.commandBuffers[currentFrame][0]->endRenderPass();
	}
	else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		frameData.commandBuffers[currentFrame][0]->beginRenderPass(*mrtGeometryBufferRenderPass.renderPass, *(frameData.geometryBufferFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, geometryBufferFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);
		rasterizeObjDeferred();
		rasterizeGltf();
		frameData.commandBuffers[currentFrame][0]->endRenderPass();
	}

	// End command buffer for offscreen pass
	frameData.commandBuffers[currentFrame][0]->end();

	// I have setup a subpass dependency to ensure that the render pass waits for the swapchain to finish reading from the image before accessing it
	// hence I don't need to set the wait stages to VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT 
	const VkSemaphoreSubmitInfo offscreenWait = semaphoreSubmitInfo(frameData.imageAvailableSemaphores[currentFrame], VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
	const VkSemaphore offscreenFinishedSemaphore = activeRenderingTechnique == RenderingTechnique::DEFERRED
		? frameData.geometryBufferPopulationFinishedSemaphores[currentFrame]
		: frameData.offscreenRenderingFinishedSemaphores[currentFrame];
	const VkSemaphoreSubmitInfo offscreenSignal = semaphoreSubmitInfo(offscreenFinishedSemaphore, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkCommandBufferSubmitInfo offscreenCommandBuffer = commandBufferSubmitInfo(frameData.commandBuffers[currentFrame][0]->getHandle());
	const VkSubmitInfo2 offscreenPassSubmitInfo = submitInfo(offscreenWait, offscreenCommandBuffer, offscreenSignal);

	// Deferred shading pass
	if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		frameData.commandBuffers[currentFrame][3]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		frameData.commandBuffers[currentFrame][3]->beginRenderPass(*deferredShadingRenderPass.renderPass, *(frameData.deferredShadingFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, deferredShadingFramebufferClearValues, VK_SUBPASS_CONTENTS_INLINE);

		initiateDeferredShadingPass();

		frameData.commandBuffers[currentFrame][3]->endRenderPass();
		frameData.commandBuffers[currentFrame][3]->end();
	}

	// This is outside of if statement above so that it could be conditionally added to the submit info buffer later in this method
	const VkSemaphoreSubmitInfo deferredShadingWait = semaphoreSubmitInfo(frameData.geometryBufferPopulationFinishedSemaphores[currentFrame], VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
	const VkSemaphoreSubmitInfo deferredShadingSignal = semaphoreSubmitInfo(frameData.offscreenRenderingFinishedSemaphores[currentFrame], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkCommandBufferSubmitInfo deferredShadingCommandBuffer = commandBufferSubmitInfo(frameData.commandBuffers[currentFrame][3]->getHandle());
	const VkSubmitInfo2 deferredShadingPassSubmitInfo = submitInfo(deferredShadingWait, deferredShadingCommandBuffer, deferredShadingSignal);

	// Begin command buffer for the post process (TAA resolve) pass
	frameData.commandBuffers[currentFrame][1]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	// Order the previous frame's history copy against the history reads below. The history image is written by
	// the copy in an earlier submission, so a semaphore cannot order it; a barrier does since submissions to a
	// queue are ordered.
	frameData.commandBuffers[currentFrame][1]->imageBarrier(
		historyImageViews[getHistoryReadIndex()]->getImage()->getHandle(),
		colorSubresourceRange(),
		VK_IMAGE_LAYOUT_GENERAL,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_SHADER_READ_BIT);

	frameData.commandBuffers[currentFrame][1]->beginRenderPass(*postRenderPass.renderPass, *(frameData.postProcessFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, {}, VK_SUBPASS_CONTENTS_INLINE);
	postProcess();
	frameData.commandBuffers[currentFrame][1]->endRenderPass();

	// End command buffer for post process pass
	frameData.commandBuffers[currentFrame][1]->end();

	// Wait on postProcess pass to complete before copy operations
	// I have setup a subpass dependency to ensure that the render pass waits for the swapchain to finish reading from the image before accessing it
	// hence I don't need to set the wait stages to VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT 0`
	// The resolve pass samples the scene color and velocity images in the fragment shader, so the wait has to cover
	// the vertex and fragment stages rather than only color attachment output
	const VkSemaphoreSubmitInfo postProcessWait = semaphoreSubmitInfo(frameData.offscreenRenderingFinishedSemaphores[currentFrame], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkSemaphoreSubmitInfo postProcessSignal = semaphoreSubmitInfo(frameData.postProcessRenderingFinishedSemaphores[currentFrame], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkCommandBufferSubmitInfo postProcessCommandBuffer = commandBufferSubmitInfo(frameData.commandBuffers[currentFrame][1]->getHandle());
	const VkSubmitInfo2 postProcessPassSubmitInfo = submitInfo(postProcessWait, postProcessCommandBuffer, postProcessSignal);

	// Begin command buffer for the post process output copies, the UI composite and the presentation copy
	frameData.commandBuffers[currentFrame][2]->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

	const VkImageSubresourceRange subresourceRange = colorSubresourceRange();

	// Prepare the current swapchain as a transfer destination
	const VkImageMemoryBarrier2 transitionSwapchainLayoutBarrier = imageMemoryBarrier(
		swapchain->getImages()[swapchainImageIndex]->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, // Wait for all reads during and before transfers before we write to it during the transfer phase
		VK_ACCESS_2_TRANSFER_READ_BIT,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT);

	// The post process image holds the resolve output and is the source of both the history snapshot and the copy
	// to the swapchain image. The write being synchronized against is the layout transition performed at the end of
	// the resolve render pass, which is covered by the global memory access mask rather than by the color
	// attachment write scope alone.
	const VkImageMemoryBarrier2 postProcessImageLayoutBarrier = imageMemoryBarrier(
		postProcessImageViews[currentFrame]->getImage()->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_READ_BIT);

	// Prepare the historyImage as a transfer destination
	const VkImageMemoryBarrier2 historyImageToTransferBarrier = imageMemoryBarrier(
		historyImageViews[getHistoryWriteIndex()]->getImage()->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, // This history slot was last written by an earlier transfer copy
		VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT);

	std::vector<VkImageMemoryBarrier2> transitionImageBarriersForWrites{ transitionSwapchainLayoutBarrier, postProcessImageLayoutBarrier };
	if (taaActive)
	{
		transitionImageBarriersForWrites.push_back(historyImageToTransferBarrier);
	}
	frameData.commandBuffers[currentFrame][2]->imageBarriers(transitionImageBarriersForWrites);

	VkImageCopy outputImageCopyRegion{};
	outputImageCopyRegion.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	outputImageCopyRegion.srcOffset = { 0, 0, 0 };
	outputImageCopyRegion.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
	outputImageCopyRegion.dstOffset = { 0, 0, 0 };
	outputImageCopyRegion.extent = { swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1u };

	// Snapshot the resolved image before the UI is composited over it; the history must only ever contain scene
	// color, otherwise moving windows leave trails behind
	if (taaActive)
	{
		vkCmdCopyImage(frameData.commandBuffers[currentFrame][2]->getHandle(), postProcessImageViews[currentFrame]->getImage()->getHandle(), VK_IMAGE_LAYOUT_GENERAL, historyImageViews[getHistoryWriteIndex()]->getImage()->getHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &outputImageCopyRegion);
	}

	// Store the transforms used by this frame so next frame's velocity buffer can reproject against them
	VkBufferCopy cameraBufferCopyRegion{};
	cameraBufferCopyRegion.srcOffset = 0ull;
	cameraBufferCopyRegion.dstOffset = 0ull;
	cameraBufferCopyRegion.size = sizeof(CameraData);
	vkCmdCopyBuffer(frameData.commandBuffers[currentFrame][2]->getHandle(), cameraBuffers[currentFrame]->getHandle(), previousFrameCameraBuffers[getHistoryWriteIndex()]->getHandle(), 1, &cameraBufferCopyRegion);

	VkBufferCopy objectBufferCopyRegion{};
	objectBufferCopyRegion.srcOffset = 0ull;
	objectBufferCopyRegion.dstOffset = 0ull;
	objectBufferCopyRegion.size = sizeof(ObjInstance) * maxObjInstanceCount;
	vkCmdCopyBuffer(frameData.commandBuffers[currentFrame][2]->getHandle(), objInstanceBuffers[currentFrame]->getHandle(), previousFrameObjInstanceBuffers[getHistoryWriteIndex()]->getHandle(), 1, &objectBufferCopyRegion);

	// Composite the UI over the resolved image, after the history snapshot
	frameData.commandBuffers[currentFrame][2]->beginRenderPass(*postProcessUiRenderPass.renderPass, *(frameData.postProcessFramebuffers[currentFrame]), swapchain->getProperties().imageExtent, {}, VK_SUBPASS_CONTENTS_INLINE);
	ImGui::Render();
	ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), frameData.commandBuffers[currentFrame][2]->getHandle());
	frameData.commandBuffers[currentFrame][2]->endRenderPass();

	// Make the composited image readable by the presentation copy and return the history image to the layout the
	// resolve pass expects on the next frame. As above, the end of render pass layout transition is part of the
	// write being synchronized against.
	const VkImageMemoryBarrier2 postProcessImageReadBarrier = imageMemoryBarrier(
		postProcessImageViews[currentFrame]->getImage()->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_READ_BIT);

	// Transition the history image back to the general layout
	const VkImageMemoryBarrier2 historyImageFromTransferBarrier = imageMemoryBarrier(
		historyImageViews[getHistoryWriteIndex()]->getImage()->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, // Wait on transfer to finish
		VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_NONE,
		VK_ACCESS_2_NONE);

	std::vector<VkImageMemoryBarrier2> transitionImageBarriers{ postProcessImageReadBarrier };
	if (taaActive)
	{
		transitionImageBarriers.push_back(historyImageFromTransferBarrier);
	}
	frameData.commandBuffers[currentFrame][2]->imageBarriers(transitionImageBarriers);

	// Copy the resolved image (now including the UI) to the swapchain image
	vkCmdCopyImage(frameData.commandBuffers[currentFrame][2]->getHandle(), postProcessImageViews[currentFrame]->getImage()->getHandle(), VK_IMAGE_LAYOUT_GENERAL, swapchain->getImages()[swapchainImageIndex]->getHandle(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &outputImageCopyRegion);

	// Transition the current swapchain image for presentation
	frameData.commandBuffers[currentFrame][2]->imageBarrier(
		swapchain->getImages()[swapchainImageIndex]->getHandle(),
		subresourceRange,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT,
		// There was a validation error when VK_PIPELINE_STAGE_2_NONE is used, might be a validation bug but this should be equivalent
		VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
		VK_ACCESS_2_NONE);

	// Keep the remembered jitter in sync with the image that was just stored as history
	previousTaaJitter = postProcessPushConstants.currentJitter;

	if (m_frameTimeQueryPool != VK_NULL_HANDLE)
	{
		vkCmdWriteTimestamp(frameData.commandBuffers[currentFrame][2]->getHandle(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_frameTimeQueryPool, to_u32(currentFrame) * 2u + 1u);
	}

	// End command buffer for copy operations
	frameData.commandBuffers[currentFrame][2]->end();

	// Wait on post process pass before doing any transfer on resources written to during the previous stages
	const VkSemaphoreSubmitInfo outputImageTransferWait = semaphoreSubmitInfo(frameData.postProcessRenderingFinishedSemaphores[currentFrame], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkSemaphoreSubmitInfo outputImageTransferSignal = semaphoreSubmitInfo(frameData.outputImageCopyFinishedSemaphores[swapchainImageIndex], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
	const VkCommandBufferSubmitInfo outputImageTransferCommandBuffer = commandBufferSubmitInfo(frameData.commandBuffers[currentFrame][2]->getHandle());
	const VkSubmitInfo2 outputImageTransferPassSubmitInfo = submitInfo(outputImageTransferWait, outputImageTransferCommandBuffer, outputImageTransferSignal);

	// Submit all command buffers
	std::vector<VkSubmitInfo2> submitInfos;
	submitInfos.push_back(offscreenPassSubmitInfo);
	if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		submitInfos.push_back(deferredShadingPassSubmitInfo);
	}
	submitInfos.push_back(postProcessPassSubmitInfo);
	submitInfos.push_back(outputImageTransferPassSubmitInfo);

	m_graphicsQueue->submit(submitInfos, frameData.inFlightFences[currentFrame]);

	VkPresentInfoKHR presentInfo{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	presentInfo.waitSemaphoreCount = 1u;
	presentInfo.pWaitSemaphores = &frameData.outputImageCopyFinishedSemaphores[swapchainImageIndex];

	std::array<VkSwapchainKHR, 1> swapchains{ swapchain->getHandle() };
	presentInfo.swapchainCount = to_u32(swapchains.size());
	presentInfo.pSwapchains = swapchains.data();

	presentInfo.pImageIndices = &swapchainImageIndex;

	const double frameWorkSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - frameWorkStart).count();
	updateUncappedFps(frameWorkSeconds);

	result = vkQueuePresentKHR(m_presentQueue->getHandle(), &presentInfo);
	if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
	{
		recreateSwapchain();
	}
	else if (result != VK_SUCCESS)
	{
		LOGEANDABORT("Failed to present swap chain image!");
	}

	currentFrame = (currentFrame + 1) % maxFramesInFlight;
	++frameCounter;
}

// TODO: this totally does not work and needs an entire overhaul, also need to handle recreate for raytracing
void MainApp::recreateSwapchain()
{
	// TODO: update window width and height variables on window resize callback and resolve the swapchain recreation bug
	LOGEANDABORT("Swapchain recreation is not supported");
}

void MainApp::RenderPassData::reset()
{
	renderPass.reset();
	subpasses.clear();
	inputAttachments.clear();
	colorAttachments.clear();
	resolveAttachments.clear();
	depthStencilAttachments.clear();
	preserveAttachments.clear();
}

void MainApp::handleInputEvents(const InputEvent &inputEvent)
{
	ImGuiIO &io = ImGui::GetIO();
	if (io.WantCaptureMouse) return;

	cameraController->handleInputEvents(inputEvent);
}

void MainApp::handleFocusChange(bool isFocused)
{
	Application::handleFocusChange(isFocused);

	if (!isFocused && cameraController)
	{
		cameraController->resetInput();
	}
}

/* Private methods start here */

void MainApp::drawImGuiInterface()
{
	ImGui_ImplVulkan_NewFrame();
	ImGui_ImplGlfw_NewFrame();
	ImGui::NewFrame();

	bool changed{ false };
	glm::vec3 position = cameraController->getCamera()->getPosition();
	glm::vec3 center = cameraController->getCamera()->getCenter();
	float fovy = cameraController->getCamera()->getFovY();

	// Creating UI
	// TODO stop using default debug window and use begin/end to control the window; we would need to create a separate class altogether
	// ImGui::Begin();
	if (ImGui::BeginTabBar("Main Tab"))
	{
		if (ImGui::BeginTabItem("Scene"))
		{
			int selectedRenderingTechnique = std::to_underlying(activeRenderingTechnique);
			std::ostringstream oss;
			oss.str(""); oss << "Forward Rendering";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, std::to_underlying(RenderingTechnique::FORWARD));
			ImGui::SameLine();
			oss.str(""); oss << "Ray Tracing";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, std::to_underlying(RenderingTechnique::RAY_TRACING));
			ImGui::SameLine();
			oss.str(""); oss << "Deferred Rendering";
			changed |= ImGui::RadioButton(oss.str().c_str(), &selectedRenderingTechnique, std::to_underlying(RenderingTechnique::DEFERRED));

			changed |= ImGui::Checkbox("Temporal anti-aliasing enabled (Forward rendering only)", &temporalAntiAliasingEnabled);
			changed |= ImGui::Checkbox("Disable shadow maps", &shadowMapsDisabled);
			if (changed)
			{
				activeRenderingTechnique = static_cast<RenderingTechnique>(selectedRenderingTechnique);
				resetFrameSinceViewChange();
				changed = false;
			}

			// Shared display exposure for every rendering technique; the post-process resolve applies it
			changed |= ImGui::SliderFloat("Global brightness", &postProcessPushConstants.brightness, 0.05f, 10.0f, "%.2f");
			if (changed)
			{
				resetFrameSinceViewChange();
				changed = false;
			}

			ImGui::Text("Position");
			ImGui::SameLine();
			ImGui::InputFloat3("##Position", &position.x);
			changed |= ImGui::IsItemDeactivatedAfterEdit();
			if (changed)
			{
				cameraController->getCamera()->setPosition(position);
				changed = false;
			}
			ImGui::Text("Center");
			ImGui::SameLine();
			ImGui::InputFloat3("##Center", &center.x);
			changed |= ImGui::IsItemDeactivatedAfterEdit();
			if (changed)
			{
				cameraController->getCamera()->setCenter(center);
				changed = false;
			}
			ImGui::Text("FOV");
			ImGui::SameLine();
			changed |= ImGui::DragFloat("##FOV", &fovy, 1.0f, 1.0f, 179.0f, "%.3f", 0);
			if (changed)
			{
				cameraController->getCamera()->setFovY(fovy);
				changed = false;
			}

			ImGui::EndTabItem();
		}

		if (ImGui::BeginTabItem("Environment"))
		{
			for (int lightIndex = 0; lightIndex < sceneLights.size(); ++lightIndex)
			{
				std::ostringstream oss;
				if (lightIndex < static_cast<int>(sceneLightNames.size()) && !sceneLightNames[lightIndex].empty())
				{
					oss << sceneLightNames[lightIndex];
				}
				else
				{
					oss << "Light " << lightIndex;
				}
				oss << "##" << lightIndex;
				if (ImGui::CollapsingHeader(oss.str().c_str()))
				{
					int type = std::to_underlying(sceneLights[lightIndex].type);
					const int previousType = type;
					oss.str(""); oss << "Point" << "##" << lightIndex;
					changed |= ImGui::RadioButton(oss.str().c_str(), &type, std::to_underlying(LightType::Point));
					ImGui::SameLine();
					oss.str(""); oss << "Directional" << "##" << lightIndex;
					changed |= ImGui::RadioButton(oss.str().c_str(), &type, std::to_underlying(LightType::Directional));
					ImGui::SameLine();
					oss.str(""); oss << "Spot" << "##" << lightIndex;
					changed |= ImGui::RadioButton(oss.str().c_str(), &type, std::to_underlying(LightType::Spot));
					if (type != previousType)
					{
						sceneLights[lightIndex].type = static_cast<LightType>(type);
					}

					oss.str(""); oss << "Position" << "##" << lightIndex;
					changed |= ImGui::SliderFloat3(oss.str().c_str(), &(sceneLights[lightIndex].position.x), -50.f, 50.f);
					oss.str(""); oss << "Intensity" << "##" << lightIndex;
					changed |= ImGui::SliderFloat(oss.str().c_str(), &sceneLights[lightIndex].intensity, 0.f, 250.f);
					oss.str(""); oss << "Rotation" << "##" << lightIndex;
					changed |= ImGui::SliderFloat2(oss.str().c_str(), &(sceneLights[lightIndex].rotation.x), 0.0f, 360.0f);
				}
			}

			if (changed)
			{
				haveLightsUpdated = true;
				resetFrameSinceViewChange();
				changed = false;
			}

			ImGui::EndTabItem();
		}

		ImGui::EndTabBar();
	}
	// ImGui::End();

	// ImGui::ShowDemoWindow();
}

void MainApp::animateWusonInstances()
{
	const uint64_t startingIndex{ 2 }; // The first wuson instance is the third instance
	const int64_t wusonInstanceCount{
		std::count_if(objInstances.begin(), objInstances.end(), [this](ObjInstance i) { return i.objIndex == getObjModelIndex(defaultObjModelFilePath + "wuson.obj"); })
	};
	if (wusonInstanceCount == 0)
	{
		LOGW("No wuson instances found to animate");
		return;
	}

	const float deltaAngle = tau / static_cast<float>(wusonInstanceCount);
	const float wusonLength = 3.f;
	const float radius = wusonLength / (2.f * sin(deltaAngle / 2.0f));
	const float time = std::chrono::duration<float, std::chrono::seconds::period>(drawingTimer->elapsed()).count();
	const float offset = time * 0.5f;

	for (uint64_t i = startingIndex; i < startingIndex + wusonInstanceCount; i++)
	{
		objInstances[i].transform = glm::rotate(glm::mat4(1.0f), i * deltaAngle + offset, glm::vec3(0.0f, 1.0f, 0.0f)) * glm::translate(glm::mat4{ 1.0 }, glm::vec3(radius, 0.f, 0.f));
		objInstances[i].transformIT = glm::transpose(glm::inverse(objInstances[i].transform));
	}

	// Update the transformation for the wuson instances
	void *mappedData = objInstanceBuffers[currentFrame]->map();
	ObjInstance *objectSSBO = static_cast<ObjInstance *>(mappedData);
	for (int i = startingIndex; i < startingIndex + wusonInstanceCount; i++)
	{
		objectSSBO[i].transform = objInstances[i].transform;
		objectSSBO[i].transformIT = objInstances[i].transformIT;
	}
	objInstanceBuffers[currentFrame]->unmap();
	objInstanceBuffers[currentFrame]->flush();
}

void MainApp::computeParticles()
{
	// The compute and graphics queues must be the same family; the dispatch below is recorded into the graphics command buffer
	if (m_graphicsQueue->getFamilyIndex() != m_computeQueue->getFamilyIndex())
	{
		LOGEANDABORT("Gotta verify this logic since we have assumed that computeQueue == graphicsQueue so far");
	}

	// First pass: Calculate particle movement
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipeline->getBindPoint(), pipelines.computeParticleCalculate.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipeline->getBindPoint(), pipelines.computeParticleCalculate.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &particleComputeDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleCalculate.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ComputeParticlesPushConstants), &computeParticlesPushConstants);
	vkCmdDispatch(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(computeParticlesPushConstants.particleCount / m_workGroupSize) + 1u, 1u, 1u);

	// Add memory barrier to ensure that the computer shader has finished writing to the buffer
	frameData.commandBuffers[currentFrame][0]->memoryBarrier(
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);

	// Second pass: Integrate particles
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &particleComputeDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipeline->getBindPoint(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.computeParticleIntegrate.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ComputeParticlesPushConstants), &computeParticlesPushConstants);
	vkCmdDispatch(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(computeParticlesPushConstants.particleCount / m_workGroupSize) + 1u, 1u, 1u); // round up invocation

}

void MainApp::renderNode(PipelineData *pipelineData, vulkr::gltf::Node *node, uint32_t instanceIndex, uint32_t modelIndex, AlphaMaskFilter alphaMaskFilter, bool doubleSided)
{
	GltfModelRenderingData &gltfModelRenderingData = gltfModelRenderingDataList[modelIndex];
	if (node->mesh)
	{
		// Render mesh primitives
		for (vulkr::gltf::Primitive *primitive : node->mesh->primitives)
		{
			const bool isAlphaMasked = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK;
			if ((alphaMaskFilter == AlphaMaskFilter::OPAQUE_ONLY && isAlphaMasked) ||
				(alphaMaskFilter == AlphaMaskFilter::MASKED_ONLY && !isAlphaMasked))
			{
				continue;
			}

			// Double-sided materials use the no-cull pipeline; everything else stays back-face culled
			if (primitive->material.doubleSided != doubleSided)
			{
				continue;
			}

			std::array<VkDescriptorSet, 5> descriptorSets{};
			uint32_t descriptorSetCount{ 0u };
			if (activeRenderingTechnique == RenderingTechnique::FORWARD)
			{
				descriptorSets =
				{
					globalDescriptorSets[currentFrame]->getHandle(),
					objectDescriptorSets[currentFrame]->getHandle(),
					primitive->material.descriptorSet,
					node->mesh->uniformBuffer.descriptorSets[currentFrame],
					gltfModelRenderingData.materialsBufferDescriptorSet->getHandle()
				};
				descriptorSetCount = to_u32(descriptorSets.size());

				gltfPushConstants.cameraPos = cameraController->getCamera()->getPosition();
				gltfPushConstants.materialIndex = primitive->material.index;
				gltfPushConstants.lightCount = static_cast<int>(sceneLights.size());
				gltfPushConstants.jitter = taaPushConstants.jitter;
				gltfPushConstants.morphInfo = primitive->morphInfo;
				vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(GltfPushConstants), &gltfPushConstants);
			}
			else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
			{
				descriptorSets[0] = globalDescriptorSets[currentFrame]->getHandle();
				descriptorSets[1] = objectDescriptorSets[currentFrame]->getHandle();
				descriptorSets[2] = node->mesh->uniformBuffer.descriptorSets[currentFrame];
				descriptorSetCount = 3u;

				// Only the alpha-masked pass's pipeline layout declares the per-material sampler set
				if (alphaMaskFilter == AlphaMaskFilter::MASKED_ONLY)
				{
					descriptorSets[3] = primitive->material.descriptorSet;
					descriptorSetCount = 4u;
				}

				const vulkr::gltf::Texture *baseColorTexture = primitive->material.pbrWorkflows.specularGlossiness
					? primitive->material.extension.diffuseTexture
					: primitive->material.baseColorTexture;

				mrtGeometryBufferPushConstants.morphInfo = primitive->morphInfo;
				mrtGeometryBufferPushConstants.materialIndex = gltfModelRenderingData.materialBufferOffset + primitive->material.index;
				mrtGeometryBufferPushConstants.baseColorTextureSet = baseColorTexture ? static_cast<int>(primitive->material.texCoordSets.baseColor) : -1;
				mrtGeometryBufferPushConstants.alphaMaskCutoff = primitive->material.alphaCutoff;
				mrtGeometryBufferPushConstants.alphaMask = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK ? 1 : 0;
				mrtGeometryBufferPushConstants.baseColorAlpha = primitive->material.pbrWorkflows.specularGlossiness
					? primitive->material.extension.diffuseFactor.a
					: primitive->material.baseColorFactor.a;
				// morphInfo is read by the vertex shader for morph targets, the rest by the fragment shader
				vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(MrtGeometryBufferPushConstants), &mrtGeometryBufferPushConstants);
			}

			vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData->pipeline->getBindPoint(), pipelineData->pipelineState->getPipelineLayout().getHandle(), 0, descriptorSetCount, descriptorSets.data(), 0, NULL);

			if (primitive->hasIndices)
			{
				vkCmdDrawIndexed(frameData.commandBuffers[currentFrame][0]->getHandle(), primitive->indexCount, 1u, primitive->firstIndex, 0, instanceIndex);
			}
			else
			{
				vkCmdDraw(frameData.commandBuffers[currentFrame][0]->getHandle(), primitive->vertexCount, 1, primitive->firstVertex, instanceIndex);
			}
		}
	}

	for (auto child : node->children)
	{
		renderNode(pipelineData, child, instanceIndex, modelIndex, alphaMaskFilter, doubleSided);
	}
}

void MainApp::rasterizeGltf()
{
	const auto drawGltfWithPipeline = [&](PipelineData *pipelineData, AlphaMaskFilter alphaMaskFilter, bool doubleSided)
	{
		vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineData->pipeline->getHandle());

		uint64_t lastModelIndex{ 0ull };
		for (uint32_t index = 0u; index < gltfInstances.size(); index++)
		{
			GltfModelRenderingData &gltfModelRenderingData = gltfModelRenderingDataList[gltfInstances[index].modelIndex];
			vulkr::gltf::SceneAsset &model = gltfModelRenderingData.gltfModel;

			// Bind the vertex and index buffers if the instance model is different from the previous one (we always bind for the first one)
			if (index == 0 || gltfInstances[index].modelIndex != lastModelIndex)
			{
				VkBuffer vertexBuffers[] = { model.vertexBuffer->getHandle() };
				VkDeviceSize offsets[] = { 0ull };

				vkCmdBindVertexBuffers(frameData.commandBuffers[currentFrame][0]->getHandle(), 0, 1, vertexBuffers, offsets);
				if (model.indexBuffer->getHandle() != VK_NULL_HANDLE)
				{
					vkCmdBindIndexBuffer(frameData.commandBuffers[currentFrame][0]->getHandle(), model.indexBuffer->getHandle(), 0, VK_INDEX_TYPE_UINT32);
				}

				lastModelIndex = gltfInstances[index].modelIndex;
			}

			for (auto node : model.nodes)
			{
				renderNode(pipelineData, node, index, to_u32(gltfInstances[index].modelIndex), alphaMaskFilter, doubleSided);
			}
		}
	};

	if (activeRenderingTechnique == RenderingTechnique::FORWARD)
	{
		drawGltfWithPipeline(&pipelines.pbr, AlphaMaskFilter::ALL, false);
		drawGltfWithPipeline(&pipelines.pbrDoubleSided, AlphaMaskFilter::ALL, true);
	}
	else if (activeRenderingTechnique == RenderingTechnique::DEFERRED)
	{
		// Opaque geometry first so the alpha-masked pass keeps early depth testing, then the masked primitives
		drawGltfWithPipeline(&pipelines.mrtGeometryBuffer, AlphaMaskFilter::OPAQUE_ONLY, false);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferDoubleSided, AlphaMaskFilter::OPAQUE_ONLY, true);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferAlphaTest, AlphaMaskFilter::MASKED_ONLY, false);
		drawGltfWithPipeline(&pipelines.mrtGeometryBufferAlphaTestDoubleSided, AlphaMaskFilter::MASKED_ONLY, true);
	}
	else
	{
		LOGEANDABORT("rasterizeGltf has been called when the renderingTechnique is neither forward render or deferred rendering. This should not happen...")
	}
}

void MainApp::initiateDeferredShadingPass()
{
	PipelineData *pipelineData = &pipelines.deferredShading;
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][3]->getHandle(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineData->pipeline->getHandle());

	deferredShadingPushConstants.cameraPos = cameraController->getCamera()->getPosition();
	deferredShadingPushConstants.lightCount = static_cast<int>(sceneLights.size());
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][3]->getHandle(), pipelineData->pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(DeferredShadingPushConstants), &deferredShadingPushConstants);

	std::vector<VkDescriptorSet> descriptorSets =
	{
		globalDescriptorSets[currentFrame]->getHandle(),
		geometryBufferDescriptorSets[currentFrame]->getHandle(),
		allGltfMaterialSamplersDescriptorSet->getHandle(),
		gltfMaterialDescriptorSet->getHandle()
	};
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][3]->getHandle(), pipelineData->pipeline->getBindPoint(), pipelineData->pipelineState->getPipelineLayout().getHandle(), 0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, NULL);

	// Draw full screen quad and process geometry buffer in fragment shader
	vkCmdDraw(frameData.commandBuffers[currentFrame][3]->getHandle(), 3, 1, 0, 0);
}

void MainApp::initializeBufferData()
{
	CameraData cameraData{};
	cameraData.view = cameraController->getCamera()->getView();
	cameraData.proj = cameraController->getCamera()->getProjection();

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		cameraBuffers[frame]->update(&cameraData, sizeof(CameraData));
		lightBuffers[frame]->update(sceneLights.data(), sizeof(LightData) * sceneLights.size());

		ObjInstance *objInstanceSSBO = static_cast<ObjInstance *>(objInstanceBuffers[frame]->map());
		for (int instanceIndex = 0; instanceIndex < objInstances.size(); instanceIndex++)
		{
			objInstanceSSBO[instanceIndex].transform = objInstances[instanceIndex].transform;
			objInstanceSSBO[instanceIndex].transformIT = objInstances[instanceIndex].transformIT;
			objInstanceSSBO[instanceIndex].objIndex = objInstances[instanceIndex].objIndex;
			objInstanceSSBO[instanceIndex].textureOffset = objInstances[instanceIndex].textureOffset;
			objInstanceSSBO[instanceIndex].vertices = objInstances[instanceIndex].vertices;
			objInstanceSSBO[instanceIndex].indices = objInstances[instanceIndex].indices;
			objInstanceSSBO[instanceIndex].materials = objInstances[instanceIndex].materials;
			objInstanceSSBO[instanceIndex].materialIndices = objInstances[instanceIndex].materialIndices;
		}
		objInstanceBuffers[frame]->flush();
	}

	GltfInstance *gtlfInstanceSSBO = static_cast<GltfInstance *>(gltfInstanceBuffer->map());
	for (int instanceIndex = 0; instanceIndex < gltfInstances.size(); instanceIndex++)
	{
		gtlfInstanceSSBO[instanceIndex].transform = gltfInstances[instanceIndex].transform;
		gtlfInstanceSSBO[instanceIndex].modelIndex = gltfInstances[instanceIndex].modelIndex;
	}
	gltfInstanceBuffer->flush();
}

void MainApp::updateGltfAnimations(float deltaTime)
{
	for (GltfModelRenderingData &modelData : gltfModelRenderingDataList)
	{
		std::vector<gltf::Animation> &animations = modelData.gltfModel.animations;
		if (animations.empty())
		{
			continue;
		}

		if (modelData.activeAnimationIndex >= animations.size())
		{
			modelData.activeAnimationIndex = 0;
		}

		const gltf::Animation &animation = animations[modelData.activeAnimationIndex];
		if (animation.start > animation.end)
		{
			continue;
		}

		const float duration = animation.end - animation.start;
		if (duration > 0.0f)
		{
			modelData.animationTime = std::fmod(modelData.animationTime + deltaTime, duration);
			modelData.gltfModel.updateAnimation(modelData.activeAnimationIndex, animation.start + modelData.animationTime, to_u32(currentFrame));
		}
		else
		{
			modelData.gltfModel.updateAnimation(modelData.activeAnimationIndex, animation.start, to_u32(currentFrame));
		}
	}
}

void MainApp::dataUpdatePerFrame()
{
	bool hasCameraUpdated = cameraController->getCamera()->isUpdated();
	cameraController->getCamera()->resetUpdatedFlag();

	if (hasCameraUpdated)
	{
		// Update the camera buffer
		CameraData cameraData{};
		cameraData.view = cameraController->getCamera()->getView();
		cameraData.proj = cameraController->getCamera()->getProjection();

		cameraBuffers[currentFrame]->update(&cameraData, sizeof(CameraData));
	}

	if (haveLightsUpdated)
	{
		// Update the light buffer
		lightBuffers[currentFrame]->update(sceneLights.data(), sizeof(LightData) * sceneLights.size());

		// Static shadow maps depend on light position/type/slot, so rebuild the cached layers.
		staticShadowMapsDirty = true;
		haveLightsUpdated = false;
	}

	// TAA bookkeeping; the frame counter drives both the jitter sequence and the history blend weight
	const bool taaActive = temporalAntiAliasingEnabled && activeRenderingTechnique == RenderingTechnique::FORWARD;
	if (taaActive)
	{
		// Geometry revealed by a camera move cannot be reprojected out of the history, so start over for a frame
		if (hasCameraUpdated)
		{
			resetFrameSinceViewChange();
		}
		taaPushConstants.frameSinceViewChange += 1;
		raytracingPushConstants.frameSinceViewChange += 1;
	}
	else
	{
		taaPushConstants.frameSinceViewChange = 0;
		taaPushConstants.jitter = glm::vec2(0.0f);
		raytracingPushConstants.frameSinceViewChange = 0;
	}
}

void MainApp::updateShadowData()
{
	shadowData = ShadowData{};
	shadowData.shadowFlags.x = shadowMapsDisabled ? 0.0f : 1.0f;
	if (shadowMapsDisabled)
	{
		shadowDataBuffers[currentFrame]->update(&shadowData, sizeof(ShadowData));
		return;
	}

	const Camera &camera = *cameraController->getCamera();
	const glm::vec3 cameraPosition = camera.getPosition();
	const glm::vec3 cameraForward = camera.getViewDirection();
	const glm::mat4 cameraViewTranspose = glm::transpose(camera.getView());
	const glm::vec3 cameraRight = glm::vec3(cameraViewTranspose[0]);
	const glm::vec3 cameraUp = glm::vec3(cameraViewTranspose[1]);
	const float tanHalfFov = std::tan(glm::radians(camera.getFovY()) * 0.5f);
	const float aspect = camera.getAspect();

	const LightData *directionalLight = nullptr;
	for (const LightData &light : sceneLights)
	{
		if (light.type == LightType::Directional)
		{
			directionalLight = &light;
			break;
		}
	}

	shadowData.cascadeParams = glm::vec4(0.0f, shadowNormalBiasWorld, csmShadowTexelSize, 0.0f);

	// CSM frustum construction. Each cascade gets an orthographic light matrix fitted around one camera slice;
	// the same matrix is used to render that cascade's shadow map and to cull casters for it.
	if (directionalLight)
	{
		const glm::vec3 lightDirection = glm::normalize(glm::vec3(
			std::sin(glm::radians(directionalLight->rotation.x)) * std::cos(glm::radians(directionalLight->rotation.y)),
			std::sin(glm::radians(directionalLight->rotation.y)),
			std::cos(glm::radians(directionalLight->rotation.x)) * std::cos(glm::radians(directionalLight->rotation.y))));

		const float nearClip = camera.getClipNear();
		const float farClip = camera.getClipFar();
		// Keep the depth range wide enough to include casters between the light and the camera slice, not just the
		// slice itself. Culling uses these planes, so an off-screen occluder must remain inside the volume.
		const float lightViewDistance = farClip * shadowCascadeViewDistanceScale + shadowCascadeViewDistanceMargin;
		const float lightDepthFar = lightViewDistance * shadowCascadeDepthScale + shadowCascadeDepthMargin;
		const float lightDepthRange = lightDepthFar - shadowMapNearPlane;
		// Store the depth bias in world units. The orthographic depth range is large so off-screen casters
		// between the sun and the camera slice are included, so a fixed normalized bias would erase small shadows.
		shadowData.cascadeParams.x = shadowDepthBiasWorld / lightDepthRange;
		shadowData.cascadeParams.w = lightDepthRange;
		float cascadeNear = nearClip;
		for (uint32_t cascade = 0u; cascade < shadowCascadeCount; ++cascade)
		{
			const float p = static_cast<float>(cascade + 1u) / static_cast<float>(shadowCascadeCount);
			const float logSplit = nearClip * std::pow(farClip / nearClip, p);
			const float uniformSplit = nearClip + (farClip - nearClip) * p;
			const float cascadeFar = glm::mix(uniformSplit, logSplit, shadowCascadeLogBlend);
			shadowData.cascadeSplits[cascade] = cascadeFar;

			std::array<glm::vec3, 8> corners;
			for (uint32_t corner = 0u; corner < 8u; ++corner)
			{
				const float distance = (corner < 4u) ? cascadeNear : cascadeFar;
				const float signX = (corner & 1u) ? 1.0f : -1.0f;
				const float signY = (corner & 2u) ? 1.0f : -1.0f;
				const glm::vec3 sliceCenter = cameraPosition + cameraForward * distance;
				corners[corner] = sliceCenter + cameraRight * (signX * tanHalfFov * aspect * distance) + cameraUp * (signY * tanHalfFov * distance);
			}

			glm::vec3 center{ 0.0f };
			for (const glm::vec3 &corner : corners)
			{
				center += corner;
			}
			center /= static_cast<float>(corners.size());

			const glm::vec3 lightUp = std::abs(glm::dot(lightDirection, glm::vec3(0.0f, 1.0f, 0.0f))) > shadowUpVectorParallelThreshold
				? glm::vec3(1.0f, 0.0f, 0.0f)
				: glm::vec3(0.0f, 1.0f, 0.0f);
			const glm::mat4 lightView = glm::lookAt(center + lightDirection * lightViewDistance, center, lightUp);

			glm::vec3 minCorner(std::numeric_limits<float>::max());
			glm::vec3 maxCorner(std::numeric_limits<float>::lowest());
			for (const glm::vec3 &corner : corners)
			{
				const glm::vec3 lightSpaceCorner = glm::vec3(lightView * glm::vec4(corner, 1.0f));
				minCorner = glm::min(minCorner, lightSpaceCorner);
				maxCorner = glm::max(maxCorner, lightSpaceCorner);
			}

			// Snap the light-space bounds to whole texels to keep cascade edges from crawling as the camera moves.
			float extentX = maxCorner.x - minCorner.x;
			float extentY = maxCorner.y - minCorner.y;
			const float texelSize = std::max(std::max(extentX, extentY) / static_cast<float>(shadowCascadeSize), shadowCascadeMinTexelSize);
			minCorner.x = std::floor(minCorner.x / texelSize) * texelSize;
			minCorner.y = std::floor(minCorner.y / texelSize) * texelSize;
			extentX = std::ceil(extentX / texelSize) * texelSize;
			extentY = std::ceil(extentY / texelSize) * texelSize;
			maxCorner.x = minCorner.x + extentX;
			maxCorner.y = minCorner.y + extentY;

			const float nearPlane = shadowMapNearPlane;
			const float farPlane = lightDepthFar;
			const glm::mat4 lightProjection = glm::ortho(minCorner.x, maxCorner.x, minCorner.y, maxCorner.y, nearPlane, farPlane);
			shadowData.directionalViewProj[cascade] = lightProjection * lightView;
			cascadeNear = cascadeFar;
		}
	}

	const std::array<glm::vec3, pointShadowFaceCount> cubeFaceDirections{
		glm::vec3(1.0f, 0.0f, 0.0f), glm::vec3(-1.0f, 0.0f, 0.0f),
		glm::vec3(0.0f, 1.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
		glm::vec3(0.0f, 0.0f, 1.0f), glm::vec3(0.0f, 0.0f, -1.0f)
	};
	const std::array<glm::vec3, pointShadowFaceCount> cubeFaceUps{
		glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f),
		glm::vec3(0.0f, 0.0f, 1.0f), glm::vec3(0.0f, 0.0f, 1.0f),
		glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f)
	};

	// Point-light cube-map frustum construction. Each point light owns six 90-degree perspective faces; the
	// resulting face matrices are used both to render the face and to cull casters against that face's frustum.
	for (const LightData &light : sceneLights)
	{
		const int shadowSlot = light.shadowInfo.x;
		if (light.type != LightType::Point || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxPointShadowLights))
		{
			continue;
		}

		const float nearPlane = shadowMapNearPlane;
		const float farPlane = shadowMapDefaultFarPlane;
		shadowData.pointLightPosition[shadowSlot] = glm::vec4(light.position, light.lightSize.x);
		shadowData.pointLightParams[shadowSlot] = glm::vec4(nearPlane, farPlane, shadowDepthBiasWorld, pointShadowTexelSize);

		const glm::mat4 pointProjection = glm::perspective(glm::radians(cubeShadowFaceFovDegrees), 1.0f, nearPlane, farPlane);
		for (uint32_t face = 0u; face < pointShadowFaceCount; ++face)
		{
			const glm::mat4 pointView = glm::lookAt(light.position, light.position + cubeFaceDirections[face], cubeFaceUps[face]);
			shadowData.pointViewProj[static_cast<size_t>(shadowSlot) * pointShadowFaceCount + face] = pointProjection * pointView;
		}
	}

	// Spot-light cube-map frustum construction. Wide spot cones (up to a full hemisphere) cannot fit in a single
	// perspective map without wasting almost all of its resolution, so every spot uses the same six 90-degree
	// cube faces as a point light and the shader selects the face containing the shaded point.
	for (const LightData &light : sceneLights)
	{
		const int shadowSlot = light.shadowInfo.x;
		if (light.type != LightType::Spot || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxSpotShadowLights))
		{
			continue;
		}

		const float nearPlane = shadowMapNearPlane;
		const float farPlane = light.range > 0.0f ? std::max(light.range, nearPlane + shadowMapMinDepthSpan) : shadowMapDefaultFarPlane;
		const glm::mat4 spotProjection = glm::perspective(glm::radians(cubeShadowFaceFovDegrees), 1.0f, nearPlane, farPlane);
		shadowData.spotParams[shadowSlot] = glm::vec4(nearPlane, farPlane, shadowDepthBiasWorld, spotShadowTexelSize);
		for (uint32_t face = 0u; face < spotShadowFaceCount; ++face)
		{
			const glm::mat4 spotView = glm::lookAt(light.position, light.position + cubeFaceDirections[face], cubeFaceUps[face]);
			shadowData.spotViewProj[static_cast<size_t>(shadowSlot) * spotShadowFaceCount + face] = spotProjection * spotView;
		}
	}

	shadowDataBuffers[currentFrame]->update(&shadowData, sizeof(ShadowData));
}

// TODO: as opposed to doing slot based binding of descriptor sets which leads to multiple vkCmdBindDescriptorSets calls per drawcall, you can use
// frequency based descriptor sets and use dynamicOffsetCount: see https://zeux.io/2020/02/27/writing-an-efficient-vulkan-renderer/, or just bindless decriptors altogether
void MainApp::rasterizeObj()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Rasterize");

	PipelineData &pipelineData = pipelines.offscreen;

	// Bind the pipeline
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// Global data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &globalDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);

	// Object data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);

	// Texture descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 2u, 1u, &textureDescriptorSet->getHandle(), 0u, nullptr);

	// Taa data descriptor
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 3u, 1u, &taaDescriptorSets[getTaaSetIndex()]->getHandle(), 0u, nullptr);

	// Push constants
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(TaaPushConstants), &taaPushConstants);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(TaaPushConstants), sizeof(RasterizationPushConstants), &rasterizationPushConstants);

	// Bind vertices, indices and call the draw method
	uint64_t lastObjIndex{ 0ull };
	for (uint32_t index = 0u; index < objInstances.size(); index++)
	{
		ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objInstances[index].objIndex];
		// Bind the vertex and index buffers if the instance model is different from the previous one (we always bind for the first one)
		if (index == 0 || objInstances[index].objIndex != lastObjIndex)
		{
			VkBuffer vertexBuffers[] = { objModelRenderingData.vertexBuffer->getHandle() };
			VkDeviceSize offsets[] = { 0ull };
			vkCmdBindVertexBuffers(frameData.commandBuffers[currentFrame][0]->getHandle(), 0u, 1u, vertexBuffers, offsets);
			vkCmdBindIndexBuffer(frameData.commandBuffers[currentFrame][0]->getHandle(), objModelRenderingData.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);

			lastObjIndex = objInstances[index].objIndex;
		}

		vkCmdDrawIndexed(frameData.commandBuffers[currentFrame][0]->getHandle(), to_u32(objModelRenderingData.indicesCount), 1u, 0u, 0, index);
	}

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][0]->getHandle());
}

void MainApp::rasterizeObjDeferred()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Rasterize OBJ G-buffer");

	PipelineData &pipelineData = pipelines.mrtGeometryBufferObj;
	const VkCommandBuffer commandBuffer = frameData.commandBuffers[currentFrame][0]->getHandle();

	vkCmdBindPipeline(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// Global data (camera) and object data (per-instance transforms and material buffer addresses)
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &globalDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);

	uint64_t lastObjIndex{ 0ull };
	for (uint32_t index = 0u; index < objInstances.size(); index++)
	{
		ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objInstances[index].objIndex];
		// Bind the vertex and index buffers and the model's material range if the instance model is different from the previous one
		if (index == 0u || objInstances[index].objIndex != lastObjIndex)
		{
			VkBuffer vertexBuffers[] = { objModelRenderingData.vertexBuffer->getHandle() };
			VkDeviceSize offsets[] = { 0ull };
			vkCmdBindVertexBuffers(commandBuffer, 0u, 1u, vertexBuffers, offsets);
			vkCmdBindIndexBuffer(commandBuffer, objModelRenderingData.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);

			mrtGeometryBufferObjPushConstants.materialOffset = static_cast<int>(objModelRenderingData.materialBufferOffset);
			vkCmdPushConstants(commandBuffer, pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(MrtGeometryBufferObjPushConstants), &mrtGeometryBufferObjPushConstants);

			lastObjIndex = objInstances[index].objIndex;
		}

		vkCmdDrawIndexed(commandBuffer, to_u32(objModelRenderingData.indicesCount), 1u, 0u, 0, index);
	}

	debugUtilEndLabel(commandBuffer);
}

// Dynamic glTF caster path for one shadow camera (skinned, morph-targeted, or transform-animated nodes).
// Static glTF casters are submitted through drawGltfStaticShadowCasters using indirect draws.
void MainApp::drawGltfShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj)
{
	const ShadowFrustum shadowFrustum = createShadowFrustum(viewProj);
	vkCmdBindPipeline(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	const VkDescriptorSet staticSets[2]{ allGltfMaterialSamplersDescriptorSet->getHandle(), gltfMaterialDescriptorSet->getHandle() };
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 2u, 2u, staticSets, 0u, nullptr);

	ShadowPushConstants pushConstants{};
	pushConstants.viewProj = viewProj;
	pushConstants.materialIndex = -1;

	uint64_t lastModelIndex{ std::numeric_limits<uint64_t>::max() };
	for (uint32_t instanceIndex = 0u; instanceIndex < gltfInstances.size(); ++instanceIndex)
	{
		const GltfModelRenderingData &modelData = gltfModelRenderingDataList[gltfInstances[instanceIndex].modelIndex];
		if (!modelData.hasDynamicShadowCasters)
		{
			continue;
		}
		if (instanceIndex == 0u || gltfInstances[instanceIndex].modelIndex != lastModelIndex)
		{
			const VkBuffer vertexBuffer = modelData.gltfModel.vertexBuffer->getHandle();
			const VkDeviceSize offset = 0ull;
			vkCmdBindVertexBuffers(commandBuffer, 0u, 1u, &vertexBuffer, &offset);
			if (modelData.gltfModel.indexBuffer->getHandle() != VK_NULL_HANDLE)
			{
				vkCmdBindIndexBuffer(commandBuffer, modelData.gltfModel.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);
			}
			lastModelIndex = gltfInstances[instanceIndex].modelIndex;
		}

		const auto drawNode = [&](const auto &self, vulkr::gltf::Node *node) -> void
		{
			if (node->mesh)
			{
				const glm::mat4 nodeWorld = gltfInstances[instanceIndex].transform * node->mesh->uniformBlock.matrix;
				const bool nodeIsAnimated = node->index < modelData.animatedNodeFlags.size() && modelData.animatedNodeFlags[node->index];
				bool nodeSetBound = false;
				for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
				{
					const bool isDynamicCaster = node->skin != nullptr || primitive->morphInfo.w > 0u || nodeIsAnimated;
					if (!isDynamicCaster)
					{
						continue;
					}

					// Skinned and morph-target geometry can move outside its rest-pose bounds; keep it conservative.
					const bool hasDeformation = node->skin != nullptr || primitive->morphInfo.w > 0u;
					if (!hasDeformation && primitive->bb.valid && !boundsIntersectFrustum(shadowFrustum, primitive->bb.min, primitive->bb.max, nodeWorld))
					{
						continue;
					}

					if (!nodeSetBound)
					{
						const VkDescriptorSet nodeSet = node->mesh->uniformBuffer.descriptorSets[currentFrame];
						vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 1u, 1u, &nodeSet, 0u, nullptr);
						nodeSetBound = true;
					}

					pushConstants.materialIndex = static_cast<int>(modelData.materialBufferOffset + primitive->material.index);
					pushConstants.morphInfo = primitive->morphInfo;
					vkCmdPushConstants(commandBuffer, pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ShadowPushConstants), &pushConstants);

					if (primitive->hasIndices)
					{
						vkCmdDrawIndexed(commandBuffer, primitive->indexCount, 1u, primitive->firstIndex, 0, instanceIndex);
					}
					else
					{
						vkCmdDraw(commandBuffer, primitive->vertexCount, 1u, primitive->firstVertex, instanceIndex);
					}
				}
			}

			for (vulkr::gltf::Node *child : node->children)
			{
				self(self, child);
			}
		};

		for (vulkr::gltf::Node *node : modelData.gltfModel.nodes)
		{
			drawNode(drawNode, node);
		}
	}
}

void MainApp::drawGltfStaticShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj)
{
	const ShadowFrustum shadowFrustum = createShadowFrustum(viewProj);
	vkCmdBindPipeline(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);
	const VkDescriptorSet staticSets[2]{ allGltfMaterialSamplersDescriptorSet->getHandle(), gltfMaterialDescriptorSet->getHandle() };
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 2u, 2u, staticSets, 0u, nullptr);

	ShadowPushConstants pushConstants{};
	pushConstants.viewProj = viewProj;
	pushConstants.materialIndex = -1;
	vkCmdPushConstants(commandBuffer, pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ShadowPushConstants), &pushConstants);

	ShadowDrawData *drawData = static_cast<ShadowDrawData *>(shadowDrawDataBuffers[currentFrame]->map());
	VkDrawIndexedIndirectCommand *indirectCommands = static_cast<VkDrawIndexedIndirectCommand *>(shadowIndirectBuffers[currentFrame]->map());

	for (uint32_t modelIndex = 0u; modelIndex < gltfModelRenderingDataList.size(); ++modelIndex)
	{
		const GltfModelRenderingData &modelData = gltfModelRenderingDataList[modelIndex];
		if (!modelData.hasStaticShadowCasters)
		{
			continue;
		}
		const uint32_t indirectBatchStart = shadowIndirectCursor;
		uint32_t indexedDrawCount{ 0u };
		std::vector<VkDrawIndirectCommand> nonIndexedCommands;

		for (uint32_t instanceIndex = 0u; instanceIndex < gltfInstances.size(); ++instanceIndex)
		{
			if (gltfInstances[instanceIndex].modelIndex != modelIndex)
			{
				continue;
			}

			const auto drawNode = [&](const auto &self, vulkr::gltf::Node *node) -> void
			{
				if (node->mesh)
				{
					const glm::mat4 nodeWorld = gltfInstances[instanceIndex].transform * node->mesh->uniformBlock.matrix;
					const bool nodeIsAnimated = node->index < modelData.animatedNodeFlags.size() && modelData.animatedNodeFlags[node->index];
					for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
					{
						const bool isDynamicCaster = node->skin != nullptr || primitive->morphInfo.w > 0u || nodeIsAnimated;
						if (isDynamicCaster)
						{
							continue;
						}

						if (primitive->bb.valid && !boundsIntersectFrustum(shadowFrustum, primitive->bb.min, primitive->bb.max, nodeWorld))
						{
							continue;
						}

						if (shadowDrawDataCursor >= shadowDrawDataCapacity)
						{
							LOGEANDABORT("Shadow draw data capacity exceeded");
						}
						const uint32_t drawIndex = shadowDrawDataCursor++;
						drawData[drawIndex].worldMatrix = nodeWorld;
						drawData[drawIndex].materialInfo = glm::uvec4(modelData.materialBufferOffset + primitive->material.index, 0u, 0u, 0u);

						if (primitive->hasIndices)
						{
							if (shadowIndirectCursor >= shadowIndirectCommandCapacity)
							{
								LOGEANDABORT("Shadow indirect command capacity exceeded");
							}
							VkDrawIndexedIndirectCommand &command = indirectCommands[shadowIndirectCursor++];
							command.indexCount = primitive->indexCount;
							command.instanceCount = 1u;
							command.firstIndex = primitive->firstIndex;
							command.vertexOffset = 0;
							command.firstInstance = drawIndex;
							++indexedDrawCount;
						}
						else
						{
							nonIndexedCommands.push_back(VkDrawIndirectCommand{ primitive->vertexCount, 1u, primitive->firstVertex, drawIndex });
						}
					}
				}
				for (vulkr::gltf::Node *child : node->children)
				{
					self(self, child);
				}
			};

			for (vulkr::gltf::Node *node : modelData.gltfModel.nodes)
			{
				drawNode(drawNode, node);
			}
		}

		if (indexedDrawCount == 0u && nonIndexedCommands.empty())
		{
			continue;
		}

		const VkBuffer vertexBuffer = modelData.gltfModel.vertexBuffer->getHandle();
		const VkDeviceSize offset = 0ull;
		vkCmdBindVertexBuffers(commandBuffer, 0u, 1u, &vertexBuffer, &offset);
		if (modelData.gltfModel.indexBuffer->getHandle() != VK_NULL_HANDLE)
		{
			vkCmdBindIndexBuffer(commandBuffer, modelData.gltfModel.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);
		}

		if (indexedDrawCount > 0u)
		{
			const VkDeviceSize indirectOffset = static_cast<VkDeviceSize>(indirectBatchStart) * sizeof(VkDrawIndexedIndirectCommand);
			vkCmdDrawIndexedIndirect(commandBuffer, shadowIndirectBuffers[currentFrame]->getHandle(), indirectOffset, indexedDrawCount, sizeof(VkDrawIndexedIndirectCommand));
		}
		for (const VkDrawIndirectCommand &command : nonIndexedCommands)
		{
			vkCmdDraw(commandBuffer, command.vertexCount, command.instanceCount, command.firstVertex, command.firstInstance);
		}
	}
}

// OBJ caster path for one shadow camera. The same per-cascade/per-cube-face frustum is used to reject whole
// transformed OBJ instances, and visible instances of each model are submitted as one indirect draw.
void MainApp::drawObjShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj, ShadowCasterFilter filter)
{
	const ShadowFrustum shadowFrustum = createShadowFrustum(viewProj);
	vkCmdBindPipeline(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());
	vkCmdBindDescriptorSets(commandBuffer, pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0u, 1u, &objectDescriptorSets[currentFrame]->getHandle(), 0u, nullptr);

	ShadowPushConstants pushConstants{};
	pushConstants.viewProj = viewProj;
	pushConstants.materialIndex = -1;
	vkCmdPushConstants(commandBuffer, pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0u, sizeof(ShadowPushConstants), &pushConstants);

	VkDrawIndexedIndirectCommand *indirectCommands = static_cast<VkDrawIndexedIndirectCommand *>(shadowIndirectBuffers[currentFrame]->map());
	const uint32_t particleBegin = static_cast<uint32_t>(computeParticlesPushConstants.startingIndex);
	const uint32_t particleCount = static_cast<uint32_t>(computeParticlesPushConstants.particleCount);
	const uint32_t particleEnd = particleBegin + particleCount;
	const bool hasParticleBatch = particleCount > 0u && particleEnd <= objInstances.size();
	const uint32_t particleModelIndex = hasParticleBatch ? static_cast<uint32_t>(objInstances[particleBegin].objIndex) : std::numeric_limits<uint32_t>::max();

	for (uint32_t objModelIndex = 0u; objModelIndex < objModelRenderingDataList.size(); ++objModelIndex)
	{
		const ObjModelRenderingData &modelData = objModelRenderingDataList[objModelIndex];
		const uint32_t batchStart = shadowIndirectCursor;
		uint32_t drawCount{ 0u };

		for (uint32_t instanceIndex = 0u; instanceIndex < objInstances.size(); ++instanceIndex)
		{
			if (objInstances[instanceIndex].objIndex != objModelIndex)
			{
				continue;
			}

			const bool isDynamicCaster = instanceIndex < objInstanceDynamicShadow.size() && objInstanceDynamicShadow[instanceIndex];
			if ((filter == ShadowCasterFilter::STATIC && isDynamicCaster) ||
				(filter == ShadowCasterFilter::DYNAMIC && !isDynamicCaster))
			{
				continue;
			}

			// Particle transforms are integrated on the GPU, so their instanced transforms cannot be culled
			// cheaply on the host. They are submitted below as one batched instanced draw instead.
			const bool isParticle = instanceIndex >= particleBegin && instanceIndex < particleEnd;
			if (isParticle)
			{
				continue;
			}

			if (modelData.boundsValid && !boundsIntersectFrustum(shadowFrustum, modelData.boundsMin, modelData.boundsMax, objInstances[instanceIndex].transform))
			{
				continue;
			}

			if (shadowIndirectCursor >= shadowIndirectCommandCapacity)
			{
				LOGEANDABORT("Shadow indirect command capacity exceeded");
			}
			VkDrawIndexedIndirectCommand &command = indirectCommands[shadowIndirectCursor++];
			command.indexCount = to_u32(modelData.indicesCount);
			command.instanceCount = 1u;
			command.firstIndex = 0u;
			command.vertexOffset = 0;
			command.firstInstance = instanceIndex;
			++drawCount;
		}

		// All particle instances share the same model and occupy one contiguous instance range, so a single
		// instanced indirect draw updates their shadow casters without a per-face CPU loop over every particle.
		if (hasParticleBatch && filter != ShadowCasterFilter::STATIC && objModelIndex == particleModelIndex)
		{
			if (shadowIndirectCursor >= shadowIndirectCommandCapacity)
			{
				LOGEANDABORT("Shadow indirect command capacity exceeded");
			}
			VkDrawIndexedIndirectCommand &command = indirectCommands[shadowIndirectCursor++];
			command.indexCount = to_u32(modelData.indicesCount);
			command.instanceCount = particleCount;
			command.firstIndex = 0u;
			command.vertexOffset = 0;
			command.firstInstance = particleBegin;
			++drawCount;
		}

		if (drawCount > 0u)
		{
			const VkBuffer vertexBuffer = modelData.vertexBuffer->getHandle();
			const VkDeviceSize offset = 0ull;
			vkCmdBindVertexBuffers(commandBuffer, 0u, 1u, &vertexBuffer, &offset);
			vkCmdBindIndexBuffer(commandBuffer, modelData.indexBuffer->getHandle(), 0ull, VK_INDEX_TYPE_UINT32);
			const VkDeviceSize indirectOffset = static_cast<VkDeviceSize>(batchStart) * sizeof(VkDrawIndexedIndirectCommand);
			vkCmdDrawIndexedIndirect(commandBuffer, shadowIndirectBuffers[currentFrame]->getHandle(), indirectOffset, drawCount, sizeof(VkDrawIndexedIndirectCommand));
		}
	}
}

void MainApp::renderShadowMaps()
{
	VkCommandBuffer commandBuffer = frameData.commandBuffers[currentFrame][0]->getHandle();
	const VkExtent2D csmExtent{ shadowCascadeSize, shadowCascadeSize };
	const VkExtent2D pointExtent{ pointShadowMapSize, pointShadowMapSize };
	const VkExtent2D spotExtent{ spotShadowMapSize, spotShadowMapSize };
	const std::vector<VkClearValue> clearValues{ VkClearValue{ .depthStencil = { shadowMapClearDepth, 0u } } };
	shadowDrawDataCursor = 0u;
	shadowIndirectCursor = 0u;

	bool hasDirectionalLight = false;
	for (const LightData &light : sceneLights)
	{
		if (light.type == LightType::Directional)
		{
			hasDirectionalLight = true;
			break;
		}
	}

	debugUtilBeginLabel(commandBuffer, "Shadow maps");
	const auto beginShadowPass = [&](Framebuffer &framebuffer, VkExtent2D extent)
	{
		// Each depth-only pass reuses the same vertex/index buffers. Render-pass dependencies only order
		// attachment accesses, so make the previous pass's vertex/index reads visible before the next pass
		// starts writing its depth attachment.
		frameData.commandBuffers[currentFrame][0]->memoryBarrier(
			VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		frameData.commandBuffers[currentFrame][0]->beginRenderPass(*shadowRenderPass.renderPass, framebuffer, extent, clearValues, VK_SUBPASS_CONTENTS_INLINE);
	};

	// CSM: one pass per cascade. The shadow caster paths derive that cascade's orthographic culling frustum
	// from directionalViewProj[cascade] and reject casters outside that cascade's box.
	if (hasDirectionalLight)
	{
		for (uint32_t cascade = 0u; cascade < shadowCascadeCount; ++cascade)
		{
			beginShadowPass(*csmShadowFramebuffers[currentFrame][cascade], csmExtent);
			drawGltfStaticShadowCasters(commandBuffer, pipelines.shadowGltfStatic, shadowData.directionalViewProj[cascade]);
			drawGltfShadowCasters(commandBuffer, pipelines.shadowGltf, shadowData.directionalViewProj[cascade]);
			drawObjShadowCasters(commandBuffer, pipelines.shadowObj, shadowData.directionalViewProj[cascade], ShadowCasterFilter::ALL);
			frameData.commandBuffers[currentFrame][0]->endRenderPass();
		}
	}

	for (const LightData &light : sceneLights)
	{
		const int shadowSlot = light.shadowInfo.x;
		if (light.type != LightType::Point || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxPointShadowLights))
		{
			continue;
		}

		// Point-light cube map: one pass per face. Only the dynamic caster layer is refreshed here; the static
		// layer is cached by renderStaticShadowMaps and sampled as a second depth map.
		// Each pass culls against that face's 90-degree perspective frustum derived from pointViewProj[shadowIndex].
		for (uint32_t face = 0u; face < pointShadowFaceCount; ++face)
		{
			const uint32_t shadowIndex = static_cast<uint32_t>(shadowSlot) * pointShadowFaceCount + face;
			beginShadowPass(*pointShadowFramebuffers[currentFrame][shadowIndex], pointExtent);
			drawGltfShadowCasters(commandBuffer, pipelines.shadowGltfPoint, shadowData.pointViewProj[shadowIndex]);
			drawObjShadowCasters(commandBuffer, pipelines.shadowObjPoint, shadowData.pointViewProj[shadowIndex], ShadowCasterFilter::DYNAMIC);
			frameData.commandBuffers[currentFrame][0]->endRenderPass();
		}
	}

	for (const LightData &light : sceneLights)
	{
		const int shadowSlot = light.shadowInfo.x;
		if (light.type != LightType::Spot || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxSpotShadowLights))
		{
			continue;
		}

		// Spot-light cube map: one pass per 90-degree face. As with point lights, only the dynamic caster
		// layer is refreshed here; cached static casters are rendered by renderStaticShadowMaps.
		for (uint32_t face = 0u; face < spotShadowFaceCount; ++face)
		{
			const uint32_t shadowIndex = static_cast<uint32_t>(shadowSlot) * spotShadowFaceCount + face;
			beginShadowPass(*spotShadowFramebuffers[currentFrame][shadowIndex], spotExtent);
			drawGltfShadowCasters(commandBuffer, pipelines.shadowGltfSpot, shadowData.spotViewProj[shadowIndex]);
			drawObjShadowCasters(commandBuffer, pipelines.shadowObjSpot, shadowData.spotViewProj[shadowIndex], ShadowCasterFilter::DYNAMIC);
			frameData.commandBuffers[currentFrame][0]->endRenderPass();
		}
	}

	// Publish all depth writes before the forward/deferred fragment shaders sample the maps.
	frameData.commandBuffers[currentFrame][0]->memoryBarrier(
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_SHADER_READ_BIT);
	shadowDrawDataBuffers[currentFrame]->flush();
	shadowIndirectBuffers[currentFrame]->flush();
	debugUtilEndLabel(commandBuffer);
}

void MainApp::renderStaticShadowMaps()
{
	if (!staticShadowMapsDirty)
	{
		return;
	}

	bool hasShadowedPointLight = false;
	bool hasShadowedSpotLight = false;
	for (const LightData &light : sceneLights)
	{
		if (light.type == LightType::Point && light.shadowInfo.x >= 0 && light.shadowInfo.x < static_cast<int>(maxPointShadowLights))
		{
			hasShadowedPointLight = true;
		}
		else if (light.type == LightType::Spot && light.shadowInfo.x >= 0 && light.shadowInfo.x < static_cast<int>(maxSpotShadowLights))
		{
			hasShadowedSpotLight = true;
		}
	}

	if (!hasShadowedPointLight && !hasShadowedSpotLight)
	{
		staticShadowMapsDirty = false;
		return;
	}

	// The static maps are shared by both frames in flight. Invalidate them only after all earlier submissions
	// have finished reading, then publish the new depth maps before the main pass starts.
	device->waitIdle();

	CommandBuffer &commandBuffer = *frameData.commandBuffers[currentFrame][0];
	commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	debugUtilBeginLabel(commandBuffer.getHandle(), "Static shadow maps");
	shadowDrawDataCursor = 0u;
	shadowIndirectCursor = 0u;

	const VkExtent2D pointExtent{ pointShadowMapSize, pointShadowMapSize };
	const VkExtent2D spotExtent{ spotShadowMapSize, spotShadowMapSize };
	const std::vector<VkClearValue> clearValues{ VkClearValue{ .depthStencil = { shadowMapClearDepth, 0u } } };
	const auto beginShadowPass = [&](Framebuffer &framebuffer, VkExtent2D extent)
	{
		commandBuffer.memoryBarrier(
			VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
			VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
			VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		commandBuffer.beginRenderPass(*shadowRenderPass.renderPass, framebuffer, extent, clearValues, VK_SUBPASS_CONTENTS_INLINE);
	};

	if (hasShadowedPointLight)
	{
		for (const LightData &light : sceneLights)
		{
			const int shadowSlot = light.shadowInfo.x;
			if (light.type != LightType::Point || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxPointShadowLights))
			{
				continue;
			}

			for (uint32_t face = 0u; face < pointShadowFaceCount; ++face)
			{
				const uint32_t shadowIndex = static_cast<uint32_t>(shadowSlot) * pointShadowFaceCount + face;
				beginShadowPass(*staticPointShadowFramebuffers[shadowIndex], pointExtent);
				drawGltfStaticShadowCasters(commandBuffer.getHandle(), pipelines.shadowGltfStaticPoint, shadowData.pointViewProj[shadowIndex]);
				drawObjShadowCasters(commandBuffer.getHandle(), pipelines.shadowObjPoint, shadowData.pointViewProj[shadowIndex], ShadowCasterFilter::STATIC);
				commandBuffer.endRenderPass();
			}
		}
	}

	if (hasShadowedSpotLight)
	{
		for (const LightData &light : sceneLights)
		{
			const int shadowSlot = light.shadowInfo.x;
			if (light.type != LightType::Spot || shadowSlot < 0 || shadowSlot >= static_cast<int>(maxSpotShadowLights))
			{
				continue;
			}

			for (uint32_t face = 0u; face < spotShadowFaceCount; ++face)
			{
				const uint32_t shadowIndex = static_cast<uint32_t>(shadowSlot) * spotShadowFaceCount + face;
				beginShadowPass(*staticSpotShadowFramebuffers[shadowIndex], spotExtent);
				drawGltfStaticShadowCasters(commandBuffer.getHandle(), pipelines.shadowGltfStaticSpot, shadowData.spotViewProj[shadowIndex]);
				drawObjShadowCasters(commandBuffer.getHandle(), pipelines.shadowObjSpot, shadowData.spotViewProj[shadowIndex], ShadowCasterFilter::STATIC);
				commandBuffer.endRenderPass();
			}
		}
	}

	commandBuffer.memoryBarrier(
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_SHADER_READ_BIT);
	shadowDrawDataBuffers[currentFrame]->flush();
	shadowIndirectBuffers[currentFrame]->flush();
	debugUtilEndLabel(commandBuffer.getHandle());
	commandBuffer.end();
	commandBuffer.submitAndWait(*m_graphicsQueue);
	commandBuffer.reset();

	staticShadowMapsDirty = false;
}

void MainApp::postProcess()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][1]->getHandle(), "Temporal Anti-Aliasing Resolve");

	PipelineData &pipelineData = pipelines.postProcess;

	// Bind the pipeline
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipeline->getHandle());

	// History, velocity and scene color images
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipeline->getBindPoint(), pipelineData.pipelineState->getPipelineLayout().getHandle(), 0, 1, &postProcessingDescriptorSets[getPostProcessSetIndex()]->getHandle(), 0, nullptr);

	// Push constants (image extent, jitter for this frame and the history frame, and the history weight)
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][1]->getHandle(), pipelineData.pipelineState->getPipelineLayout().getHandle(), VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostProcessPushConstants), &postProcessPushConstants);

	// Fullscreen triangle; every pixel of the render target is resolved
	vkCmdDraw(frameData.commandBuffers[currentFrame][1]->getHandle(), 3u, 1u, 0u, 0u);

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][1]->getHandle());
}

void MainApp::setupTimer()
{
	drawingTimer = std::make_unique<Timer>();
	drawingTimer->start();
}

float createHaltonSequence(uint32_t index, uint32_t base)
{
	float f = 1.0f;
	float r = 0.0f;
	uint32_t current = index;
	do
	{
		f = f / base;
		r = r + f * (current % base);
		current = static_cast<uint32_t>(glm::floor(current / base));
	} while (current > 0);
	return r;
}

void MainApp::initializeHaltonSequenceArray()
{
	// Centered samples in the [-0.5, 0.5] pixel range; a TAA jitter of a full pixel or more only blurs the image
	for (int i = 0; i < taaDepth; ++i)
	{
		haltonSequence[i] = glm::vec2(createHaltonSequence(i + 1, 2), createHaltonSequence(i + 1, 3)) - glm::vec2(0.5f);
	}
}

void MainApp::createInstance()
{
	m_instance = std::make_unique<Instance>(getName());
	g_instanceHandle = m_instance->getHandle();
}

void MainApp::createSurface()
{
	platform.createSurface(m_instance->getHandle());
	m_surface = platform.getSurface();
}

void MainApp::createDevice()
{
	std::unique_ptr<PhysicalDevice> physicalDevice = m_instance->getSuitablePhysicalDevice();

	m_workGroupSize = std::min(64u, physicalDevice->getProperties().limits.maxComputeWorkGroupSize[0]);

	device = std::make_unique<Device>(std::move(physicalDevice), m_surface, deviceExtensions);
}

void MainApp::createSwapchain()
{
	const std::set<VkImageUsageFlagBits> imageUsageFlags{ VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT };
	swapchain = std::make_unique<Swapchain>(*device, m_surface, VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR, VK_PRESENT_MODE_FIFO_KHR, imageUsageFlags, m_graphicsQueue->getFamilyIndex(), m_presentQueue->getFamilyIndex());

	postProcessPushConstants.imageExtent = glm::vec2(swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height);
}

void MainApp::setupCamera()
{
	cameraController = std::make_unique<CameraController>(swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height);
	cameraController->getCamera()->setPerspectiveProjection(45.0f, swapchain->getProperties().imageExtent.width / (float)swapchain->getProperties().imageExtent.height, 0.1f, 500.0f);
	cameraController->getCamera()->setView(glm::vec3(-26.368f, 3.581f, 4.543f), glm::vec3(-20.535f, 2.391f, 6.862f), glm::vec3(0.0f, 1.0f, 0.0f));
}

void MainApp::createMainRenderPass()
{
	std::vector<Attachment> attachments;
	// The post processing pass samples the output image, so it has to stay in the general layout for both the
	// rasterization and raytracing paths instead of the optimal color attachment layout.
	addAttachment(attachments, mainRenderPass.colorAttachments, createColorAttachment(outputImageViews[0]->getFormat(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mainRenderPass.colorAttachments, createColorAttachment(velocityImageViews[0]->getFormat(), VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mainRenderPass.depthStencilAttachments, createDepthAttachment(getSupportedDepthFormat(device->getPhysicalDevice().getHandle()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

	mainRenderPass.subpasses.emplace_back(
		mainRenderPass.inputAttachments,
		mainRenderPass.colorAttachments,
		mainRenderPass.resolveAttachments,
		mainRenderPass.depthStencilAttachments,
		mainRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	// The pass clears every attachment, so there is nothing from the incoming work to flush
	const std::vector<VkSubpassDependency2> dependencies = makeSubpassDependencies(firstBarrier, lastBarrier,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_NONE,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	mainRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, mainRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), mainRenderPass.renderPass->getHandle(), "mainRenderPass");
}

void MainApp::createPostRenderPass()
{
	// The TAA resolve pass draws a fullscreen triangle into the post process image. It has no depth or vertex
	// input, and every pixel is written (the resolve either blends in the history or copies the scene color
	// through), so the previous contents of the attachment do not need to be loaded.
	std::vector<Attachment> attachments;
	addAttachment(attachments, postRenderPass.colorAttachments, createColorAttachment(swapchain->getProperties().surfaceFormat.format, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_DONT_CARE), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

	postRenderPass.subpasses.emplace_back(
		postRenderPass.inputAttachments,
		postRenderPass.colorAttachments,
		postRenderPass.resolveAttachments,
		postRenderPass.depthStencilAttachments,
		postRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	// The previous frame's history snapshot read this attachment, so that read has to complete before the pass
	// starts writing it again; the fragment shader's own reads of the history/velocity/scene color images are
	// ordered by the semaphore and the explicit barrier in the command buffer.
	// These masks match the UI pass exactly: the two render passes share one framebuffer, and a framebuffer is
	// only compatible with render passes whose subpass dependencies agree on their stage and access masks.
	const std::vector<VkSubpassDependency2> dependencies = makeSubpassDependencies(firstBarrier, lastBarrier,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	postRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, postRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), postRenderPass.renderPass->getHandle(), "postProcessRenderPass");
}

void MainApp::createPostProcessUiRenderPass()
{
	// ImGui is composited on top of the resolved image in a separate pass so that the TAA history (which is
	// copied before this pass runs) never contains UI pixels.
	std::vector<Attachment> attachments;
	addAttachment(attachments, postProcessUiRenderPass.colorAttachments, createColorAttachment(swapchain->getProperties().surfaceFormat.format, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_LOAD), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

	postProcessUiRenderPass.subpasses.emplace_back(
		postProcessUiRenderPass.inputAttachments,
		postProcessUiRenderPass.colorAttachments,
		postProcessUiRenderPass.resolveAttachments,
		postProcessUiRenderPass.depthStencilAttachments,
		postProcessUiRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	// The resolve pass wrote the attachment and the history copy read it; both have to be ordered before this
	// pass loads the resolved image and blends the UI over it
	const std::vector<VkSubpassDependency2> dependencies = makeSubpassDependencies(firstBarrier, lastBarrier,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	postProcessUiRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, postProcessUiRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), postProcessUiRenderPass.renderPass->getHandle(), "postProcessUiRenderPass");
}

void MainApp::createMrtGeometryBufferRenderPass()
{
	std::vector<Attachment> attachments;
	// All G-buffer targets are cleared, written by the geometry pass and then sampled by the deferred shading pass
	const VkImageLayout initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	const VkImageLayout finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(positionImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(normalImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(uv0ImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(uv1ImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(color0ImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.colorAttachments, createColorAttachment(materialIndexImageViews[0]->getFormat(), initialLayout, finalLayout, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, mrtGeometryBufferRenderPass.depthStencilAttachments, createDepthAttachment(getSupportedDepthFormat(device->getPhysicalDevice().getHandle()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

	mrtGeometryBufferRenderPass.subpasses.emplace_back(
		mrtGeometryBufferRenderPass.inputAttachments,
		mrtGeometryBufferRenderPass.colorAttachments,
		mrtGeometryBufferRenderPass.resolveAttachments,
		mrtGeometryBufferRenderPass.depthStencilAttachments,
		mrtGeometryBufferRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	const std::vector<VkSubpassDependency2> dependencies = makeSubpassDependencies(firstBarrier, lastBarrier,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_NONE, // We don't have anything that we need to flush
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	mrtGeometryBufferRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, mrtGeometryBufferRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), mrtGeometryBufferRenderPass.renderPass->getHandle(), "mrtGeometryBufferRenderPass");
}

void MainApp::createDeferredShadingRenderPass()
{
	std::vector<Attachment> attachments;
	addAttachment(attachments, deferredShadingRenderPass.colorAttachments, createColorAttachment(outputImageViews[0]->getFormat(), VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_ATTACHMENT_LOAD_OP_CLEAR), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	addAttachment(attachments, deferredShadingRenderPass.depthStencilAttachments, createDepthAttachment(getSupportedDepthFormat(device->getPhysicalDevice().getHandle()), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

	deferredShadingRenderPass.subpasses.emplace_back(
		deferredShadingRenderPass.inputAttachments,
		deferredShadingRenderPass.colorAttachments,
		deferredShadingRenderPass.resolveAttachments,
		deferredShadingRenderPass.depthStencilAttachments,
		deferredShadingRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkMemoryBarrier2 firstBarrier{};
	VkMemoryBarrier2 lastBarrier{};
	// The clear on depth counts as a write operation, so the first dependency also covers the depth read/write masks
	const std::vector<VkSubpassDependency2> dependencies = makeSubpassDependencies(firstBarrier, lastBarrier,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_NONE,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

	deferredShadingRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, deferredShadingRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), deferredShadingRenderPass.renderPass->getHandle(), "deferredShadingRenderPass");
}

void MainApp::createShadowRenderPass()
{
	const VkFormat depthFormat = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());

	Attachment depthAttachment{};
	depthAttachment.format = depthFormat;
	depthAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE; // The maps are sampled after the pass
	depthAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	depthAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	depthAttachment.initialLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	depthAttachment.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	std::vector<Attachment> attachments;
	addAttachment(attachments, shadowRenderPass.depthStencilAttachments, depthAttachment, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

	shadowRenderPass.subpasses.emplace_back(
		shadowRenderPass.inputAttachments,
		shadowRenderPass.colorAttachments,
		shadowRenderPass.resolveAttachments,
		shadowRenderPass.depthStencilAttachments,
		shadowRenderPass.preserveAttachments,
		VK_PIPELINE_BIND_POINT_GRAPHICS
	);

	VkSubpassDependency2 incomingDependency{ VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2 };
	incomingDependency.srcSubpass = VK_SUBPASS_EXTERNAL;
	incomingDependency.dstSubpass = 0u;
	incomingDependency.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	incomingDependency.srcAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	incomingDependency.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	incomingDependency.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	incomingDependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	VkSubpassDependency2 outgoingDependency{ VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2 };
	outgoingDependency.srcSubpass = 0u;
	outgoingDependency.dstSubpass = VK_SUBPASS_EXTERNAL;
	outgoingDependency.srcStageMask = VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	outgoingDependency.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	outgoingDependency.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	outgoingDependency.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	outgoingDependency.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

	const std::vector<VkSubpassDependency2> dependencies{ incomingDependency, outgoingDependency };
	shadowRenderPass.renderPass = std::make_unique<RenderPass>(*device, attachments, shadowRenderPass.subpasses, dependencies);
	setDebugUtilsObjectName(device->getHandle(), shadowRenderPass.renderPass->getHandle(), "shadowRenderPass");
}

void MainApp::createShadowResources()
{
	VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	samplerInfo.magFilter = VK_FILTER_NEAREST;
	samplerInfo.minFilter = VK_FILTER_NEAREST;
	samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	samplerInfo.mipLodBias = 0.0f;
	samplerInfo.anisotropyEnable = VK_FALSE;
	samplerInfo.maxAnisotropy = 1.0f;
	samplerInfo.compareEnable = VK_TRUE;
	samplerInfo.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
	samplerInfo.minLod = 0.0f;
	samplerInfo.maxLod = 0.0f;
	samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
	samplerInfo.unnormalizedCoordinates = VK_FALSE;
	shadowSampler = std::make_unique<Sampler>(*device, samplerInfo);

	VkSamplerCreateInfo depthSamplerInfo = samplerInfo;
	depthSamplerInfo.compareEnable = VK_FALSE;
	shadowDepthSampler = std::make_unique<Sampler>(*device, depthSamplerInfo);

	const VkFormat depthFormat = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());
	const VkImageUsageFlags usageFlags = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	const uint32_t csmLayerCount = shadowCascadeCount;
	const uint32_t pointShadowLayerCount = maxPointShadowLights * pointShadowFaceCount;
	const uint32_t spotShadowLayerCount = maxSpotShadowLights * spotShadowFaceCount;

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		auto csmImage = std::make_unique<Image>(*device, depthFormat, VkExtent3D{ shadowCascadeSize, shadowCascadeSize, 1u }, usageFlags, VMA_MEMORY_USAGE_GPU_ONLY, 1u, csmLayerCount);
		csmShadowViews[frame] = std::make_unique<ImageView>(std::move(csmImage), VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);
		setDebugUtilsObjectName(device->getHandle(), csmShadowViews[frame]->getHandle(), "csmShadowView #" + std::to_string(frame));
		for (uint32_t cascade = 0u; cascade < csmLayerCount; ++cascade)
		{
			csmShadowLayerViews[frame][cascade] = std::make_unique<ImageView>(*csmShadowViews[frame]->getImage(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat, cascade, 1u);
			setDebugUtilsObjectName(device->getHandle(), csmShadowLayerViews[frame][cascade]->getHandle(), "csmShadowLayerView #" + std::to_string(frame) + "-" + std::to_string(cascade));
		}

		auto pointImage = std::make_unique<Image>(*device, depthFormat, VkExtent3D{ pointShadowMapSize, pointShadowMapSize, 1u }, usageFlags, VMA_MEMORY_USAGE_GPU_ONLY, 1u, pointShadowLayerCount);
		pointShadowViews[frame] = std::make_unique<ImageView>(std::move(pointImage), VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);
		setDebugUtilsObjectName(device->getHandle(), pointShadowViews[frame]->getHandle(), "pointShadowView #" + std::to_string(frame));
		for (uint32_t face = 0u; face < pointShadowLayerCount; ++face)
		{
			pointShadowLayerViews[frame][face] = std::make_unique<ImageView>(*pointShadowViews[frame]->getImage(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat, face, 1u);
			setDebugUtilsObjectName(device->getHandle(), pointShadowLayerViews[frame][face]->getHandle(), "pointShadowLayerView #" + std::to_string(frame) + "-" + std::to_string(face));
		}

		auto spotImage = std::make_unique<Image>(*device, depthFormat, VkExtent3D{ spotShadowMapSize, spotShadowMapSize, 1u }, usageFlags, VMA_MEMORY_USAGE_GPU_ONLY, 1u, spotShadowLayerCount);
		spotShadowViews[frame] = std::make_unique<ImageView>(std::move(spotImage), VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);
		setDebugUtilsObjectName(device->getHandle(), spotShadowViews[frame]->getHandle(), "spotShadowView #" + std::to_string(frame));
		for (uint32_t slot = 0u; slot < spotShadowLayerCount; ++slot)
		{
			spotShadowLayerViews[frame][slot] = std::make_unique<ImageView>(*spotShadowViews[frame]->getImage(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat, slot, 1u);
			setDebugUtilsObjectName(device->getHandle(), spotShadowLayerViews[frame][slot]->getHandle(), "spotShadowLayerView #" + std::to_string(frame) + "-" + std::to_string(slot));
		}
	}

	// One shared cached static array image containing every point-light cube face. It is sampled by every frame
	// and rewritten only when a light or static caster changes.
	auto staticPointShadowImage = std::make_unique<Image>(*device, depthFormat, VkExtent3D{ pointShadowMapSize, pointShadowMapSize, 1u }, usageFlags, VMA_MEMORY_USAGE_GPU_ONLY, 1u, pointShadowLayerCount);
	staticPointShadowView = std::make_unique<ImageView>(std::move(staticPointShadowImage), VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);
	setDebugUtilsObjectName(device->getHandle(), staticPointShadowView->getHandle(), "staticPointShadowView");
	for (uint32_t face = 0u; face < pointShadowLayerCount; ++face)
	{
		staticPointShadowLayerViews[face] = std::make_unique<ImageView>(*staticPointShadowView->getImage(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat, face, 1u);
		setDebugUtilsObjectName(device->getHandle(), staticPointShadowLayerViews[face]->getHandle(), "staticPointShadowLayerView #" + std::to_string(face));
	}

	// One shared cached static array image containing every spot-light projection map.
	auto staticSpotShadowImage = std::make_unique<Image>(*device, depthFormat, VkExtent3D{ spotShadowMapSize, spotShadowMapSize, 1u }, usageFlags, VMA_MEMORY_USAGE_GPU_ONLY, 1u, spotShadowLayerCount);
	staticSpotShadowView = std::make_unique<ImageView>(std::move(staticSpotShadowImage), VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);
	setDebugUtilsObjectName(device->getHandle(), staticSpotShadowView->getHandle(), "staticSpotShadowView");
	for (uint32_t slot = 0u; slot < spotShadowLayerCount; ++slot)
	{
		staticSpotShadowLayerViews[slot] = std::make_unique<ImageView>(*staticSpotShadowView->getImage(), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat, slot, 1u);
		setDebugUtilsObjectName(device->getHandle(), staticSpotShadowLayerViews[slot]->getHandle(), "staticSpotShadowLayerView #" + std::to_string(slot));
	}

	// Every shadow layer is referenced by a descriptor whether or not the corresponding light slot is active.
	// Put all of them in the sampled layout once so an unused layer is never sampled from UNDEFINED.
	std::vector<VkImageMemoryBarrier2> barriers;
	barriers.reserve(maxFramesInFlight * 3u + 2u);
	const VkImageSubresourceRange csmRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, csmLayerCount };
	const VkImageSubresourceRange pointRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, pointShadowLayerCount };
	const VkImageSubresourceRange spotRange{ VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, spotShadowLayerCount };
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		barriers.push_back(imageMemoryBarrier(csmShadowViews[frame]->getImage()->getHandle(), csmRange, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT));
		barriers.push_back(imageMemoryBarrier(pointShadowViews[frame]->getImage()->getHandle(), pointRange, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT));
		barriers.push_back(imageMemoryBarrier(spotShadowViews[frame]->getImage()->getHandle(), spotRange, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT));
	}
	barriers.push_back(imageMemoryBarrier(staticPointShadowView->getImage()->getHandle(), pointRange, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT));
	barriers.push_back(imageMemoryBarrier(staticSpotShadowView->getImage()->getHandle(), spotRange, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT));

	auto &setupCommandBuffer = *frameData.commandBuffers[0][3];
	setupCommandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	setupCommandBuffer.imageBarriers(barriers);
	setupCommandBuffer.end();
	setupCommandBuffer.submitAndWait(*m_graphicsQueue);
}

void MainApp::createShadowFramebuffers()
{
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		for (uint32_t cascade = 0u; cascade < shadowCascadeCount; ++cascade)
		{
			std::vector<VkImageView> attachments{ csmShadowLayerViews[frame][cascade]->getHandle() };
			csmShadowFramebuffers[frame][cascade] = std::make_unique<Framebuffer>(*device, VkExtent2D{ shadowCascadeSize, shadowCascadeSize }, *shadowRenderPass.renderPass, std::move(attachments));
			setDebugUtilsObjectName(device->getHandle(), csmShadowFramebuffers[frame][cascade]->getHandle(), "csmShadowFramebuffer #" + std::to_string(frame) + "-" + std::to_string(cascade));
		}

		for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
		{
			std::vector<VkImageView> attachments{ pointShadowLayerViews[frame][face]->getHandle() };
			pointShadowFramebuffers[frame][face] = std::make_unique<Framebuffer>(*device, VkExtent2D{ pointShadowMapSize, pointShadowMapSize }, *shadowRenderPass.renderPass, std::move(attachments));
			setDebugUtilsObjectName(device->getHandle(), pointShadowFramebuffers[frame][face]->getHandle(), "pointShadowFramebuffer #" + std::to_string(frame) + "-" + std::to_string(face));
		}

		for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
		{
			std::vector<VkImageView> attachments{ spotShadowLayerViews[frame][layer]->getHandle() };
			spotShadowFramebuffers[frame][layer] = std::make_unique<Framebuffer>(*device, VkExtent2D{ spotShadowMapSize, spotShadowMapSize }, *shadowRenderPass.renderPass, std::move(attachments));
			setDebugUtilsObjectName(device->getHandle(), spotShadowFramebuffers[frame][layer]->getHandle(), "spotShadowFramebuffer #" + std::to_string(frame) + "-" + std::to_string(layer));
		}
	}

	for (uint32_t face = 0u; face < maxPointShadowLights * pointShadowFaceCount; ++face)
	{
		std::vector<VkImageView> attachments{ staticPointShadowLayerViews[face]->getHandle() };
		staticPointShadowFramebuffers[face] = std::make_unique<Framebuffer>(*device, VkExtent2D{ pointShadowMapSize, pointShadowMapSize }, *shadowRenderPass.renderPass, std::move(attachments));
		setDebugUtilsObjectName(device->getHandle(), staticPointShadowFramebuffers[face]->getHandle(), "staticPointShadowFramebuffer #" + std::to_string(face));
	}

	for (uint32_t layer = 0u; layer < maxSpotShadowLights * spotShadowFaceCount; ++layer)
	{
		std::vector<VkImageView> attachments{ staticSpotShadowLayerViews[layer]->getHandle() };
		staticSpotShadowFramebuffers[layer] = std::make_unique<Framebuffer>(*device, VkExtent2D{ spotShadowMapSize, spotShadowMapSize }, *shadowRenderPass.renderPass, std::move(attachments));
		setDebugUtilsObjectName(device->getHandle(), staticSpotShadowFramebuffers[layer]->getHandle(), "staticSpotShadowFramebuffer #" + std::to_string(layer));
	}
}

void MainApp::createDescriptorSetLayouts()
{
	// Global descriptor set layout
	VkDescriptorSetLayoutBinding cameraBufferLayoutBinding{};
	cameraBufferLayoutBinding.binding = 0u;
	cameraBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	cameraBufferLayoutBinding.descriptorCount = 1u;
	cameraBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; // TODO: not used in fragment bit, closest hit shader
	cameraBufferLayoutBinding.pImmutableSamplers = nullptr; // Optional
	VkDescriptorSetLayoutBinding lightBufferLayoutBinding{};
	lightBufferLayoutBinding.binding = 1u;
	lightBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	lightBufferLayoutBinding.descriptorCount = 1u;
	lightBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR; // TODO not being used in vertex bit
	lightBufferLayoutBinding.pImmutableSamplers = nullptr; // Optional

	VkDescriptorSetLayoutBinding shadowDataLayoutBinding{};
	shadowDataLayoutBinding.binding = 2u;
	shadowDataLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	shadowDataLayoutBinding.descriptorCount = 1u;
	shadowDataLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	shadowDataLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding csmShadowMapsLayoutBinding{};
	csmShadowMapsLayoutBinding.binding = 3u;
	csmShadowMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	csmShadowMapsLayoutBinding.descriptorCount = 1u;
	csmShadowMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	csmShadowMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding pointShadowMapsLayoutBinding{};
	pointShadowMapsLayoutBinding.binding = 4u;
	pointShadowMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	pointShadowMapsLayoutBinding.descriptorCount = 1u;
	pointShadowMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	pointShadowMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding staticPointShadowMapsLayoutBinding{};
	staticPointShadowMapsLayoutBinding.binding = 5u;
	staticPointShadowMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	staticPointShadowMapsLayoutBinding.descriptorCount = 1u;
	staticPointShadowMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	staticPointShadowMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding spotShadowMapsLayoutBinding{};
	spotShadowMapsLayoutBinding.binding = 6u;
	spotShadowMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	spotShadowMapsLayoutBinding.descriptorCount = 1u;
	spotShadowMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	spotShadowMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding staticSpotShadowMapsLayoutBinding{};
	staticSpotShadowMapsLayoutBinding.binding = 7u;
	staticSpotShadowMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	staticSpotShadowMapsLayoutBinding.descriptorCount = 1u;
	staticSpotShadowMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	staticSpotShadowMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding csmDepthMapsLayoutBinding{};
	csmDepthMapsLayoutBinding.binding = 8u;
	csmDepthMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	csmDepthMapsLayoutBinding.descriptorCount = 1u;
	csmDepthMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	csmDepthMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding pointDepthMapsLayoutBinding{};
	pointDepthMapsLayoutBinding.binding = 9u;
	pointDepthMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	pointDepthMapsLayoutBinding.descriptorCount = 1u;
	pointDepthMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	pointDepthMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding staticPointDepthMapsLayoutBinding{};
	staticPointDepthMapsLayoutBinding.binding = 10u;
	staticPointDepthMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	staticPointDepthMapsLayoutBinding.descriptorCount = 1u;
	staticPointDepthMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	staticPointDepthMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding spotDepthMapsLayoutBinding{};
	spotDepthMapsLayoutBinding.binding = 11u;
	spotDepthMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	spotDepthMapsLayoutBinding.descriptorCount = 1u;
	spotDepthMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	spotDepthMapsLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding staticSpotDepthMapsLayoutBinding{};
	staticSpotDepthMapsLayoutBinding.binding = 12u;
	staticSpotDepthMapsLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	staticSpotDepthMapsLayoutBinding.descriptorCount = 1u;
	staticSpotDepthMapsLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	staticSpotDepthMapsLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> globalDescriptorSetLayoutBindings{ cameraBufferLayoutBinding, lightBufferLayoutBinding, shadowDataLayoutBinding, csmShadowMapsLayoutBinding, pointShadowMapsLayoutBinding, staticPointShadowMapsLayoutBinding, spotShadowMapsLayoutBinding, staticSpotShadowMapsLayoutBinding, csmDepthMapsLayoutBinding, pointDepthMapsLayoutBinding, staticPointDepthMapsLayoutBinding, spotDepthMapsLayoutBinding, staticSpotDepthMapsLayoutBinding };
	globalDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, globalDescriptorSetLayoutBindings);

	// Object descriptor set layout
	VkDescriptorSetLayoutBinding objInstanceBufferLayoutBinding{};
	objInstanceBufferLayoutBinding.binding = 0u;
	objInstanceBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	objInstanceBufferLayoutBinding.descriptorCount = 1u;
	objInstanceBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
	objInstanceBufferLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding gltfInstanceBufferLayoutBinding{};
	gltfInstanceBufferLayoutBinding.binding = 1u;
	gltfInstanceBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	gltfInstanceBufferLayoutBinding.descriptorCount = 1u;
	gltfInstanceBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
	gltfInstanceBufferLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding shadowDrawDataBufferLayoutBinding{};
	shadowDrawDataBufferLayoutBinding.binding = 2u;
	shadowDrawDataBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	shadowDrawDataBufferLayoutBinding.descriptorCount = 1u;
	shadowDrawDataBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	shadowDrawDataBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> objectDescriptorSetLayoutBindings{ objInstanceBufferLayoutBinding, gltfInstanceBufferLayoutBinding, shadowDrawDataBufferLayoutBinding };
	objectDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, objectDescriptorSetLayoutBindings);

	// Post processing descriptor set layout: the TAA resolve samples the history, velocity and scene color images
	VkDescriptorSetLayoutBinding historyImageLayoutBindingForPost{};
	historyImageLayoutBindingForPost.binding = 0u;
	historyImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	historyImageLayoutBindingForPost.descriptorCount = 1u;
	historyImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	historyImageLayoutBindingForPost.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding velocityImageLayoutBindingForPost{};
	velocityImageLayoutBindingForPost.binding = 1u;
	velocityImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	velocityImageLayoutBindingForPost.descriptorCount = 1u;
	velocityImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	velocityImageLayoutBindingForPost.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding sceneColorImageLayoutBindingForPost{};
	sceneColorImageLayoutBindingForPost.binding = 2u;
	sceneColorImageLayoutBindingForPost.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	sceneColorImageLayoutBindingForPost.descriptorCount = 1u;
	sceneColorImageLayoutBindingForPost.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	sceneColorImageLayoutBindingForPost.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> postProcessingDescriptorSetLayoutBindings{
		historyImageLayoutBindingForPost,
		velocityImageLayoutBindingForPost,
		sceneColorImageLayoutBindingForPost
	};
	postProcessingDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, postProcessingDescriptorSetLayoutBindings);

	// Taa descriptor set layout
	VkDescriptorSetLayoutBinding previousFrameCameraBufferLayoutBindingForTaa{};
	previousFrameCameraBufferLayoutBindingForTaa.binding = 0u;
	previousFrameCameraBufferLayoutBindingForTaa.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	previousFrameCameraBufferLayoutBindingForTaa.descriptorCount = 1u;
	previousFrameCameraBufferLayoutBindingForTaa.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	previousFrameCameraBufferLayoutBindingForTaa.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding previousFrameObjectBufferLayoutBindingForTaa{};
	previousFrameObjectBufferLayoutBindingForTaa.binding = 1u;
	previousFrameObjectBufferLayoutBindingForTaa.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	previousFrameObjectBufferLayoutBindingForTaa.descriptorCount = 1u;
	previousFrameObjectBufferLayoutBindingForTaa.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	previousFrameObjectBufferLayoutBindingForTaa.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> taaDescriptorSetLayoutBindings{
		previousFrameCameraBufferLayoutBindingForTaa,
		previousFrameObjectBufferLayoutBindingForTaa
	};
	taaDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, taaDescriptorSetLayoutBindings);

	// Texture descriptor set layout
	VkDescriptorSetLayoutBinding samplerLayoutBinding{};
	samplerLayoutBinding.binding = 0u;
	samplerLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	samplerLayoutBinding.descriptorCount = to_u32_checked(textureImageViews.size());
	samplerLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	samplerLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> textureDescriptorSetLayoutBindings{ samplerLayoutBinding };
	textureDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, textureDescriptorSetLayoutBindings);

	// Particle compute descriptor set layout
	VkDescriptorSetLayoutBinding particleBufferLayoutBinding{};
	particleBufferLayoutBinding.binding = 0u;
	particleBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	particleBufferLayoutBinding.descriptorCount = 1u;
	particleBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	particleBufferLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding particleTlasBufferLayoutBinding{};
	particleTlasBufferLayoutBinding.binding = 1u;
	particleTlasBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	particleTlasBufferLayoutBinding.descriptorCount = 1u;
	particleTlasBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	particleTlasBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> particleComputeDescriptorSetLayoutBindings{ particleBufferLayoutBinding, particleTlasBufferLayoutBinding };
	particleComputeDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, particleComputeDescriptorSetLayoutBindings);

	// glTF material sampler descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfMaterialSamplersLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
		{ 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, nullptr },
	};
	gltfMaterialSamplersDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfMaterialSamplersLayoutBinding);


	// all glTF material sampler descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> allGltfMaterialSamplersLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32_checked(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr},
		{ 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32_checked(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32_checked(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32_checked(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
		{ 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, to_u32_checked(allGltfMaterials.size()), VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
	};
	allGltfMaterialSamplersDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, allGltfMaterialSamplersLayoutBinding);

	// glTF node descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfNodeLayoutBinding =
	{
		{ 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr },
		{ 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr },
	};
	gltfNodeDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfNodeLayoutBinding);

	// glTF material descriptor set layout
	std::vector<VkDescriptorSetLayoutBinding> gltfMaterialSetLayoutBindings = {
	{ 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR, nullptr },
	};
	gltfMaterialDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, gltfMaterialSetLayoutBindings);

	// Geometry Buffer Descriptor Set Layout
	VkDescriptorSetLayoutBinding positionBufferLayoutBinding{};
	positionBufferLayoutBinding.binding = 0u;
	positionBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	positionBufferLayoutBinding.descriptorCount = 1u;
	positionBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	positionBufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding normalBufferLayoutBinding{};
	normalBufferLayoutBinding.binding = 1u;
	normalBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	normalBufferLayoutBinding.descriptorCount = 1u;
	normalBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	normalBufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding uv0BufferLayoutBinding{};
	uv0BufferLayoutBinding.binding = 2u;
	uv0BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	uv0BufferLayoutBinding.descriptorCount = 1u;
	uv0BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	uv0BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding uv1BufferLayoutBinding{};
	uv1BufferLayoutBinding.binding = 3u;
	uv1BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	uv1BufferLayoutBinding.descriptorCount = 1u;
	uv1BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	uv1BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding color0BufferLayoutBinding{};
	color0BufferLayoutBinding.binding = 4u;
	color0BufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	color0BufferLayoutBinding.descriptorCount = 1u;
	color0BufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	color0BufferLayoutBinding.pImmutableSamplers = nullptr;
	VkDescriptorSetLayoutBinding materialIndexBufferLayoutBinding{};
	materialIndexBufferLayoutBinding.binding = 5u;
	materialIndexBufferLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	materialIndexBufferLayoutBinding.descriptorCount = 1u;
	materialIndexBufferLayoutBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	materialIndexBufferLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> geometryBufferDescriptorSetLayoutBindings{
		positionBufferLayoutBinding,
		normalBufferLayoutBinding,
		uv0BufferLayoutBinding,
		uv1BufferLayoutBinding,
		color0BufferLayoutBinding,
		materialIndexBufferLayoutBinding
	};
	geometryBufferDescriptorSetLayout = std::make_unique<DescriptorSetLayout>(*device, geometryBufferDescriptorSetLayoutBindings);
}

void MainApp::createMainRasterizationPipeline()
{
	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("forward_rendering/forward_obj.vert.spv");
	VkSpecializationInfo vertexSpecializationInfo{};

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("forward_rendering/forward_obj.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;

	VkSpecializationInfo fragmentSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

	const std::vector<VkDescriptorSetLayout> descriptorSetLayouts{
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle(),
		textureDescriptorSetLayout->getHandle(),
		taaDescriptorSetLayout->getHandle()
	};

	const std::vector<VkPushConstantRange> pushConstantRanges{
		{ VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(TaaPushConstants) },
		{ VK_SHADER_STAGE_FRAGMENT_BIT, sizeof(TaaPushConstants), sizeof(RasterizationPushConstants) }
	};

	pipelines.offscreen = createGraphicsPipeline(
		*device,
		*mainRenderPass.renderPass,
		shaderModules,
		descriptorSetLayouts,
		pushConstantRanges,
		createObjVertexInputState(true),
		createViewportState(swapchain->getProperties().imageExtent),
		createRasterizationState(VK_CULL_MODE_BACK_BIT),
		createDepthStencilState(true),
		createColorBlendState(2u));
}

void MainApp::createPbrRasterizationPipeline()
{
	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("forward_rendering/forward_gltf.vert.spv");
	VkSpecializationInfo vertexSpecializationInfo{};

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("forward_rendering/forward_gltf.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;

	VkSpecializationInfo fragmentSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	// glTF materials marked doubleSided must keep their back faces, while single-sided materials are culled as before.
	const auto createPbrPipeline = [&](VkCullModeFlags cullMode) -> PipelineData
	{
		std::vector<ShaderModule> shaderModules;
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

		const std::vector<VkDescriptorSetLayout> descriptorSetLayouts{
			globalDescriptorSetLayout->getHandle(),
			objectDescriptorSetLayout->getHandle(),
			gltfMaterialSamplersDescriptorSetLayout->getHandle(),
			gltfNodeDescriptorSetLayout->getHandle(),
			gltfMaterialDescriptorSetLayout->getHandle()
		};

		// The vertex shader reads the jitter from the same block as the fragment shader's material data
		const std::vector<VkPushConstantRange> pushConstantRanges{
			{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(GltfPushConstants) }
		};

		return createGraphicsPipeline(
			*device,
			*mainRenderPass.renderPass,
			shaderModules,
			descriptorSetLayouts,
			pushConstantRanges,
			createGltfVertexInputState(),
			createViewportState(swapchain->getProperties().imageExtent),
			createRasterizationState(cullMode),
			createDepthStencilState(true),
			createColorBlendState(2u));
	};

	pipelines.pbr = createPbrPipeline(VK_CULL_MODE_BACK_BIT);
	pipelines.pbrDoubleSided = createPbrPipeline(VK_CULL_MODE_NONE);
}

void MainApp::createMrtGeometryBufferPipeline()
{
	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBuffer.vert.spv");
	VkSpecializationInfo vertexSpecializationInfo{};

	// The variants share vertex input, depth/stencil, color blend and push constants. Two things vary:
	// - alphaTest adds the per-material sampler set at set 3 and the ALPHA_TEST fragment shader whose alpha-cutoff
	//   discard is why the opaque pipeline stays separate (discard disables early depth testing for its draw);
	// - cullMode retains back faces for glTF materials marked doubleSided. The masked variant uses the forward
	//   path's per-material descriptor sets and never touches the deferred pass's large non-uniform sampler arrays.
	const auto createMrtGeometryBufferPipeline = [&](const char *fragmentShaderPath, bool alphaTest, VkCullModeFlags cullMode) -> PipelineData
	{
		std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>(fragmentShaderPath);
		VkSpecializationInfo fragmentSpecializationInfo{};

		std::vector<ShaderModule> shaderModules;
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

		std::vector<VkDescriptorSetLayout> descriptorSetLayouts{
			globalDescriptorSetLayout->getHandle(),
			objectDescriptorSetLayout->getHandle(),
			gltfNodeDescriptorSetLayout->getHandle()
		};
		if (alphaTest)
		{
			descriptorSetLayouts.push_back(gltfMaterialSamplersDescriptorSetLayout->getHandle());
		}

		const std::vector<VkPushConstantRange> pushConstantRanges{
			{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MrtGeometryBufferPushConstants) }
		};

		return createGraphicsPipeline(
			*device,
			*mrtGeometryBufferRenderPass.renderPass,
			shaderModules,
			descriptorSetLayouts,
			pushConstantRanges,
			createGltfVertexInputState(),
			createViewportState(swapchain->getProperties().imageExtent),
			createRasterizationState(cullMode),
			createDepthStencilState(true),
			createColorBlendState(6u));
	};

	pipelines.mrtGeometryBuffer = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBuffer.frag.spv", false, VK_CULL_MODE_BACK_BIT);
	pipelines.mrtGeometryBufferDoubleSided = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBuffer.frag.spv", false, VK_CULL_MODE_NONE);
	pipelines.mrtGeometryBufferAlphaTest = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBufferAlphaTest.frag.spv", true, VK_CULL_MODE_BACK_BIT);
	pipelines.mrtGeometryBufferAlphaTestDoubleSided = createMrtGeometryBufferPipeline("deferred_rendering/mrtGeometryBufferAlphaTest.frag.spv", true, VK_CULL_MODE_NONE);

	// OBJ geometry shares the G-buffer render pass, attachments and raster state, but uses the OBJ vertex layout
	// (position, normal, UV) and resolves per-triangle material indices through the instance's buffer address.
	std::shared_ptr<ShaderSource> objVertexShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBufferObj.vert.spv");
	std::shared_ptr<ShaderSource> objFragmentShader = std::make_shared<ShaderSource>("deferred_rendering/mrtGeometryBufferObj.frag.spv");
	VkSpecializationInfo objVertexSpecializationInfo{};
	VkSpecializationInfo objFragmentSpecializationInfo{};

	std::vector<ShaderModule> objShaderModules;
	objShaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, objVertexSpecializationInfo, objVertexShader);
	objShaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, objFragmentSpecializationInfo, objFragmentShader);

	const std::vector<VkDescriptorSetLayout> objDescriptorSetLayouts{
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle()
	};

	const std::vector<VkPushConstantRange> objPushConstantRanges{
		{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MrtGeometryBufferObjPushConstants) }
	};

	pipelines.mrtGeometryBufferObj = createGraphicsPipeline(
		*device,
		*mrtGeometryBufferRenderPass.renderPass,
		objShaderModules,
		objDescriptorSetLayouts,
		objPushConstantRanges,
		createObjVertexInputState(false),
		createViewportState(swapchain->getProperties().imageExtent),
		createRasterizationState(VK_CULL_MODE_BACK_BIT),
		createDepthStencilState(true),
		createColorBlendState(6u));
}
void MainApp::createDeferredShadingPipeline()
{
	// Fullscreen triangle; the vertex shader derives its positions from gl_VertexIndex, so there is no vertex input
	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("deferred_rendering/deferredShading.vert.spv");
	VkSpecializationInfo vertexSpecializationInfo{};

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("deferred_rendering/deferredShading.frag.spv");
	struct SpecializationData
	{
		uint32_t maxLightCount;
		uint32_t totalMaterialCount;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 2> entries{
		{
			{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) },
			{ 1u, offsetof(SpecializationData, totalMaterialCount), sizeof(uint32_t) }
		}
	};
	specializationData.maxLightCount = maxLightCount;
	specializationData.totalMaterialCount = to_u32_checked(allGltfMaterials.size());

	VkSpecializationInfo fragmentSpecializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

	const std::vector<VkDescriptorSetLayout> descriptorSetLayouts{
		globalDescriptorSetLayout->getHandle(),
		geometryBufferDescriptorSetLayout->getHandle(),
		allGltfMaterialSamplersDescriptorSetLayout->getHandle(),
		gltfMaterialDescriptorSetLayout->getHandle()
	};

	const std::vector<VkPushConstantRange> pushConstantRanges{
		{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DeferredShadingPushConstants) }
	};

	pipelines.deferredShading = createGraphicsPipeline(
		*device,
		*deferredShadingRenderPass.renderPass,
		shaderModules,
		descriptorSetLayouts,
		pushConstantRanges,
		VertexInputState{},
		createViewportState(swapchain->getProperties().imageExtent),
		createRasterizationState(VK_CULL_MODE_FRONT_BIT),
		createDepthStencilState(true),
		createColorBlendState(1u));
}
void MainApp::createPostProcessingPipeline()
{
	// Fullscreen triangle; the vertex shader derives its positions from gl_VertexIndex, so there is no vertex input
	std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>("post_processing/postProcess.vert.spv");
	VkSpecializationInfo vertexSpecializationInfo{};

	std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>("post_processing/postProcess.frag.spv");
	VkSpecializationInfo fragmentSpecializationInfo{};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

	const std::vector<VkDescriptorSetLayout> descriptorSetLayouts{ postProcessingDescriptorSetLayout->getHandle() };

	const std::vector<VkPushConstantRange> pushConstantRanges{
		{ VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PostProcessPushConstants) }
	};

	// The post process render pass does not have a depth attachment, and the resolve shader computes the blend
	// between the current frame and the history itself.
	RasterizationState rasterizationState = createRasterizationState(VK_CULL_MODE_NONE); // The winding of the fullscreen triangle is irrelevant

	pipelines.postProcess = createGraphicsPipeline(
		*device,
		*postRenderPass.renderPass,
		shaderModules,
		descriptorSetLayouts,
		pushConstantRanges,
		VertexInputState{},
		createViewportState(swapchain->getProperties().imageExtent),
		rasterizationState,
		createDepthStencilState(false),
		createColorBlendState(1u));
}

void MainApp::createShadowPipelines()
{
	const auto createShadowPipeline = [&](const char *vertexShaderPath, const char *fragmentShaderPath, bool gltf, VkExtent2D extent) -> PipelineData
	{
		std::shared_ptr<ShaderSource> vertexShader = std::make_shared<ShaderSource>(vertexShaderPath);
		std::shared_ptr<ShaderSource> fragmentShader = std::make_shared<ShaderSource>(fragmentShaderPath);
		VkSpecializationInfo vertexSpecializationInfo{};
		VkSpecializationInfo fragmentSpecializationInfo{};

		uint32_t totalMaterialCount = to_u32_checked(allGltfMaterials.size());
		VkSpecializationMapEntry fragmentEntry{ 0u, 0u, sizeof(uint32_t) };
		if (gltf)
		{
			fragmentSpecializationInfo.mapEntryCount = 1u;
			fragmentSpecializationInfo.pMapEntries = &fragmentEntry;
			fragmentSpecializationInfo.dataSize = sizeof(uint32_t);
			fragmentSpecializationInfo.pData = &totalMaterialCount;
		}

		std::vector<ShaderModule> shaderModules;
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_VERTEX_BIT, vertexSpecializationInfo, vertexShader);
		shaderModules.emplace_back(*device, VK_SHADER_STAGE_FRAGMENT_BIT, fragmentSpecializationInfo, fragmentShader);

		std::vector<VkDescriptorSetLayout> descriptorSetLayouts;
		if (gltf)
		{
			descriptorSetLayouts =
			{
				objectDescriptorSetLayout->getHandle(),
				gltfNodeDescriptorSetLayout->getHandle(),
				allGltfMaterialSamplersDescriptorSetLayout->getHandle(),
				gltfMaterialDescriptorSetLayout->getHandle()
			};
		}
		else
		{
			descriptorSetLayouts = { objectDescriptorSetLayout->getHandle() };
		}

		const std::vector<VkPushConstantRange> pushConstantRanges{
			{ VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ShadowPushConstants) }
		};

		RasterizationState rasterizationState = createRasterizationState(VK_CULL_MODE_NONE);
		rasterizationState.depthBiasEnable = VK_TRUE;
		rasterizationState.depthBiasConstantFactor = 1.25f;
		rasterizationState.depthBiasSlopeFactor = 1.75f;

		DepthStencilState depthStencilState = createDepthStencilState(true);
		depthStencilState.depthCompareOp = VK_COMPARE_OP_LESS;

		return createGraphicsPipeline(
			*device,
			*shadowRenderPass.renderPass,
			shaderModules,
			descriptorSetLayouts,
			pushConstantRanges,
			gltf ? createGltfVertexInputState() : createObjShadowVertexInputState(),
			createViewportState(extent),
			rasterizationState,
			depthStencilState,
			createColorBlendState(0u));
	};

	const VkExtent2D csmExtent{ shadowCascadeSize, shadowCascadeSize };
	const VkExtent2D pointExtent{ pointShadowMapSize, pointShadowMapSize };
	const VkExtent2D spotExtent{ spotShadowMapSize, spotShadowMapSize };
	pipelines.shadowGltf = createShadowPipeline("shadows/gltf_shadow.vert.spv", "shadows/gltf_shadow.frag.spv", true, csmExtent);
	pipelines.shadowGltfStatic = createShadowPipeline("shadows/gltf_shadow_static.vert.spv", "shadows/gltf_shadow.frag.spv", true, csmExtent);
	pipelines.shadowGltfPoint = createShadowPipeline("shadows/gltf_shadow.vert.spv", "shadows/gltf_shadow.frag.spv", true, pointExtent);
	pipelines.shadowGltfStaticPoint = createShadowPipeline("shadows/gltf_shadow_static.vert.spv", "shadows/gltf_shadow.frag.spv", true, pointExtent);
	pipelines.shadowGltfSpot = createShadowPipeline("shadows/gltf_shadow.vert.spv", "shadows/gltf_shadow.frag.spv", true, spotExtent);
	pipelines.shadowGltfStaticSpot = createShadowPipeline("shadows/gltf_shadow_static.vert.spv", "shadows/gltf_shadow.frag.spv", true, spotExtent);
	pipelines.shadowObj = createShadowPipeline("shadows/obj_shadow.vert.spv", "shadows/obj_shadow.frag.spv", false, csmExtent);
	pipelines.shadowObjPoint = createShadowPipeline("shadows/obj_shadow.vert.spv", "shadows/obj_shadow.frag.spv", false, pointExtent);
	pipelines.shadowObjSpot = createShadowPipeline("shadows/obj_shadow.vert.spv", "shadows/obj_shadow.frag.spv", false, spotExtent);
}

void MainApp::createParticleCalculateComputePipeline()
{
	std::shared_ptr<ShaderSource> computeShader = std::make_shared<ShaderSource>("particle_system/particleCalculate.comp.spv");

	struct SpecializationData
	{
		uint32_t workGroupSize;
		uint32_t sharedDataSize;
		float gravity;
		float power;
		float soften;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 5> entries{
		{
			{ 0u, offsetof(SpecializationData, workGroupSize), sizeof(uint32_t) },
			{ 1u, offsetof(SpecializationData, sharedDataSize), sizeof(uint32_t) },
			{ 2u, offsetof(SpecializationData, gravity), sizeof(float) },
			{ 3u, offsetof(SpecializationData, power), sizeof(float) },
			{ 4u, offsetof(SpecializationData, soften), sizeof(float) },
		}
	};
	specializationData.workGroupSize = m_workGroupSize;
	specializationData.sharedDataSize = m_workGroupSize / sizeof(glm::vec4);
	specializationData.gravity = 0.002f;
	specializationData.power = 0.75f;
	specializationData.soften = 0.05f;

	VkSpecializationInfo specializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_COMPUTE_BIT, specializationInfo, computeShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ particleComputeDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange computePushConstantRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputeParticlesPushConstants) };
	pushConstantRangeHandles.push_back(computePushConstantRange);

	std::unique_ptr<ComputePipelineState> computePipelineState = std::make_unique<ComputePipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles)
	);
	std::unique_ptr<ComputePipeline> computePipeline = std::make_unique<ComputePipeline>(*device, *computePipelineState, nullptr);

	pipelines.computeParticleCalculate.pipelineState = std::move(computePipelineState);
	pipelines.computeParticleCalculate.pipeline = std::move(computePipeline);
}

void MainApp::createParticleIntegrateComputePipeline()
{
	std::shared_ptr<ShaderSource> computeShader = std::make_shared<ShaderSource>("particle_system/particleIntegrate.comp.spv");

	struct SpecializationData
	{
		uint32_t workGroupSize;
	} specializationData;
	const std::array<VkSpecializationMapEntry, 1> entries{
		{
			{ 0u, to_u32(0 * sizeof(uint32_t)), sizeof(uint32_t) }
		}
	};
	specializationData.workGroupSize = m_workGroupSize;

	VkSpecializationInfo specializationInfo =
	{
		to_u32(entries.size()),
		entries.data(),
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> shaderModules;
	shaderModules.emplace_back(*device, VK_SHADER_STAGE_COMPUTE_BIT, specializationInfo, computeShader);

	std::vector<VkDescriptorSetLayout> descriptorSetLayoutHandles{ particleComputeDescriptorSetLayout->getHandle(), objectDescriptorSetLayout->getHandle() };

	std::vector<VkPushConstantRange> pushConstantRangeHandles;
	VkPushConstantRange computePushConstantRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputeParticlesPushConstants) };
	pushConstantRangeHandles.push_back(computePushConstantRange);

	std::unique_ptr<ComputePipelineState> computePipelineState = std::make_unique<ComputePipelineState>(
		std::make_unique<PipelineLayout>(*device, shaderModules, descriptorSetLayoutHandles, pushConstantRangeHandles)
	);
	std::unique_ptr<ComputePipeline> computePipeline = std::make_unique<ComputePipeline>(*device, *computePipelineState, nullptr);

	pipelines.computeParticleIntegrate.pipelineState = std::move(computePipelineState);
	pipelines.computeParticleIntegrate.pipeline = std::move(computePipeline);
}

void MainApp::createFramebuffers()
{
	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		std::vector<VkImageView> offscreenAttachments{ outputImageViews[i]->getHandle(), velocityImageViews[i]->getHandle(), depthImageViews[i]->getHandle() };
		frameData.offscreenFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *mainRenderPass.renderPass, offscreenAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.offscreenFramebuffers[i]->getHandle(), "outputImageFramebuffer for frame #" + std::to_string(i));

		// Shared by the TAA resolve and the UI composite passes; the two render passes are compatible because
		// they only differ in their load operations
		std::vector<VkImageView> postProcessingAttachments{ postProcessImageViews[i]->getHandle() };
		frameData.postProcessFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *postRenderPass.renderPass, postProcessingAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.postProcessFramebuffers[i]->getHandle(), "postProcessingFramebuffer for frame #" + std::to_string(i));

		std::vector<VkImageView> mrtGeometryBufferAttachments
		{
			positionImageViews[i]->getHandle(),
			normalImageViews[i]->getHandle(),
			uv0ImageViews[i]->getHandle(),
			uv1ImageViews[i]->getHandle(),
			color0ImageViews[i]->getHandle(),
			materialIndexImageViews[i]->getHandle(),
			depthImageViews[i]->getHandle()
		};
		frameData.geometryBufferFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *mrtGeometryBufferRenderPass.renderPass, mrtGeometryBufferAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.geometryBufferFramebuffers[i]->getHandle(), "geometryBufferFramebuffer for frame #" + std::to_string(i));

		// The deferred shading pass only produces the scene color; the resolve pass samples it and the velocity
		// target is left untouched (TAA is only applied to the forward path)
		std::vector<VkImageView> deferredShadingAttachments{ outputImageViews[i]->getHandle(), depthImageViews[i]->getHandle() };
		frameData.deferredShadingFramebuffers[i] = std::make_unique<Framebuffer>(*device, *swapchain, *deferredShadingRenderPass.renderPass, deferredShadingAttachments);
		setDebugUtilsObjectName(device->getHandle(), frameData.deferredShadingFramebuffers[i]->getHandle(), "deferredShadingFramebuffers for frame #" + std::to_string(i));
	}

	// Set clear values
	offscreenFramebufferClearValues.resize(3);
	offscreenFramebufferClearValues[0].color = { 1.0f, 1.0f, 1.0f, 1.0f }; // outputImage
	offscreenFramebufferClearValues[1].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // velocity buffer (no motion)
	offscreenFramebufferClearValues[2].depthStencil = { 1.0f, 0u };

	geometryBufferFramebufferClearValues.resize(7);
	geometryBufferFramebufferClearValues[0].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // positionBuffer
	geometryBufferFramebufferClearValues[1].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // normalBuffer
	geometryBufferFramebufferClearValues[2].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // uv0 buffer
	geometryBufferFramebufferClearValues[3].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // uv1 buffer
	geometryBufferFramebufferClearValues[4].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // color0 buffer
	geometryBufferFramebufferClearValues[5].color = { 0.0f, 0.0f, 0.0f, 0.0f }; // materialIndex buffer
	geometryBufferFramebufferClearValues[6].depthStencil = { 1.0f, 0u };

	deferredShadingFramebufferClearValues.resize(2);
	// outputImage; IMPORTANT: the background clear color is set in the deferredShading.frag method itself since we render a full quad in the deferred step hence the shader is executed for every output pixel
	deferredShadingFramebufferClearValues[0].color = { 1.0f, 1.0f, 1.0f, 1.0f };
	deferredShadingFramebufferClearValues[1].depthStencil = { 1.0f, 0u };
}

void MainApp::createCommandPools()
{
	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandPools[i] = std::make_unique<CommandPool>(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandPools[i]->getHandle(), "commandPool for frame #" + std::to_string(i));
	}
}

void MainApp::createCommandBuffers()
{
	static_assert(commandBufferCountForFrame == 4u, "Command buffer roles assume four command buffers per frame");

	for (uint32_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.commandBuffers[i][0] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][0]->getHandle(), "compute/offscreen commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][1] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][1]->getHandle(), "post-process commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][2] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][2]->getHandle(), "image transfer commandBuffer for frame #" + std::to_string(i));

		frameData.commandBuffers[i][3] = std::make_unique<CommandBuffer>(*frameData.commandPools[i], VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		setDebugUtilsObjectName(device->getHandle(), frameData.commandBuffers[i][3]->getHandle(), "geometry buffer pass commandBuffer for frame #" + std::to_string(i));
	}
}

void MainApp::createDepthResources()
{
	VkFormat depthFormat = getSupportedDepthFormat(device->getPhysicalDevice().getHandle());
	VkExtent3D extent{ swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1 };

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		std::unique_ptr<Image> depthImage = std::make_unique<Image>(*device, depthFormat, extent, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
		depthImageViews[frame] = std::make_unique<ImageView>(std::move(depthImage), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, depthFormat);

		setDebugUtilsObjectName(device->getHandle(), depthImageViews[frame]->getImage()->getHandle(), "depthImage #" + std::to_string(frame));
		setDebugUtilsObjectName(device->getHandle(), depthImageViews[frame]->getHandle(), "depthImageView #" + std::to_string(frame));
	}
}

std::unique_ptr<Image> MainApp::createTextureImage(const std::string &filename)
{
	int texWidth, texHeight, texChannels;

	stbi_uc *pixels = stbi_load(filename.c_str(), &texWidth, &texHeight, &texChannels, STBI_rgb_alpha);
	if (!pixels)
	{
		LOGEANDABORT("Failed to load texture image {}!", filename);
	}

	VkDeviceSize imageSize{ static_cast<VkDeviceSize>(texWidth * texHeight * 4) };
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = imageSize;
	bufferInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_CPU_ONLY;

	Buffer stagingBuffer{ *device, bufferInfo, memoryInfo };
	stagingBuffer.update(pixels, static_cast<size_t>(imageSize));

	stbi_image_free(pixels);

	// Create the texture image
	VkExtent3D extent{ to_u32_checked(texWidth), to_u32_checked(texHeight), 1u };
	std::unique_ptr<Image> textureImage = std::make_unique<Image>(*device, VK_FORMAT_R8G8B8A8_SRGB, extent, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VMA_MEMORY_USAGE_GPU_ONLY /* default values for remaining params */);

	// Transition to the transfer destination, upload, then transition for shader reads in one submission
	CommandBuffer commandBuffer{ *frameData.commandPools[0], VK_COMMAND_BUFFER_LEVEL_PRIMARY };
	commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	commandBuffer.imageBarrier(
		textureImage->getHandle(),
		colorSubresourceRange(),
		VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_NONE, // No dependencies
		VK_ACCESS_2_NONE,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT);
	commandBuffer.copyBufferToImage(stagingBuffer, *textureImage, to_u32_checked(texWidth), to_u32_checked(texHeight));
	commandBuffer.imageBarrier(
		textureImage->getHandle(),
		colorSubresourceRange(),
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_TRANSFER_BIT, // Wait for transfer to finish as the destination
		VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_SHADER_READ_BIT);
	commandBuffer.end();
	commandBuffer.submitAndWait(*m_graphicsQueue);

	return textureImage;
}

void MainApp::createTextureSampler()
{
	textureSampler = createSampler(*device, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_MIPMAP_MODE_LINEAR, true);
}

void MainApp::createGBufferSampler()
{
	gBufferSampler = createSampler(*device, VK_FILTER_NEAREST, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_MIPMAP_MODE_NEAREST, false);
}

void MainApp::createTaaSampler()
{
	// Linear filtering gives the history reprojection sub-pixel accuracy; clamping to the edge keeps
	// out-of-range reprojection coordinates on the image instead of wrapping around to the opposite side
	taaSampler = createSampler(*device, VK_FILTER_LINEAR, VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_MIPMAP_MODE_NEAREST, false, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK);
}

void MainApp::createVertexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	objModelRenderingData.vertexBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		objLoader.vertices.data(),
		objLoader.vertices.size() * sizeof(objLoader.vertices[0]),
		VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | m_rayTracingBufferUsageFlags);
}

void MainApp::createIndexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	objModelRenderingData.indexBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		objLoader.indices.data(),
		objLoader.indices.size() * sizeof(objLoader.indices[0]),
		VK_BUFFER_USAGE_INDEX_BUFFER_BIT | m_rayTracingBufferUsageFlags);
}

void MainApp::createMaterialBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	objModelRenderingData.materialsBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		objLoader.materials.data(),
		objLoader.materials.size() * sizeof(objLoader.materials[0]),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags);
}

void MainApp::createMaterialBuffer(GltfModelRenderingData &gltfModelRenderingData)
{
	std::vector<GltfMaterial> gltfMaterials{};
	for (auto &material : gltfModelRenderingData.gltfModel.materials)
	{
		GltfMaterial gltfMaterial{};

		gltfMaterial.emissiveFactor = material.emissiveFactor;
		// To save space, availabilty and texture coordinate set are combined
		// -1 = texture not used for this material, >= 0 texture used and index of texture coordinate set
		gltfMaterial.colorTextureSet = material.baseColorTexture != nullptr ? material.texCoordSets.baseColor : -1;
		gltfMaterial.normalTextureSet = material.normalTexture != nullptr ? material.texCoordSets.normal : -1;
		gltfMaterial.occlusionTextureSet = material.occlusionTexture != nullptr ? material.texCoordSets.occlusion : -1;
		gltfMaterial.emissiveTextureSet = material.emissiveTexture != nullptr ? material.texCoordSets.emissive : -1;
		gltfMaterial.alphaMask = static_cast<float>(material.alphaMode == gltf::Material::ALPHAMODE_MASK);
		gltfMaterial.alphaMaskCutoff = material.alphaCutoff;
		gltfMaterial.emissiveStrength = material.emissiveStrength;
		gltfMaterial.normalScale = material.normalScale;

		// TODO: glTF specs states that metallic roughness should be preferred, even if specular glosiness is present

		if (material.pbrWorkflows.metallicRoughness)
		{
			// Metallic roughness workflow
			gltfMaterial.workflow = static_cast<float>(PBR_WORKFLOW_METALLIC_ROUGHNESS);
			gltfMaterial.baseColorFactor = material.baseColorFactor;
			gltfMaterial.metallicFactor = material.metallicFactor;
			gltfMaterial.roughnessFactor = material.roughnessFactor;
			gltfMaterial.PhysicalDescriptorTextureSet = material.metallicRoughnessTexture != nullptr ? material.texCoordSets.metallicRoughness : -1;
			gltfMaterial.colorTextureSet = material.baseColorTexture != nullptr ? material.texCoordSets.baseColor : -1;
		}

		if (material.pbrWorkflows.specularGlossiness)
		{
			// Specular glossiness workflow
			gltfMaterial.workflow = static_cast<float>(PBR_WORKFLOW_SPECULAR_GLOSINESS);
			gltfMaterial.PhysicalDescriptorTextureSet = material.extension.specularGlossinessTexture != nullptr ? material.texCoordSets.specularGlossiness : -1;
			gltfMaterial.colorTextureSet = material.extension.diffuseTexture != nullptr ? material.texCoordSets.baseColor : -1;
			gltfMaterial.diffuseFactor = material.extension.diffuseFactor;
			gltfMaterial.specularFactor = glm::vec4(material.extension.specularFactor, 1.0f);
		}

		gltfMaterials.push_back(gltfMaterial);
		allGltfMaterials.push_back(gltfMaterial);
	}

	gltfModelRenderingData.materialsBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		gltfMaterials.data(),
		gltfMaterials.size() * sizeof(GltfMaterial),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags);
}

void MainApp::createMaterialIndicesBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader)
{
	objModelRenderingData.materialsIndexBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		objLoader.materialIndices.data(),
		objLoader.materialIndices.size() * sizeof(objLoader.materialIndices[0]),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags);
}

void MainApp::createUniformBuffers()
{
	// Snapshot target; only the GPU writes it, from the frame copy
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = sizeof(CameraData);
	bufferInfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		cameraBuffers[frame] = Buffer::createHostVisible(*device, sizeof(CameraData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
		setDebugUtilsObjectName(device->getHandle(), cameraBuffers[frame]->getHandle(), "cameraBuffer #" + std::to_string(frame));

		lightBuffers[frame] = Buffer::createHostVisible(*device, sizeof(LightData) * maxLightCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), lightBuffers[frame]->getHandle(), "lightBuffer #" + std::to_string(frame));

		shadowDataBuffers[frame] = Buffer::createHostVisible(*device, sizeof(ShadowData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), shadowDataBuffers[frame]->getHandle(), "shadowDataBuffer #" + std::to_string(frame));
	}
	for (uint32_t historyIndex = 0u; historyIndex < taaFrameCount; ++historyIndex)
	{
		previousFrameCameraBuffers[historyIndex] = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		setDebugUtilsObjectName(device->getHandle(), previousFrameCameraBuffers[historyIndex]->getHandle(), "previousFrameCameraBuffer #" + std::to_string(historyIndex));
	}
}

void MainApp::createSSBOs()
{
	// Snapshot target; only the GPU writes it, from the frame copy
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = sizeof(ObjInstance) * maxObjInstanceCount;
	bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		objInstanceBuffers[frame] = Buffer::createHostVisible(
			*device,
			sizeof(ObjInstance) * maxObjInstanceCount,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
		setDebugUtilsObjectName(device->getHandle(), objInstanceBuffers[frame]->getHandle(), "objInstanceBuffer #" + std::to_string(frame));
	}
	for (uint32_t historyIndex = 0u; historyIndex < taaFrameCount; ++historyIndex)
	{
		previousFrameObjInstanceBuffers[historyIndex] = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo);
		setDebugUtilsObjectName(device->getHandle(), previousFrameObjInstanceBuffers[historyIndex]->getHandle(), "previousFrameObjInstanceBuffer #" + std::to_string(historyIndex));
	}

	gltfInstanceBuffer = Buffer::createHostVisible(
		*device,
		sizeof(GltfInstance) * maxGltfInstanceCount,
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
	setDebugUtilsObjectName(device->getHandle(), gltfInstanceBuffer->getHandle(), "gltfInstanceBuffer");
}

void MainApp::createShadowBatchBuffers()
{
	uint32_t maxStaticGltfDrawsPerPass{ 0u };
	for (const GltfInstance &instance : gltfInstances)
	{
		const GltfModelRenderingData &modelData = gltfModelRenderingDataList[instance.modelIndex];
		for (const vulkr::gltf::Node *node : modelData.gltfModel.linearNodes)
		{
			if (!node->mesh)
			{
				continue;
			}
			const bool nodeIsAnimated = node->index < modelData.animatedNodeFlags.size() && modelData.animatedNodeFlags[node->index];
			for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
			{
				const bool isDynamicCaster = node->skin != nullptr || primitive->morphInfo.w > 0u || nodeIsAnimated;
				if (!isDynamicCaster)
				{
					++maxStaticGltfDrawsPerPass;
				}
			}
		}
	}

	const uint32_t maxShadowPassesPerFrame = shadowCascadeCount + maxPointShadowLights * pointShadowFaceCount + maxSpotShadowLights * spotShadowFaceCount;
	const uint32_t maxObjCommandsPerPass = to_u32(objInstances.size());
	const uint32_t maxGltfDraws = maxStaticGltfDrawsPerPass > 0u ? maxStaticGltfDrawsPerPass : 1u;
	shadowDrawDataCapacity = maxShadowPassesPerFrame * maxGltfDraws;
	shadowIndirectCommandCapacity = maxShadowPassesPerFrame * (maxGltfDraws + maxObjCommandsPerPass);
	if (shadowIndirectCommandCapacity == 0u)
	{
		shadowIndirectCommandCapacity = 1u;
	}

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		shadowDrawDataBuffers[frame] = Buffer::createHostVisible(*device, sizeof(ShadowDrawData) * shadowDrawDataCapacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), shadowDrawDataBuffers[frame]->getHandle(), "shadowDrawDataBuffer #" + std::to_string(frame));
		shadowIndirectBuffers[frame] = Buffer::createHostVisible(*device, sizeof(VkDrawIndexedIndirectCommand) * shadowIndirectCommandCapacity, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), shadowIndirectBuffers[frame]->getHandle(), "shadowIndirectBuffer #" + std::to_string(frame));
	}
}

// Setup and fill the compute shader storage buffers containing the particles
void MainApp::prepareParticleData()
{
	computeParticlesPushConstants.particleCount = to_u32(attractors.size()) * particlesPerAttractor;

	// Initial particle positions
	allParticleData.resize(computeParticlesPushConstants.particleCount);

	std::default_random_engine      rndEngine((unsigned)time(nullptr));
	std::normal_distribution<float> rndDistribution(0.0f, 1.0f);

	for (uint32_t i = 0; i < to_u32(attractors.size()); i++)
	{
		for (uint32_t j = 0; j < particlesPerAttractor; j++)
		{
			Particle &particle = allParticleData[i * particlesPerAttractor + j];

			// First particle in group as heavy center of gravity
			if (j == 0)
			{
				particle.position = glm::vec4(attractors[i] * 1.5f, 90000.0f);
				particle.velocity = glm::vec4(glm::vec4(0.0f));
			}
			else
			{
				// Position
				glm::vec3 position(attractors[i] + glm::vec3(rndDistribution(rndEngine), rndDistribution(rndEngine), rndDistribution(rndEngine)) * 0.75f);
				float     len = glm::length(glm::normalize(position - attractors[i]));
				position.y *= 2.0f - (len * len);

				// Velocity
				glm::vec3 angular = glm::vec3(0.5f, 1.5f, 0.5f) * (((i % 2) == 0) ? 1.0f : -1.0f);
				glm::vec3 velocity = glm::cross((position - attractors[i]), angular) + glm::vec3(rndDistribution(rndEngine), rndDistribution(rndEngine), rndDistribution(rndEngine) * 0.025f);

				float mass = (rndDistribution(rndEngine) * 0.5f + 0.5f) * 75.0f;
				particle.position = glm::vec4(position, mass);
				particle.velocity = glm::vec4(velocity, 0.0f);
			}

			// Color gradient offset
			particle.velocity.w = (float)i * 1.0f / static_cast<uint32_t>(attractors.size());
		}
	}

	particleBufferSize = allParticleData.size() * sizeof(Particle);

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		particleBuffers[frame] = Buffer::createDeviceLocal(
			*device,
			*m_graphicsQueue,
			*frameData.commandPools[0],
			allParticleData.data(),
			particleBufferSize,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), particleBuffers[frame]->getHandle(), "particleBuffer #" + std::to_string(frame));
	}
}

void MainApp::createDescriptorPool()
{
	// Every glTF mesh node gets its own uniform buffer descriptor set, so size that count from the loaded scenes instead of guessing.
	uint32_t gltfMeshNodeCount{ 0u };
	uint32_t gltfMaterialCount{ 0u };
	for (const GltfModelRenderingData &gltfModelRenderingData : gltfModelRenderingDataList)
	{
		for (const gltf::Node *node : gltfModelRenderingData.gltfModel.linearNodes)
		{
			if (node->mesh)
			{
				++gltfMeshNodeCount;
			}
		}
		gltfMaterialCount += to_u32_checked(gltfModelRenderingData.gltfModel.materials.size());
	}

	// Each glTF material owns a five-sampler set, and the deferred/ray tracing path repeats those five arrays for
	// every material in the combined buffer (glTF and converted OBJ materials) in one set.
	const uint32_t combinedMaterialCount{ to_u32_checked(allGltfMaterials.size()) };
	const uint32_t textureCount{ to_u32_checked(textureImageViews.size()) };
	const uint32_t modelCount{ to_u32(gltfModelRenderingDataList.size()) };

	// maxSets counts descriptor sets, not descriptors. Deriving it from the descriptor counts over-allocates and
	// hides a missing binding; enumerate the sets instead.
	const uint32_t setCount{ 4u * maxFramesInFlight + postProcessSetCount + taaFrameCount + 3u + modelCount + gltfMaterialCount + maxFramesInFlight * gltfMeshNodeCount };
	const uint32_t uniformBufferCount{ 3u * maxFramesInFlight + taaFrameCount + maxFramesInFlight * gltfMeshNodeCount };
	const uint32_t storageBufferCount{ 5u * maxFramesInFlight + taaFrameCount + maxFramesInFlight * gltfMeshNodeCount + modelCount + 1u };
	const uint32_t combinedImageSamplerCount{ 3u * postProcessSetCount + 6u * maxFramesInFlight + textureCount + 5u * combinedMaterialCount + 5u * gltfMaterialCount + 3u * maxFramesInFlight + 7u * maxFramesInFlight };

	std::vector<VkDescriptorPoolSize> poolSizes{
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uniformBufferCount },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storageBufferCount },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, combinedImageSamplerCount },
	};

	descriptorPool = std::make_unique<DescriptorPool>(*device, poolSizes, setCount, 0);
}

void MainApp::createDescriptorSets()
{
	// Texture Descriptor Set (shared; textures do not change per frame)
	textureDescriptorSet = std::make_unique<DescriptorSet>(*device, *descriptorPool, *textureDescriptorSetLayout);
	setDebugUtilsObjectName(device->getHandle(), textureDescriptorSet->getHandle(), "textureDescriptorSet");

	std::vector<VkDescriptorImageInfo> textureImageInfos;
	textureImageInfos.reserve(textureImageViews.size());
	for (auto &texture : textureImageViews)
	{
		textureImageInfos.push_back({ textureSampler->getHandle(), texture->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL });
	}

	textureDescriptorSet->update(
	{
		writeDescriptorImage(textureDescriptorSet->getHandle(), 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, textureImageInfos.front(), 0u, to_u32_checked(textureImageInfos.size()))
	});

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		// Global Data Descriptor Set (camera and lights)
		globalDescriptorSets[frame] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *globalDescriptorSetLayout);
		setDebugUtilsObjectName(device->getHandle(), globalDescriptorSets[frame]->getHandle(), "globalDescriptorSet #" + std::to_string(frame));

		const VkDescriptorBufferInfo cameraBufferInfo{ cameraBuffers[frame]->getHandle(), 0u, sizeof(CameraData) };
		const VkDescriptorBufferInfo lightBufferInfo{ lightBuffers[frame]->getHandle(), 0u, sizeof(LightData) * maxLightCount };
		const VkDescriptorBufferInfo shadowDataBufferInfo{ shadowDataBuffers[frame]->getHandle(), 0u, sizeof(ShadowData) };
		const VkDescriptorImageInfo csmShadowImageInfo{ shadowSampler->getHandle(), csmShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo pointShadowImageInfo{ shadowSampler->getHandle(), pointShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo staticPointShadowImageInfo{ shadowSampler->getHandle(), staticPointShadowView->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo spotShadowImageInfo{ shadowSampler->getHandle(), spotShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo staticSpotShadowImageInfo{ shadowSampler->getHandle(), staticSpotShadowView->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo csmDepthImageInfo{ shadowDepthSampler->getHandle(), csmShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo pointDepthImageInfo{ shadowDepthSampler->getHandle(), pointShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo staticPointDepthImageInfo{ shadowDepthSampler->getHandle(), staticPointShadowView->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo spotDepthImageInfo{ shadowDepthSampler->getHandle(), spotShadowViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
		const VkDescriptorImageInfo staticSpotDepthImageInfo{ shadowDepthSampler->getHandle(), staticSpotShadowView->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };

		globalDescriptorSets[frame]->update(
		{
			writeDescriptorBuffer(globalDescriptorSets[frame]->getHandle(), 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, cameraBufferInfo),
			writeDescriptorBuffer(globalDescriptorSets[frame]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, lightBufferInfo),
			writeDescriptorBuffer(globalDescriptorSets[frame]->getHandle(), 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, shadowDataBufferInfo),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 3u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, csmShadowImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 4u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, pointShadowImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 5u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, staticPointShadowImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 6u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, spotShadowImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 7u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, staticSpotShadowImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 8u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, csmDepthImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 9u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, pointDepthImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 10u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, staticPointDepthImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 11u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, spotDepthImageInfo, 0u, 1u),
			writeDescriptorImage(globalDescriptorSets[frame]->getHandle(), 12u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, staticSpotDepthImageInfo, 0u, 1u)
		});

		// Object Instance Descriptor Set
		objectDescriptorSets[frame] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *objectDescriptorSetLayout);
		setDebugUtilsObjectName(device->getHandle(), objectDescriptorSets[frame]->getHandle(), "objectDescriptorSet #" + std::to_string(frame));

		const VkDescriptorBufferInfo objInstanceBufferInfo{ objInstanceBuffers[frame]->getHandle(), 0u, sizeof(ObjInstance) * maxObjInstanceCount };
		const VkDescriptorBufferInfo gltfInstanceBufferInfo{ gltfInstanceBuffer->getHandle(), 0u, sizeof(GltfInstance) * maxGltfInstanceCount };
		const VkDescriptorBufferInfo shadowDrawDataBufferInfo{ shadowDrawDataBuffers[frame]->getHandle(), 0u, sizeof(ShadowDrawData) * shadowDrawDataCapacity };
		objectDescriptorSets[frame]->update(
		{
			writeDescriptorBuffer(objectDescriptorSets[frame]->getHandle(), 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, objInstanceBufferInfo),
			writeDescriptorBuffer(objectDescriptorSets[frame]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gltfInstanceBufferInfo),
			writeDescriptorBuffer(objectDescriptorSets[frame]->getHandle(), 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, shadowDrawDataBufferInfo)
		});

		// Particle Buffer Descriptor Set
		particleComputeDescriptorSets[frame] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *particleComputeDescriptorSetLayout);
		setDebugUtilsObjectName(device->getHandle(), particleComputeDescriptorSets[frame]->getHandle(), "particleComputeDescriptorSet #" + std::to_string(frame));

		const VkDescriptorBufferInfo particleBufferInfo{ particleBuffers[frame]->getHandle(), 0u, sizeof(Particle) * computeParticlesPushConstants.particleCount };
		particleComputeDescriptorSets[frame]->update(
		{
			writeDescriptorBuffer(particleComputeDescriptorSets[frame]->getHandle(), 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, particleBufferInfo)
		});

		// Geometry Buffer Descriptor Set
		geometryBufferDescriptorSets[frame] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *geometryBufferDescriptorSetLayout);
		setDebugUtilsObjectName(device->getHandle(), geometryBufferDescriptorSets[frame]->getHandle(), "geometryBufferDescriptorSet #" + std::to_string(frame));

		const std::array<VkDescriptorImageInfo, 6> geometryDataImageInfos
		{
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), positionImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), normalImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), uv0ImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), uv1ImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), color0ImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
			VkDescriptorImageInfo{ gBufferSampler->getHandle(), materialIndexImageViews[frame]->getHandle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL },
		};

		// The geometry buffer set has one binding per image, so each one needs its own write
		std::vector<VkWriteDescriptorSet> geometryBufferWrites;
		geometryBufferWrites.reserve(geometryDataImageInfos.size());
		for (size_t i = 0; i < geometryDataImageInfos.size(); ++i)
		{
			geometryBufferWrites.push_back(writeDescriptorImage(geometryBufferDescriptorSets[frame]->getHandle(), to_u32(i), VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, geometryDataImageInfos[i]));
		}
		geometryBufferDescriptorSets[frame]->update(geometryBufferWrites);
	}

	// Post-processing and TAA sets live on independent rings. The post set depends on the frame slot (velocity and
	// scene color) and the TAA phase (history), so it needs maxFramesInFlight * taaFrameCount combinations.
	for (uint32_t slot = 0u; slot < maxFramesInFlight; ++slot)
	{
		for (uint32_t phase = 0u; phase < taaFrameCount; ++phase)
		{
			const uint32_t setIndex = slot * taaFrameCount + phase;
			const uint32_t historyIndex = (phase + maxFramesInFlight) % taaFrameCount;

			// Bindings 0, 1 and 2 are the history image, velocity image and scene color image respectively. They are
			// sampled (not loaded/stored) so that the shader never has to declare a storage image format qualifier that
			// might disagree with the swapchain-derived formats, and so the history can be filtered when it is reprojected.
			postProcessingDescriptorSets[setIndex] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *postProcessingDescriptorSetLayout);
			setDebugUtilsObjectName(device->getHandle(), postProcessingDescriptorSets[setIndex]->getHandle(), "postProcessingDescriptorSet #" + std::to_string(setIndex));

			const VkDescriptorImageInfo historyImageInfo{ taaSampler->getHandle(), historyImageViews[historyIndex]->getHandle(), VK_IMAGE_LAYOUT_GENERAL };
			const VkDescriptorImageInfo velocityImageInfo{ taaSampler->getHandle(), velocityImageViews[slot]->getHandle(), VK_IMAGE_LAYOUT_GENERAL };
			const VkDescriptorImageInfo sceneColorImageInfo{ taaSampler->getHandle(), outputImageViews[slot]->getHandle(), VK_IMAGE_LAYOUT_GENERAL };
			postProcessingDescriptorSets[setIndex]->update(
			{
				writeDescriptorImage(postProcessingDescriptorSets[setIndex]->getHandle(), 0u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, historyImageInfo),
				writeDescriptorImage(postProcessingDescriptorSets[setIndex]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, velocityImageInfo),
				writeDescriptorImage(postProcessingDescriptorSets[setIndex]->getHandle(), 2u, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sceneColorImageInfo)
			});
		}
	}

	// TAA Descriptor Sets; a set is reused every taaFrameCount frames and binds the snapshots written one frame earlier.
	for (uint32_t phase = 0u; phase < taaFrameCount; ++phase)
	{
		const uint32_t previousIndex = (phase + maxFramesInFlight) % taaFrameCount;
		taaDescriptorSets[phase] = std::make_unique<DescriptorSet>(*device, *descriptorPool, *taaDescriptorSetLayout);
		setDebugUtilsObjectName(device->getHandle(), taaDescriptorSets[phase]->getHandle(), "taaDescriptorSet #" + std::to_string(phase));

		const VkDescriptorBufferInfo previousFrameCameraBufferInfo{ previousFrameCameraBuffers[previousIndex]->getHandle(), 0u, sizeof(CameraData) };
		const VkDescriptorBufferInfo previousFrameObjInstanceBufferInfo{ previousFrameObjInstanceBuffers[previousIndex]->getHandle(), 0u, sizeof(ObjInstance) * maxObjInstanceCount };
		taaDescriptorSets[phase]->update(
		{
			writeDescriptorBuffer(taaDescriptorSets[phase]->getHandle(), 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, previousFrameCameraBufferInfo),
			writeDescriptorBuffer(taaDescriptorSets[phase]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, previousFrameObjInstanceBufferInfo)
		});
	}

	// Per-Material descriptor sets. The bindless sampler arrays are indexed by the combined material index, so
	// OBJ materials (appended to allGltfMaterials when their model loaded) fill the same arrays as the glTF ones.
	// TODO currently we're passing in the textureImageViews[0] (could use historyImageViews[currentFrame]) as the "default" but it shouldn't be used based on the flag in GltfMaterial; 
	// should check if this works, this also assumes that there is atelast one texture
	VkDescriptorImageInfo defaultEmptyDescriptorImageInfo{};
	defaultEmptyDescriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	defaultEmptyDescriptorImageInfo.imageView = textureImageViews[0]->getHandle();
	defaultEmptyDescriptorImageInfo.sampler = textureSampler->getHandle();

	std::vector<VkDescriptorImageInfo> colorMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> physicalDescriptorMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> normalMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> aoMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);
	std::vector<VkDescriptorImageInfo> emissiveMaps(allGltfMaterials.size(), defaultEmptyDescriptorImageInfo);

	for (auto &gltfModelToRender : gltfModelRenderingDataList)
	{
		for (auto &material : gltfModelToRender.gltfModel.materials)
		{
			VkDescriptorSetAllocateInfo descriptorSetAllocInfo{};
			descriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			descriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
			descriptorSetAllocInfo.pSetLayouts = &gltfMaterialSamplersDescriptorSetLayout->getHandle();
			descriptorSetAllocInfo.descriptorSetCount = 1u;
			VK_CHECK(vkAllocateDescriptorSets(device->getHandle(), &descriptorSetAllocInfo, &material.descriptorSet));

			const uint32_t perMaterialTextureCount = 5u;
			std::array<VkDescriptorImageInfo, perMaterialTextureCount> imageDescriptors = {
				defaultEmptyDescriptorImageInfo,
					defaultEmptyDescriptorImageInfo,
					material.normalTexture ? material.normalTexture->descriptor : defaultEmptyDescriptorImageInfo,
					material.occlusionTexture ? material.occlusionTexture->descriptor : defaultEmptyDescriptorImageInfo,
					material.emissiveTexture ? material.emissiveTexture->descriptor : defaultEmptyDescriptorImageInfo
			};

			// TODO: glTF specs states that metallic roughness should be preferred, even if specular glosiness is present

			if (material.pbrWorkflows.metallicRoughness)
			{
				if (material.baseColorTexture)
				{
					imageDescriptors[0] = material.baseColorTexture->descriptor;
				}
				if (material.metallicRoughnessTexture)
				{
					imageDescriptors[1] = material.metallicRoughnessTexture->descriptor;
				}
			}

			if (material.pbrWorkflows.specularGlossiness)
			{
				if (material.extension.diffuseTexture)
				{
					imageDescriptors[0] = material.extension.diffuseTexture->descriptor;
				}
				if (material.extension.specularGlossinessTexture)
				{
					imageDescriptors[1] = material.extension.specularGlossinessTexture->descriptor;
				}
			}

			std::array<VkWriteDescriptorSet, perMaterialTextureCount> writeDescriptorSets{};
			for (size_t i = 0; i < perMaterialTextureCount; i++)
			{
				writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
				writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
				writeDescriptorSets[i].descriptorCount = 1u;
				writeDescriptorSets[i].dstSet = material.descriptorSet;
				writeDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
				writeDescriptorSets[i].pImageInfo = &imageDescriptors[i];
			}

			vkUpdateDescriptorSets(device->getHandle(), static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, NULL);

			// Populate samplers at this material's slot in the combined arrays
			const uint32_t combinedMaterialIndex = gltfModelToRender.materialBufferOffset + material.index;
			colorMaps[combinedMaterialIndex] = imageDescriptors[0];
			physicalDescriptorMaps[combinedMaterialIndex] = imageDescriptors[1];
			normalMaps[combinedMaterialIndex] = imageDescriptors[2];
			aoMaps[combinedMaterialIndex] = imageDescriptors[3];
			emissiveMaps[combinedMaterialIndex] = imageDescriptors[4];
		}

		// Model node (matrices)
		{
			// Per-Node descriptor set
			for (auto &node : gltfModelToRender.gltfModel.nodes)
			{
				setupNodeDescriptorSet(node, gltfModelToRender.gltfModel.morphTargetBuffer.get());
			}
		}

		// Material Buffer per model
		{
			VkDescriptorSetAllocateInfo gltfMaterialsDescriptorSetAllocateInfo{};
			gltfMaterialsDescriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			gltfMaterialsDescriptorSetAllocateInfo.descriptorPool = descriptorPool->getHandle();
			gltfMaterialsDescriptorSetAllocateInfo.pSetLayouts = &gltfMaterialDescriptorSetLayout->getHandle();
			gltfMaterialsDescriptorSetAllocateInfo.descriptorSetCount = 1u;

			gltfModelToRender.materialsBufferDescriptorSet = std::make_unique<DescriptorSet>(*device, gltfMaterialsDescriptorSetAllocateInfo);

			VkDescriptorBufferInfo gltfMaterialBufferInfo{};
			gltfMaterialBufferInfo.buffer = gltfModelToRender.materialsBuffer->getHandle();
			gltfMaterialBufferInfo.offset = 0;
			gltfMaterialBufferInfo.range = sizeof(GltfMaterial) * gltfModelToRender.gltfModel.materials.size();

			VkWriteDescriptorSet writeDescriptorSet{};
			writeDescriptorSet.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writeDescriptorSet.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			writeDescriptorSet.descriptorCount = 1;
			writeDescriptorSet.dstSet = gltfModelToRender.materialsBufferDescriptorSet->getHandle();
			writeDescriptorSet.dstBinding = 0;
			writeDescriptorSet.pBufferInfo = &gltfMaterialBufferInfo;
			vkUpdateDescriptorSets(device->getHandle(), 1, &writeDescriptorSet, 0, nullptr);

		}
	}

	// OBJ materials only contribute their diffuse texture as the base colour map; the remaining maps stay at the
	// default image because their texture sets are -1 in the converted material.
	for (auto &objModelToRender : objModelRenderingDataList)
	{
		for (size_t materialIndex = 0u; materialIndex < objModelToRender.materialTextureIDs.size(); ++materialIndex)
		{
			const int32_t textureID = objModelToRender.materialTextureIDs[materialIndex];
			if (textureID >= 0)
			{
				colorMaps[objModelToRender.materialBufferOffset + materialIndex] = textureImageInfos[objModelToRender.txtOffset + static_cast<uint64_t>(textureID)];
			}
		}
	}

	{
		// TODO: move buffer creation out of this method
		// Create gltfMaterialsBuffer
		const VkDeviceSize bufferSize{ sizeof(GltfMaterial) * allGltfMaterials.size() };

		gltfMaterialsBuffer = Buffer::createDeviceLocal(
			*device,
			*m_graphicsQueue,
			*frameData.commandPools[0],
			allGltfMaterials.data(),
			bufferSize,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | m_rayTracingBufferUsageFlags);

		// Create descriptor set
		gltfMaterialDescriptorSet = std::make_unique<DescriptorSet>(*device, *descriptorPool, *gltfMaterialDescriptorSetLayout);

		// Write to descriptor set
		VkDescriptorBufferInfo gltfMaterialBufferInfo{};
		gltfMaterialBufferInfo.buffer = gltfMaterialsBuffer->getHandle();
		gltfMaterialBufferInfo.offset = 0;
		gltfMaterialBufferInfo.range = bufferSize;

		gltfMaterialDescriptorSet->update({ writeDescriptorBuffer(gltfMaterialDescriptorSet->getHandle(), 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gltfMaterialBufferInfo) });
	}

	// allGltfMaterialSamplersDescriptors
	{
		VkDescriptorSetAllocateInfo allGltfMaterialDescriptorSetAllocInfo{};
		allGltfMaterialDescriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
		allGltfMaterialDescriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
		allGltfMaterialDescriptorSetAllocInfo.pSetLayouts = &allGltfMaterialSamplersDescriptorSetLayout->getHandle();
		allGltfMaterialDescriptorSetAllocInfo.descriptorSetCount = 1u;
		allGltfMaterialSamplersDescriptorSet = std::make_unique<DescriptorSet>(*device, allGltfMaterialDescriptorSetAllocInfo);

		std::array<VkWriteDescriptorSet, 5> writeDescriptorSets{};
		for (size_t i = 0; i < 5; i++)
		{
			writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			writeDescriptorSets[i].descriptorCount = to_u32_checked(allGltfMaterials.size());
			writeDescriptorSets[i].dstSet = allGltfMaterialSamplersDescriptorSet->getHandle();
			writeDescriptorSets[i].dstBinding = static_cast<uint32_t>(i);
		}
		writeDescriptorSets[0].pImageInfo = colorMaps.data();
		writeDescriptorSets[1].pImageInfo = physicalDescriptorMaps.data();
		writeDescriptorSets[2].pImageInfo = normalMaps.data();
		writeDescriptorSets[3].pImageInfo = aoMaps.data();
		writeDescriptorSets[4].pImageInfo = emissiveMaps.data();

		vkUpdateDescriptorSets(device->getHandle(), static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, NULL);
	}
}

void MainApp::setupNodeDescriptorSet(vulkr::gltf::Node *node, Buffer *morphTargetBuffer)
{
	if (node->mesh)
	{
		VkDescriptorBufferInfo morphBufferInfo{};
		morphBufferInfo.buffer = morphTargetBuffer->getHandle();
		morphBufferInfo.offset = 0;
		morphBufferInfo.range = VK_WHOLE_SIZE;

		for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
		{
			VkDescriptorSetAllocateInfo descriptorSetAllocInfo{};
			descriptorSetAllocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
			descriptorSetAllocInfo.descriptorPool = descriptorPool->getHandle();
			descriptorSetAllocInfo.pSetLayouts = &gltfNodeDescriptorSetLayout->getHandle();
			descriptorSetAllocInfo.descriptorSetCount = 1u;
			VK_CHECK(vkAllocateDescriptorSets(device->getHandle(), &descriptorSetAllocInfo, &node->mesh->uniformBuffer.descriptorSets[frame]));

			const std::vector<VkWriteDescriptorSet> writeDescriptorSets{
				writeDescriptorBuffer(node->mesh->uniformBuffer.descriptorSets[frame], 0u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, node->mesh->uniformBuffer.descriptors[frame]),
				writeDescriptorBuffer(node->mesh->uniformBuffer.descriptorSets[frame], 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, morphBufferInfo)
			};
			vkUpdateDescriptorSets(device->getHandle(), to_u32(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, nullptr);
		}
	}

	for (auto &child : node->children)
	{
		setupNodeDescriptorSet(child, morphTargetBuffer);
	}
}

void MainApp::createFrameTimeQueryPool()
{
	const VkPhysicalDeviceProperties &properties = device->getPhysicalDevice().getProperties();
	m_timestampPeriod = properties.limits.timestampPeriod;
	m_timestampValidBits = device->getPhysicalDevice().getQueueFamilyProperties()[m_graphicsQueue->getFamilyIndex()].timestampValidBits;
	if (m_timestampPeriod <= 0.0f || m_timestampValidBits == 0u)
	{
		return;
	}

	VkQueryPoolCreateInfo queryPoolInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	queryPoolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
	queryPoolInfo.queryCount = maxFramesInFlight * 2u;
	VK_CHECK(vkCreateQueryPool(device->getHandle(), &queryPoolInfo, nullptr, &m_frameTimeQueryPool));
}

void MainApp::readFrameTime()
{
	if (m_frameTimeQueryPool == VK_NULL_HANDLE || frameCounter < maxFramesInFlight)
	{
		return;
	}

	uint64_t timestamps[2]{};
	const VkResult result = vkGetQueryPoolResults(
		device->getHandle(),
		m_frameTimeQueryPool,
		to_u32(currentFrame) * 2u,
		2u,
		sizeof(timestamps),
		timestamps,
		sizeof(uint64_t),
		VK_QUERY_RESULT_64_BIT);
	if (result != VK_SUCCESS)
	{
		return;
	}

	const uint64_t mask = m_timestampValidBits >= 64u ? ~0ull : ((1ull << m_timestampValidBits) - 1ull);
	const uint64_t start = timestamps[0] & mask;
	const uint64_t end = timestamps[1] & mask;
	const uint64_t ticks = (end - start) & mask;
	if (ticks == 0u)
	{
		return;
	}

	const double gpuFrameSeconds = static_cast<double>(ticks) * m_timestampPeriod * 1.0e-9;
	m_gpuFrameSeconds = m_gpuFrameSeconds > 0.0 ? m_gpuFrameSeconds * 0.85 + gpuFrameSeconds * 0.15 : gpuFrameSeconds;
}

void MainApp::updateUncappedFps(double cpuFrameSeconds)
{
	const double frameSeconds = std::max(cpuFrameSeconds, m_gpuFrameSeconds);
	if (frameSeconds <= 0.0)
	{
		return;
	}

	const float instantFps = static_cast<float>(1.0 / frameSeconds);
	m_uncappedFps = m_uncappedFps > 0.0f ? m_uncappedFps * 0.85f + instantFps * 0.15f : instantFps;
}

float MainApp::getUncappedFps() const
{
	return m_uncappedFps;
}

void MainApp::createSemaphoreAndFencePools()
{
	semaphorePool = std::make_unique<SemaphorePool>(*device);
	fencePool = std::make_unique<FencePool>(*device);
}

void MainApp::loadTextureImages(const std::vector<std::string> &textureFiles)
{
	LOGD("Loading {} texture files..", std::to_string(textureFiles.size()));
	int x = 1;
	for (const std::string &textureFile : textureFiles)
	{
		LOGD(std::to_string(x++) + ": processing " + textureFile);

		std::unique_ptr<Image> imageOfTexture = createTextureImage(std::string("../../assets/textures/" + textureFile).c_str());
		VkFormat textureImageFormat = imageOfTexture->getFormat();

		std::unique_ptr<ImageView> texture = std::make_unique<ImageView>(std::move(imageOfTexture), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, textureImageFormat);
		textureImageViews.emplace_back(std::move(texture));
	}
}

void MainApp::setupSynchronizationObjects()
{
	imagesInFlight.resize(swapchain->getImages().size(), VK_NULL_HANDLE);

	// The semaphore that the output image copy signals and the presentation waits on is per swapchain image rather than
	// per frame, because presentation may still be using a frame's semaphore by the time that frame comes around again
	frameData.outputImageCopyFinishedSemaphores.resize(swapchain->getImages().size(), VK_NULL_HANDLE);
	for (size_t i = 0; i < frameData.outputImageCopyFinishedSemaphores.size(); ++i)
	{
		frameData.outputImageCopyFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		setDebugUtilsObjectName(device->getHandle(), frameData.outputImageCopyFinishedSemaphores[i], "outputImageCopyFinishedSemaphores for swapchain image #" + std::to_string(i));
	}

	for (size_t i = 0; i < maxFramesInFlight; ++i)
	{
		frameData.imageAvailableSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.geometryBufferPopulationFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.offscreenRenderingFinishedSemaphores[i] = semaphorePool->requestSemaphore();
		frameData.postProcessRenderingFinishedSemaphores[i] = semaphorePool->requestSemaphore();

		frameData.inFlightFences[i] = fencePool->requestFence();

		setDebugUtilsObjectName(device->getHandle(), frameData.imageAvailableSemaphores[i], "imageAvailableSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.geometryBufferPopulationFinishedSemaphores[i], "geometryBufferPopulationFinishedSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.offscreenRenderingFinishedSemaphores[i], "offscreenRenderingFinishedSemaphores for frame #" + std::to_string(i));
		setDebugUtilsObjectName(device->getHandle(), frameData.postProcessRenderingFinishedSemaphores[i], "postProcessRenderingFinishedSemaphores for frame #" + std::to_string(i));
	}
}

// Converts a Wavefront material into the combined material buffer the deferred shading pass (and the deferred
// G-buffer) index. OBJ shading has no metallic/roughness textures, so the metallic-roughness workflow with the
// shininess mapping used by the forward/ray tracing Cook-Torrance path is the closest representation.
static GltfMaterial createDeferredObjMaterial(const MaterialObj &material)
{
	GltfMaterial deferredMaterial{};
	deferredMaterial.baseColorFactor = glm::vec4(material.diffuse, material.dissolve);
	deferredMaterial.emissiveFactor = glm::vec4(0.0f); // The forward and ray tracing OBJ paths ignore emission
	deferredMaterial.workflow = static_cast<float>(PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES);
	deferredMaterial.colorTextureSet = material.textureID >= 0 ? 0 : -1;
	deferredMaterial.PhysicalDescriptorTextureSet = -1;
	deferredMaterial.normalTextureSet = -1;
	deferredMaterial.occlusionTextureSet = -1;
	deferredMaterial.emissiveTextureSet = -1;
	deferredMaterial.metallicFactor = 0.0f;
	deferredMaterial.roughnessFactor = glm::clamp(1.0f - (material.shininess - 4.0f) / 252.0f, 0.05f, 1.0f);
	deferredMaterial.alphaMask = 0.0f;
	deferredMaterial.alphaMaskCutoff = 0.0f;
	deferredMaterial.emissiveStrength = 0.0f;
	deferredMaterial.normalScale = 1.0f;
	return deferredMaterial;
}

void MainApp::loadObjModel(const std::string &objFilePath)
{
	ObjModelRenderingData objModelRenderingData;
	ObjLoader objLoader;
	objLoader.loadModel(objFilePath.c_str());

	// Applying gamma correction to convert the ambient, diffuse and specular values from srgb non-linear to srgb linear prior to usage in shaders
	for (auto &m : objLoader.materials)
	{
		m.ambient = glm::pow(m.ambient, glm::vec3(2.2f));
		m.diffuse = glm::pow(m.diffuse, glm::vec3(2.2f));
		m.specular = glm::pow(m.specular, glm::vec3(2.2f));
	}

	// Append the converted materials in load order; the deferred pass resolves them as materialBufferOffset +
	// local material index, exactly like glTF primitives resolve their model's block.
	objModelRenderingData.materialBufferOffset = to_u32_checked(allGltfMaterials.size());
	objModelRenderingData.materialTextureIDs.reserve(objLoader.materials.size());
	for (const MaterialObj &material : objLoader.materials)
	{
		allGltfMaterials.push_back(createDeferredObjMaterial(material));
		objModelRenderingData.materialTextureIDs.push_back(material.textureID);
	}

	objModelRenderingData.verticesCount = to_u32_checked(objLoader.vertices.size());
	objModelRenderingData.indicesCount = to_u32_checked(objLoader.indices.size());

	if (!objLoader.vertices.empty())
	{
		objModelRenderingData.boundsMin = objLoader.vertices.front().position;
		objModelRenderingData.boundsMax = objLoader.vertices.front().position;
		for (const VertexObj &vertex : objLoader.vertices)
		{
			objModelRenderingData.boundsMin = glm::min(objModelRenderingData.boundsMin, vertex.position);
			objModelRenderingData.boundsMax = glm::max(objModelRenderingData.boundsMax, vertex.position);
		}
		objModelRenderingData.boundsValid = true;
	}

	createVertexBuffer(objModelRenderingData, objLoader);
	createIndexBuffer(objModelRenderingData, objLoader);
	createMaterialBuffer(objModelRenderingData, objLoader);
	createMaterialIndicesBuffer(objModelRenderingData, objLoader);

	std::string objNb = std::to_string(objModelRenderingDataList.size());
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.vertexBuffer->getHandle(), (std::string("vertex_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.indexBuffer->getHandle(), (std::string("index_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.materialsBuffer->getHandle(), (std::string("mat_" + objNb).c_str()));
	setDebugUtilsObjectName(device->getHandle(), objModelRenderingData.materialsIndexBuffer->getHandle(), (std::string("matIdx_" + objNb).c_str()));

	objModelRenderingData.objFilePath = objFilePath;
	objModelRenderingData.txtOffset = static_cast<uint64_t>(textureImageViews.size());
	loadTextureImages(objLoader.textures);

	objModelRenderingDataList.push_back(std::move(objModelRenderingData));
}

void MainApp::loadGltfModel(const std::string &gltfFilePath)
{
	LOGD("Started loading scene from {}", gltfFilePath);
	GltfModelRenderingData gltfModelRenderingData;
	gltfModelRenderingData.filePath = gltfFilePath;
	auto tStart = std::chrono::high_resolution_clock::now();
	gltfModelRenderingData.gltfModel.loadFromFile(gltfFilePath, device.get(), frameData.commandPools[0].get(), m_transferQueue->getHandle(), 1.0f, maxFramesInFlight);

	// Assets may ship a scene.json next to the model that describes their lights
	const size_t separatorIndex = gltfFilePath.find_last_of("/\\");
	const std::string assetDirectory = separatorIndex == std::string::npos ? std::string() : gltfFilePath.substr(0u, separatorIndex + 1u);
	gltfModelRenderingData.sceneLighting = loadSceneLighting(assetDirectory + "scene.json", iesProfileAddresses);

	// Record which nodes are driven by animation channels. Point-light shadows split static and animated casters:
	// a transform-animated node must go into the dynamic layer even if it is not skinned or morph-targeted.
	gltfModelRenderingData.animatedNodeFlags.assign(gltfModelRenderingData.gltfModel.linearNodes.size(), false);
	for (const gltf::Animation &animation : gltfModelRenderingData.gltfModel.animations)
	{
		for (const gltf::AnimationChannel &channel : animation.channels)
		{
			if (channel.node != nullptr && channel.node->index < gltfModelRenderingData.animatedNodeFlags.size())
			{
				gltfModelRenderingData.animatedNodeFlags[channel.node->index] = true;
			}
		}
	}

	// A static child of an animated parent still moves in world space, so propagate the flag down the hierarchy.
	const auto propagateAnimatedFlags = [&](const auto &self, gltf::Node *node, bool inherited) -> void
	{
		const bool nodeAnimated = node->index < gltfModelRenderingData.animatedNodeFlags.size() && gltfModelRenderingData.animatedNodeFlags[node->index];
		const bool animated = inherited || nodeAnimated;
		if (node->index < gltfModelRenderingData.animatedNodeFlags.size())
		{
			gltfModelRenderingData.animatedNodeFlags[node->index] = animated;
		}
		for (gltf::Node *child : node->children)
		{
			self(self, child, animated);
		}
	};
	for (gltf::Node *root : gltfModelRenderingData.gltfModel.nodes)
	{
		propagateAnimatedFlags(propagateAnimatedFlags, root, false);
	}

	for (const gltf::Node *node : gltfModelRenderingData.gltfModel.linearNodes)
	{
		if (!node->mesh)
		{
			continue;
		}
		const bool nodeIsAnimated = node->index < gltfModelRenderingData.animatedNodeFlags.size() && gltfModelRenderingData.animatedNodeFlags[node->index];
		for (const gltf::Primitive *primitive : node->mesh->primitives)
		{
			const bool isDynamicCaster = node->skin != nullptr || primitive->morphInfo.w > 0u || nodeIsAnimated;
			gltfModelRenderingData.hasDynamicShadowCasters |= isDynamicCaster;
			gltfModelRenderingData.hasStaticShadowCasters |= !isDynamicCaster;
		}
	}

	createMaterialBuffer(gltfModelRenderingData);
	auto tFileLoad = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tStart).count();
	LOGD("Finished loading scene from {}; took {} ms", gltfFilePath, tFileLoad);

	// The deferred path indexes one combined material buffer, so the offset has to be the start of this model's
	// block in allGltfMaterials. createMaterialBuffer appended this model's materials just above.
	gltfModelRenderingData.materialBufferOffset = to_u32_checked(allGltfMaterials.size() - gltfModelRenderingData.gltfModel.materials.size());

	gltfModelRenderingDataList.push_back(std::move(gltfModelRenderingData));
}

void MainApp::createObjInstance(const std::string &objFileName, glm::mat4 transform)
{
	const std::string objFilePath = defaultObjModelFilePath + objFileName;
	uint64_t objModelIndex = getObjModelIndex(objFilePath);
	ObjModelRenderingData &objModelRenderingData = objModelRenderingDataList[objModelIndex];

	ObjInstance instance;
	instance.transform = transform;
	instance.transformIT = glm::transpose(glm::inverse(transform));
	instance.objIndex = objModelIndex;
	instance.textureOffset = objModelRenderingData.txtOffset;

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO_KHR };
	bufferDeviceAddressInfo.buffer = objModelRenderingData.vertexBuffer->getHandle();
	instance.vertices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.indexBuffer->getHandle();
	instance.indices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.materialsBuffer->getHandle();
	instance.materials = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingData.materialsIndexBuffer->getHandle();
	instance.materialIndices = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	// Wuson instances are transform-animated and the cube model is used by the GPU particle system. Everything
	// else drawn from OBJ files is static and belongs in the cached point-light shadow layer.
	const bool dynamicShadowCaster = objFilePath.find("wuson.obj") != std::string::npos || objFilePath.find("cube.obj") != std::string::npos;
	objInstanceDynamicShadow.push_back(dynamicShadowCaster);
	objInstances.push_back(std::move(instance));
}

void MainApp::createGltfInstance(const std::string &gltfFileName, glm::mat4 transform)
{
	// We assume gltf models are in a folder that matches the names of the .gltf or .glb file
	std::size_t gltfModelFileNamePos = gltfFileName.find(".");
	std::string gltfModelFileName = gltfFileName.substr(0, gltfModelFileNamePos);
	const std::string gltfFilePath = defaultGltfModelFilePath + gltfModelFileName + "/" + gltfFileName;
	uint64_t gltfModelIndex = getGltfModelIndex(gltfFilePath);

	GltfInstance instance;
	instance.transform = transform;
	instance.modelIndex = gltfModelIndex;

	// Bring the asset's scene.json lights into the global scene, oriented by this instance's placement
	const GltfModelRenderingData &modelData = gltfModelRenderingDataList[gltfModelIndex];
	for (const NamedLight &modelLight : modelData.sceneLighting)
	{
		LightData light = modelLight.light;
		if (light.type == LightType::Point || light.type == LightType::Spot)
		{
			light.position = glm::vec3(transform * glm::vec4(light.position, 1.0f));
		}
		if (light.type == LightType::Spot)
		{
			const glm::vec3 direction = glm::mat3(transform) * light.direction;
			if (glm::dot(direction, direction) > 0.0f)
			{
				light.direction = glm::normalize(direction);
			}
		}
		sceneLights.push_back(light);
		sceneLightNames.push_back(modelLight.name);
	}

	gltfInstances.push_back(std::move(instance));
}

void MainApp::createIesProfiles()
{
	iesProfileAddresses.clear();
	iesProfileBuffer.reset();

	std::vector<std::string> profileFiles;
	std::error_code directoryError;
	for (std::filesystem::directory_iterator it(defaultIesProfileFilePath, directoryError), end; !directoryError && it != end; it.increment(directoryError))
	{
		const std::filesystem::directory_entry &entry = *it;
		std::error_code entryError;
		if (!entry.is_regular_file(entryError))
		{
			continue;
		}
		if (toLowerAscii(entry.path().extension().string()) == ".ies")
		{
			profileFiles.push_back(entry.path().string());
		}
	}
	if (directoryError)
	{
		LOGW("Failed to scan IES profile directory {}: {}", defaultIesProfileFilePath, directoryError.message());
		return;
	}
	std::sort(profileFiles.begin(), profileFiles.end());

	std::vector<std::string> profileNames;
	std::vector<float> profileData;
	profileData.reserve(profileFiles.size() * iesProfileSampleCount);
	for (const std::string &profileFile : profileFiles)
	{
		std::vector<float> lut;
		if (!loadIesProfile(profileFile, lut) || lut.size() != iesProfileSampleCount)
		{
			continue;
		}
		profileNames.push_back(toLowerAscii(std::filesystem::path(profileFile).filename().string()));
		profileData.insert(profileData.end(), lut.begin(), lut.end());
	}
	if (profileNames.empty())
	{
		LOGW("No IES profiles loaded from {}", defaultIesProfileFilePath);
		return;
	}

	iesProfileBuffer = Buffer::createHostVisible(
		*device,
		profileData.size() * sizeof(float),
		VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
	setDebugUtilsObjectName(device->getHandle(), iesProfileBuffer->getHandle(), "iesProfileBuffer");
	iesProfileBuffer->update(profileData.data(), profileData.size() * sizeof(float));

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = iesProfileBuffer->getHandle();
	const VkDeviceAddress baseAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	for (size_t i = 0u; i < profileNames.size(); ++i)
	{
		const VkDeviceAddress profileAddress = baseAddress + static_cast<VkDeviceAddress>(i * iesProfileSampleCount * sizeof(float));
		iesProfileAddresses.emplace(profileNames[i], static_cast<uint64_t>(profileAddress));
	}
	LOGI("Loaded {} IES profiles from {}", profileNames.size(), defaultIesProfileFilePath);
}

void MainApp::createSceneLights()
{
	LightData l1;
	l1.type = LightType::Directional;
	l1.intensity = 190.0f;
	l1.position = glm::vec3(-2.9f, 4.0f, 0.0f);
	l1.rotation = glm::vec2(75.0f, 40.0f);
	LightData l2;
	l2.position = glm::vec3(11.5f, 3.5f, 1.5f);
	l2.color = glm::vec3(1.0f, 0.2f, 0.0f);
	l2.rotation = glm::vec2(160.0f, 40.0f);
	// A second point light exercises the point-shadow array instead of the single-map path.
	LightData l3;
	l3.position = glm::vec3(-6.0f, 3.0f, 4.0f);
	l3.color = glm::vec3(0.2f, 0.5f, 1.0f);
	l3.intensity = 30.0f;
	// The manual default lights are disabled given that the scene.json lights are loaded from the bistro glTF models
	//sceneLights.emplace_back(std::move(l1)); sceneLightNames.emplace_back("DefaultSun");
	//sceneLights.emplace_back(std::move(l2)); sceneLightNames.emplace_back("OrangePointLight");
	//sceneLights.emplace_back(std::move(l3)); sceneLightNames.emplace_back("BluePointLight");

	// Point and spot lights each get consecutive shadow-map slots in their own array. Anything beyond the
	// supported array stays unshadowed instead of wrapping onto another light's maps.
	int32_t nextPointShadowSlot = 0;
	int32_t nextSpotShadowSlot = 0;
	for (LightData &light : sceneLights)
	{
		if (light.type == LightType::Point)
		{
			light.shadowInfo.x = nextPointShadowSlot < static_cast<int32_t>(maxPointShadowLights) ? nextPointShadowSlot : -1;
			++nextPointShadowSlot;
		}
		else if (light.type == LightType::Spot)
		{
			light.shadowInfo.x = nextSpotShadowSlot < static_cast<int32_t>(maxSpotShadowLights) ? nextSpotShadowSlot : -1;
			++nextSpotShadowSlot;
		}
		else
		{
			light.shadowInfo.x = -1;
		}
	}

	if (sceneLights.size() > maxLightCount)
	{
		LOGEANDABORT("Lights in the scene exceed the maxLightCount of {}", maxLightCount);
	}

	rasterizationPushConstants.lightCount = static_cast<int>(sceneLights.size());
	raytracingPushConstants.lightCount = static_cast<int>(sceneLights.size());
}

void MainApp::loadModels()
{
	const std::vector<std::string> objModelFiles{
		"plane.obj",
		"Medieval_building.obj",
		"wuson.obj",
		"cube.obj",
		"monkey_smooth.obj"
		//"lost_empire.obj",
	};

	const std::vector<std::string> gltfModelFiles{
		"bistro.gltf",
		"DamagedHelmet.gltf",
		"MosquitoInAmber.glb",
		"WaterBottle.glb",
		"SciFiHelmet.gltf",
		"CesiumMan.glb",
		"AnimatedMorphCube.gltf"
	};

	// Load obj files
	std::set<std::string> existingModels;
	for (const std::string &objModelFile : objModelFiles)
	{
		std::string filePath = defaultObjModelFilePath + objModelFile;
		std::ifstream file(filePath);
		if (!file.good())
		{
			LOGE("{} does not exist!", objModelFile);
			std::abort();
		}

		if (existingModels.count(objModelFile) != 0)
		{
			LOGW("Duplicate obj models can not be loaded!");
		}
		else
		{
			existingModels.insert(objModelFile);
			loadObjModel(filePath);
		}
	}

	// Load gltf files
	existingModels.clear();
	for (const std::string &gltfModelFile : gltfModelFiles)
	{
		// We assume gltf models are in a folder that matches the names of the .gltf or .glb file
		std::size_t gltfModelFileNamePos = gltfModelFile.find(".");
		std::string gltfModelFileName = gltfModelFile.substr(0, gltfModelFileNamePos);
		std::string filePath = defaultGltfModelFilePath + gltfModelFileName + "/" + gltfModelFile;
		std::ifstream file(filePath);
		if (!file.good())
		{
			LOGE("{} does not exist!", gltfModelFile);
			std::abort();
		}

		if (existingModels.count(gltfModelFile) != 0)
		{
			LOGW("Duplicate gltf models can not be loaded!");
		}
		else
		{
			existingModels.insert(gltfModelFile);
			loadGltfModel(filePath);
		}
	}

}

void MainApp::createSceneInstances()
{
	if (maxObjInstanceCount + maxGltfInstanceCount > device->getPhysicalDevice().getAccelerationStructureProperties().maxInstanceCount)
	{
		LOGEANDABORT("Max instance count is above the limit supported by the GPU");
	}

	// Specify obj instances
	// TODO: Raytracing crashes whenever the wuson object is not the third instance. Investigate why.
	// The sphere instance index is hardcoded in the animate.comp and in animateWusonInstances(), so when you add or remove an instance, that must be updated
	createObjInstance("Medieval_building.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 15, 0,0 }));
	createObjInstance("Medieval_building.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 5, 0,0 }));
	// All wuson instances are assumed to be one after another for the transformation matrix calculations
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 3)));
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 7)));
	createObjInstance("wuson.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 10)));
	//createObjInstance("plane.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(0, 0, 0)));
	//createObjInstance("monkey_smooth.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3(1, 0, 3)));
	//createObjInstance(lost_empire.obj", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 5,-10,0 }));

	// ALl particle instances are assumed to be grouped together
	computeParticlesPushConstants.startingIndex = static_cast<int>(objInstances.size());
	for (int i = 0; i < computeParticlesPushConstants.particleCount; ++i)
	{
		createObjInstance("cube.obj", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(0.2f, 0.2f, 0.2f)), glm::vec3(allParticleData[i].position.xyz)));
	}

	if (objInstances.size() > maxObjInstanceCount)
	{
		LOGEANDABORT("There are more obj instances than maxObjInstanceCount. You need to increase this value to support more obj instances");
	}

	// Specify gltf instances
	createGltfInstance("bistro.gltf", glm::mat4{ 1.0 });
	createGltfInstance("DamagedHelmet.gltf", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ -2, 3, 0 }));
	createGltfInstance("MosquitoInAmber.glb", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ -4, 3, 0 }));
	createGltfInstance("WaterBottle.glb", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(4.0)), glm::vec3{ -2, 2, 0 }));
	createGltfInstance("SciFiHelmet.gltf", glm::translate(glm::scale(glm::mat4{ 1.0 }, glm::vec3(2.0)), glm::vec3{ -2, 1, 0 }));
	createGltfInstance("CesiumMan.glb", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 0, 1, 8 }));
	createGltfInstance("AnimatedMorphCube.gltf", glm::translate(glm::mat4{ 1.0 }, glm::vec3{ 2.5f, 1.0f, 8.0f }));

	if (gltfInstances.size() > maxGltfInstanceCount)
	{
		LOGEANDABORT("There are more gltf instances than maxGltfInstanceCount. You need to increase this value to support more gltf instances");
	}
}

uint64_t MainApp::getObjModelIndex(const std::string &name)
{
	for (uint64_t i = 0; i < objModelRenderingDataList.size(); ++i)
	{
		if (objModelRenderingDataList[i].objFilePath.compare(name) == 0) return i;
	}

	LOGEANDABORT("Model {} not found", name);
}

uint64_t MainApp::getGltfModelIndex(const std::string &name)
{
	for (uint64_t i = 0; i < gltfModelRenderingDataList.size(); ++i)
	{
		if (gltfModelRenderingDataList[i].filePath.compare(name) == 0) return i;
	}

	LOGEANDABORT("Model {} not found", name);
}

void MainApp::initializeImGui()
{
	// Create descriptor pool for imgui
	std::vector<VkDescriptorPoolSize> poolSizes =
	{
		{ VK_DESCRIPTOR_TYPE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1000 },
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1000 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 1000 },
		{ VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1000 }
	};
	imguiPool = std::make_unique<DescriptorPool>(*device, poolSizes, 1000 * 11, VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT);

	// Setup Dear ImGui context
	IMGUI_CHECKVERSION();
	ImGui::CreateContext();
	ImGuiIO &io = ImGui::GetIO(); (void)io;
	//io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;     // Enable Keyboard Controls
	//io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;      // Enable Gamepad Controls
	ImGui::StyleColorsClassic();

	// Initialize imgui for glfw
	ImGui_ImplGlfw_InitForVulkan(platform.getWindow().getHandle(), true);

	// Initialize imgui for Vulkan
	ImGui_ImplVulkan_InitInfo initInfo = {};
	initInfo.ApiVersion = VK_API_VERSION_1_4;
	initInfo.Instance = m_instance->getHandle();
	initInfo.PhysicalDevice = device->getPhysicalDevice().getHandle();
	initInfo.Device = device->getHandle();
	initInfo.QueueFamily = m_graphicsQueue->getFamilyIndex();
	initInfo.Queue = m_graphicsQueue->getHandle();
	initInfo.PipelineCache = VK_NULL_HANDLE;
	initInfo.DescriptorPool = imguiPool->getHandle();
	initInfo.PipelineInfoMain.RenderPass = postProcessUiRenderPass.renderPass->getHandle();
	initInfo.PipelineInfoMain.Subpass = 0u;
	initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
	initInfo.MinImageCount = swapchain->getProperties().imageCount;
	initInfo.ImageCount = swapchain->getProperties().imageCount;
	initInfo.Allocator = device->getAllocationCallbacks(); // TODO pass VMA here; figure out if this solution works
	initInfo.CheckVkResultFn = checkVkResult;

	ImGui_ImplVulkan_LoadFunctions(VK_API_VERSION_1_4, loadFunction);
	ImGui_ImplVulkan_Init(&initInfo);
}

void MainApp::resetFrameSinceViewChange()
{
	raytracingPushConstants.frameSinceViewChange = -1;
	taaPushConstants.frameSinceViewChange = -1;
}

void MainApp::createImageResourcesForFrames()
{
	VkExtent3D extent{ swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1u };
	const VkFormat swapchainFormat = swapchain->getProperties().surfaceFormat.format;

	// Main scene color is an HDR rendering target: scene-referred linear float color, so lighting values
	// above 1 survive until the post-process resolve applies exposure and tone mapping. This is not HDR
	// display output; the swapchain remains SDR UNORM. The target is sampled by the resolve, written by
	// rasterization/deferred shading, and used as the storage image by the ray tracer.
	//
	// postProcessImage is the LDR, display-referred output of the post processing pass. It is copied to the
	// swapchain and, before the UI is composited, to the history image.
	//
	// historyImage holds a frame's resolved color, reprojected by the next frame's TAA resolve.
	//
	// velocityImage holds screen space motion vectors. The format has to be signed and floating point:
	// motion vectors are regularly negative, and an unorm target would clamp the negative half away.
	const VkImageUsageFlags gBufferUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

	struct RenderTarget
	{
		const char *name;
		VkFormat format;
		VkImageUsageFlags usage;
		std::unique_ptr<ImageView> *view;
		bool transitionToGeneral;
	};

	std::vector<VkImageMemoryBarrier2> initialBarriers;
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		const RenderTarget renderTargets[]
		{
			{ "outputImage", VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &outputImageViews[frame], true },
			{ "postProcessImage", swapchainFormat, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &postProcessImageViews[frame], true },
			{ "velocityImage", VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &velocityImageViews[frame], true },
			{ "positionImage", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &positionImageViews[frame], false },
			{ "normalImage", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &normalImageViews[frame], false },
			{ "uv0Image", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &uv0ImageViews[frame], false },
			{ "uv1Image", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &uv1ImageViews[frame], false },
			{ "color0Image", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &color0ImageViews[frame], false },
			{ "materialIndexImage", VK_FORMAT_R32G32B32A32_SFLOAT, gBufferUsage, &materialIndexImageViews[frame], false },
		};

		for (const RenderTarget &renderTarget : renderTargets)
		{
			std::unique_ptr<Image> image = std::make_unique<Image>(*device, renderTarget.format, extent, renderTarget.usage, VMA_MEMORY_USAGE_GPU_ONLY);
			*renderTarget.view = std::make_unique<ImageView>(std::move(image), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, renderTarget.format);

			setDebugUtilsObjectName(device->getHandle(), (*renderTarget.view)->getImage()->getHandle(), std::string(renderTarget.name) + " #" + std::to_string(frame));
			setDebugUtilsObjectName(device->getHandle(), (*renderTarget.view)->getHandle(), std::string(renderTarget.name) + "View #" + std::to_string(frame));

			if (renderTarget.transitionToGeneral)
			{
				initialBarriers.push_back(imageMemoryBarrier(
					(*renderTarget.view)->getImage()->getHandle(),
					colorSubresourceRange(),
					VK_IMAGE_LAYOUT_UNDEFINED,
					VK_IMAGE_LAYOUT_GENERAL,
					VK_PIPELINE_STAGE_2_NONE, // No synchronization required on initial setup
					VK_ACCESS_2_NONE,
					VK_PIPELINE_STAGE_2_NONE,
					VK_ACCESS_2_NONE));
			}
		}
	}

	// TAA history is a separate ring: frame N reads the image frame N-1 wrote, so it needs one slot
	// more than the command-buffer ring.
	for (uint32_t historyIndex = 0u; historyIndex < taaFrameCount; ++historyIndex)
	{
		std::unique_ptr<Image> image = std::make_unique<Image>(*device, swapchainFormat, extent, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_GPU_ONLY);
		historyImageViews[historyIndex] = std::make_unique<ImageView>(std::move(image), VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, swapchainFormat);
		setDebugUtilsObjectName(device->getHandle(), historyImageViews[historyIndex]->getImage()->getHandle(), "historyImage #" + std::to_string(historyIndex));
		setDebugUtilsObjectName(device->getHandle(), historyImageViews[historyIndex]->getHandle(), "historyImageView #" + std::to_string(historyIndex));

		initialBarriers.push_back(imageMemoryBarrier(
			historyImageViews[historyIndex]->getImage()->getHandle(),
			colorSubresourceRange(),
			VK_IMAGE_LAYOUT_UNDEFINED,
			VK_IMAGE_LAYOUT_GENERAL,
			VK_PIPELINE_STAGE_2_NONE,
			VK_ACCESS_2_NONE,
			VK_PIPELINE_STAGE_2_NONE,
			VK_ACCESS_2_NONE));
	}

	CommandBuffer commandBuffer{ *frameData.commandPools[0], VK_COMMAND_BUFFER_LEVEL_PRIMARY };
	commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
	commandBuffer.imageBarriers(initialBarriers);
	commandBuffer.end();
	// TODO evaluate whether we can reduce the number of queue waits and have just one at the end of the setup phase
	commandBuffer.submitAndWait(*m_graphicsQueue);
}

// Convert an OBJ model into the ray tracing geometry used to build the BLAS
BlasInput MainApp::objectToVkGeometryKHR(size_t objModelIndex)
{
	VkBufferDeviceAddressInfo bufferDeviceAddressInfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = objModelRenderingDataList[objModelIndex].vertexBuffer->getHandle();
	// We can take advantage of the fact that position is the first member of Vertex
	VkDeviceAddress vertexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	bufferDeviceAddressInfo.buffer = objModelRenderingDataList[objModelIndex].indexBuffer->getHandle();
	VkDeviceAddress indexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	uint32_t maxPrimitiveCount = objModelRenderingDataList[objModelIndex].indicesCount / 3;

	// Describe buffer as array of VertexObj.
	// VertexObj starts with a tightly packed vec3 position, so the geometry is described as R32G32B32_SFLOAT with the full vertex stride;
	// VK_FORMAT_R32G32B32A32_SFLOAT is not supported for acceleration structure vertex buffers on all vendors
	VkAccelerationStructureGeometryTrianglesDataKHR triangles{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
	triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;  // vec3 vertex position data.
	triangles.vertexData.deviceAddress = vertexAddress;
	triangles.vertexStride = sizeof(VertexObj);
	// Describe index data (32-bit unsigned int)
	triangles.indexType = VK_INDEX_TYPE_UINT32;
	triangles.indexData.deviceAddress = indexAddress;
	// Indicate identity transform by setting transformData to null device pointer.
	//triangles.transformData = {};
	triangles.maxVertex = objModelRenderingDataList[objModelIndex].verticesCount;

	// Identify the above data as containing opaque triangles.
	VkAccelerationStructureGeometryKHR asGeometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
	asGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	asGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
	asGeometry.geometry.triangles = triangles;

	// The entire array will be used to build the BLAS.
	VkAccelerationStructureBuildRangeInfoKHR offset;
	offset.firstVertex = 0;
	offset.primitiveCount = maxPrimitiveCount;
	offset.primitiveOffset = 0;
	offset.transformOffset = 0;

	// Our blas is made from only one geometry, but could be made of many geometries
	BlasInput blasInput;
	blasInput.asGeometry.emplace_back(asGeometry);
	blasInput.asBuildRangeInfo.emplace_back(offset);

	return blasInput;
}

BlasInput MainApp::gltfNodeToVkGeometryKHR(uint32_t gltfModelIndex, vulkr::gltf::Node *node, VkDeviceAddress vertexAddress, uint32_t frameIndex)
{
	GltfModelRenderingData &modelData = gltfModelRenderingDataList[gltfModelIndex];

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	VkDeviceAddress indexAddress{ 0 };
	if (modelData.gltfModel.indexBuffer)
	{
		bufferDeviceAddressInfo.buffer = modelData.gltfModel.indexBuffer->getHandle();
		indexAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	}

	BlasInput blasInput;
	blasInput.asGeometry.reserve(node->mesh->primitives.size());
	blasInput.asBuildRangeInfo.reserve(node->mesh->primitives.size());

	for (vulkr::gltf::Primitive *primitive : node->mesh->primitives)
	{
		const uint32_t primitiveCount = primitive->hasIndices ? primitive->indexCount / 3u : primitive->vertexCount / 3u;
		if (primitiveCount == 0u)
		{
			continue;
		}

		VkAccelerationStructureGeometryTrianglesDataKHR triangles{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR };
		triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; // SceneAsset::Vertex starts with a vec3 position
		triangles.vertexData.deviceAddress = vertexAddress;
		triangles.vertexStride = sizeof(vulkr::gltf::SceneAsset::Vertex);
		triangles.maxVertex = modelData.gltfModel.vertexCount;
		if (primitive->hasIndices)
		{
			triangles.indexType = VK_INDEX_TYPE_UINT32;
			triangles.indexData.deviceAddress = indexAddress;
		}
		else
		{
			triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
		}

		VkAccelerationStructureGeometryKHR asGeometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
		asGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
		// Alpha-masked primitives must invoke the any-hit shader; everything else stays opaque
		asGeometry.flags = primitive->material.alphaMode == vulkr::gltf::Material::ALPHAMODE_MASK ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
		asGeometry.geometry.triangles = triangles;

		VkAccelerationStructureBuildRangeInfoKHR offset{};
		offset.primitiveCount = primitiveCount;
		offset.primitiveOffset = primitive->hasIndices ? primitive->firstIndex * static_cast<uint32_t>(sizeof(uint32_t)) : 0u;
		offset.firstVertex = primitive->hasIndices ? 0u : primitive->firstVertex;
		offset.transformOffset = 0u;

		GltfRtPrimitive primitiveData{};
		primitiveData.vertices = vertexAddress;
		primitiveData.indices = indexAddress;
		primitiveData.materialIndex = static_cast<int32_t>(modelData.materialBufferOffset + primitive->material.index);
		primitiveData.firstIndex = static_cast<int32_t>(primitive->firstIndex);
		primitiveData.firstVertex = static_cast<int32_t>(primitive->firstVertex);
		primitiveData.indexed = primitive->hasIndices ? 1 : 0;
		const vulkr::gltf::Texture *baseColorTexture = primitive->material.pbrWorkflows.specularGlossiness
			? primitive->material.extension.diffuseTexture
			: primitive->material.baseColorTexture;
		primitiveData.baseColorTextureSet = baseColorTexture ? static_cast<int32_t>(primitive->material.texCoordSets.baseColor) : -1;
		primitiveData.doubleSided = primitive->material.doubleSided ? 1 : 0;
		m_gltfPrimitiveData[frameIndex].emplace_back(primitiveData);

		blasInput.asGeometry.emplace_back(asGeometry);
		blasInput.asBuildRangeInfo.emplace_back(offset);
	}

	return blasInput;
}

bool MainApp::gltfNodeNeedsDeformation(const vulkr::gltf::Node *node) const
{
	if (node->skin != nullptr)
	{
		return true;
	}

	if (node->mesh != nullptr)
	{
		for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
		{
			if (primitive->morphInfo.w > 0u)
			{
				return true;
			}
		}
	}

	return false;
}

void MainApp::updateGltfRtDeformation()
{
	for (GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
	{
		vulkr::gltf::SceneAsset &model = gltfModelRenderingDataList[dynamicMesh.modelIndex].gltfModel;
		vulkr::gltf::Node *node = dynamicMesh.node;
		vulkr::gltf::Mesh *mesh = node->mesh;

		std::vector<vulkr::gltf::SceneAsset::Vertex> &deformed = dynamicMesh.deformedVertices;
		std::copy(model.cpuVertices.begin(), model.cpuVertices.end(), deformed.begin());

		// Morph targets first, matching the raster vertex shader
		for (const vulkr::gltf::Primitive *primitive : mesh->primitives)
		{
			const uint32_t targetCount = primitive->morphInfo.w;
			if (targetCount == 0u)
			{
				continue;
			}

			const uint32_t targetBase = primitive->morphInfo.x;
			const uint32_t targetStride = primitive->morphInfo.y;
			const uint32_t firstVertex = primitive->morphInfo.z;

			for (uint32_t vertexIndex = 0; vertexIndex < primitive->vertexCount; ++vertexIndex)
			{
				vulkr::gltf::SceneAsset::Vertex &vertex = deformed[firstVertex + vertexIndex];
				for (uint32_t target = 0; target < targetCount; ++target)
				{
					const float weight = mesh->uniformBlock.morphWeights[target >> 2u][target & 3u];
					if (weight == 0.0f)
					{
						continue;
					}

					const vulkr::gltf::MorphTargetVertex &targetVertex = model.cpuMorphTargets[targetBase + target * targetStride + vertexIndex];
					vertex.pos += glm::vec3(targetVertex.position) * weight;
					vertex.normal += glm::vec3(targetVertex.normal) * weight;
				}
			}
		}

		// Then skinning. The mesh's joint matrices already map into node-local space, so the TLAS
		// instance transform still applies the node's world transform.
		const uint32_t jointCount = std::min<uint32_t>(mesh->uniformBlock.jointcount, MAX_NUM_JOINTS);
		if (node->skin != nullptr && jointCount > 0u)
		{
			std::array<glm::mat3, MAX_NUM_JOINTS> jointNormalMatrices;
			for (uint32_t joint = 0; joint < jointCount; ++joint)
			{
				jointNormalMatrices[joint] = glm::transpose(glm::inverse(glm::mat3(mesh->uniformBlock.jointMatrix[joint])));
			}

			for (const vulkr::gltf::Primitive *primitive : mesh->primitives)
			{
				for (uint32_t vertexIndex = 0; vertexIndex < primitive->vertexCount; ++vertexIndex)
				{
					vulkr::gltf::SceneAsset::Vertex &vertex = deformed[primitive->firstVertex + vertexIndex];
					glm::mat4 skinMatrix(0.0f);
					glm::mat3 skinNormalMatrix(0.0f);
					for (uint32_t influence = 0; influence < 4u; ++influence)
					{
						const uint32_t joint = vertex.joint0[influence];
						const float weight = vertex.weight0[influence];
						if (weight == 0.0f || joint >= jointCount)
						{
							continue;
						}

						skinMatrix += mesh->uniformBlock.jointMatrix[joint] * weight;
						skinNormalMatrix += jointNormalMatrices[joint] * weight;
					}

					vertex.pos = glm::vec3(skinMatrix * glm::vec4(vertex.pos, 1.0f));
					vertex.normal = skinNormalMatrix * vertex.normal;
				}
			}
		}

		dynamicMesh.vertexBuffers[currentFrame]->update(reinterpret_cast<const uint8_t *>(deformed.data()), deformed.size() * sizeof(vulkr::gltf::SceneAsset::Vertex));
	}
}

void MainApp::recordGltfBlasRefits(CommandBuffer &commandBuffer)
{
	if (m_gltfDynamicMeshes.empty() || m_gltfDynamicScratchBuffers[currentFrame] == nullptr)
	{
		return;
	}

	// The deformed vertices were written from the host above; make them visible to the build
	commandBuffer.memoryBarrier(
		VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

	VkBufferDeviceAddressInfo scratchAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	scratchAddressInfo.buffer = m_gltfDynamicScratchBuffers[currentFrame]->getHandle();
	const VkDeviceAddress scratchAddress = vkGetBufferDeviceAddress(device->getHandle(), &scratchAddressInfo);

	for (size_t dynamicIndex = 0; dynamicIndex < m_gltfDynamicMeshes.size(); ++dynamicIndex)
	{
		GltfDynamicMesh &dynamicMesh = m_gltfDynamicMeshes[dynamicIndex];
		BlasEntry &blas = m_blas[dynamicMesh.blasIndices[currentFrame]];

		VkAccelerationStructureBuildGeometryInfoKHR buildInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
		buildInfo.flags = blas.flags;
		buildInfo.geometryCount = to_u32_checked(blas.input.asGeometry.size());
		buildInfo.pGeometries = blas.input.asGeometry.data();
		buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
		buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		buildInfo.srcAccelerationStructure = blas.accelerationStructure->accelerationStuctureKHR;
		buildInfo.dstAccelerationStructure = blas.accelerationStructure->accelerationStuctureKHR;
		buildInfo.scratchData.deviceAddress = scratchAddress;

		vkCmdBuildAccelerationStructuresKHR(commandBuffer.getHandle(), 1u, &buildInfo, dynamicMesh.buildRangeOffsets[currentFrame].data());

		// All refits reuse one scratch buffer; the last one also has to be visible to the TLAS build
		const bool isLast = dynamicIndex + 1u == m_gltfDynamicMeshes.size();
		commandBuffer.memoryBarrier(
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			isLast ? VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR : VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
	}
}

std::unique_ptr<AccelerationStructure> MainApp::createAccelerationStructure(VkAccelerationStructureCreateInfoKHR &accelerationStructureInfo)
{
	VkBufferCreateInfo bufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferInfo.size = accelerationStructureInfo.size;
	bufferInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<AccelerationStructure> newAccelerationStructure = std::make_unique<AccelerationStructure>(*device);
	newAccelerationStructure->buffer = std::make_unique<Buffer>(*device, bufferInfo, memoryInfo); // Allocating the buffer to hold the acceleration structure
	accelerationStructureInfo.buffer = newAccelerationStructure->buffer->getHandle();

	// Create the acceleration structure
	vkCreateAccelerationStructureKHR(device->getHandle(), &accelerationStructureInfo, nullptr, &newAccelerationStructure->accelerationStuctureKHR);

	return std::move(newAccelerationStructure);
}


void MainApp::buildBlas()
{
	// TODO: enable compaction
	VkBuildAccelerationStructureFlagsKHR buildAccelerationStructureFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR/* | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR */;

	std::vector<BlasInput> blasInputs;
	blasInputs.reserve(objModelRenderingDataList.size());
	for (uint32_t i = 0; i < objModelRenderingDataList.size(); ++i)
	{
		BlasInput blasInput = objectToVkGeometryKHR(i);
		blasInputs.emplace_back(blasInput); // We could add more geometry in each BLAS, but we add only one for now
	}

	// One BLAS per static glTF node mesh, plus one BLAS per frame for deformed meshes. The geometries follow the
	// node's primitive order so that the closest-hit shader can resolve gl_GeometryIndexEXT through
	// m_gltfPrimitiveData.
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		m_gltfBlasEntries[frame].clear();
		m_gltfPrimitiveData[frame].clear();
		m_gltfDynamicScratchBuffers[frame].reset();
	}
	m_gltfDynamicMeshes.clear();

	for (uint32_t modelIndex = 0; modelIndex < gltfModelRenderingDataList.size(); ++modelIndex)
	{
		vulkr::gltf::SceneAsset &model = gltfModelRenderingDataList[modelIndex].gltfModel;

		VkBufferDeviceAddressInfo baseVertexAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
		baseVertexAddressInfo.buffer = model.vertexBuffer->getHandle();
		const VkDeviceAddress baseVertexAddress = vkGetBufferDeviceAddress(device->getHandle(), &baseVertexAddressInfo);

		std::vector<vulkr::gltf::Node *> pendingNodes(model.nodes.rbegin(), model.nodes.rend());
		while (!pendingNodes.empty())
		{
			vulkr::gltf::Node *node = pendingNodes.back();
			pendingNodes.pop_back();
			for (auto it = node->children.rbegin(); it != node->children.rend(); ++it)
			{
				pendingNodes.push_back(*it);
			}

			if (node->mesh == nullptr || node->mesh->primitives.empty())
			{
				continue;
			}

			bool hasGeometry = false;
			for (const vulkr::gltf::Primitive *primitive : node->mesh->primitives)
			{
				if ((primitive->hasIndices ? primitive->indexCount : primitive->vertexCount) >= 3u)
				{
					hasGeometry = true;
					break;
				}
			}
			if (!hasGeometry)
			{
				continue;
			}

			const bool needsDeformation = gltfNodeNeedsDeformation(node);

			GltfDynamicMesh dynamicMesh{};
			if (needsDeformation)
			{
				if (model.cpuVertices.empty())
				{
					LOGEANDABORT("glTF model {} needs CPU vertex data for ray traced deformation, but none was retained", gltfModelRenderingDataList[modelIndex].filePath);
				}

				const VkDeviceSize dynamicVertexBufferSize = model.vertexCount * sizeof(vulkr::gltf::SceneAsset::Vertex);
				dynamicMesh.modelIndex = modelIndex;
				dynamicMesh.node = node;
				dynamicMesh.deformedVertices = model.cpuVertices;

				for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
				{
					dynamicMesh.vertexBuffers[frame] = Buffer::createHostVisible(
						*device,
						dynamicVertexBufferSize,
						VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
					dynamicMesh.vertexBuffers[frame]->update(reinterpret_cast<const uint8_t *>(model.cpuVertices.data()), static_cast<size_t>(dynamicVertexBufferSize));

					VkBufferDeviceAddressInfo dynamicVertexAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
					dynamicVertexAddressInfo.buffer = dynamicMesh.vertexBuffers[frame]->getHandle();
					dynamicMesh.vertexAddresses[frame] = vkGetBufferDeviceAddress(device->getHandle(), &dynamicVertexAddressInfo);
				}
			}

			bool emptyGeometry = false;
			BlasInput staticBlasInput;
			const uint32_t staticBlasIndex = to_u32_checked(blasInputs.size());

			for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
			{
				const VkDeviceAddress nodeVertexAddress = needsDeformation ? dynamicMesh.vertexAddresses[frame] : baseVertexAddress;
				const uint32_t primitiveBase = to_u32_checked(m_gltfPrimitiveData[frame].size());

				BlasInput blasInput = gltfNodeToVkGeometryKHR(modelIndex, node, nodeVertexAddress, frame);
				if (blasInput.asGeometry.empty())
				{
					emptyGeometry = true;
					break;
				}

				const uint32_t blasIndex = needsDeformation ? to_u32_checked(blasInputs.size()) : staticBlasIndex;
				if (needsDeformation)
				{
					dynamicMesh.blasIndices[frame] = blasIndex;
					blasInputs.emplace_back(std::move(blasInput));
				}
				else if (frame == 0u)
				{
					staticBlasInput = std::move(blasInput);
				}

				GltfBlasEntry entry{};
				entry.modelIndex = modelIndex;
				entry.blasIndex = blasIndex;
				entry.primitiveBase = primitiveBase;
				entry.node = node;
				m_gltfBlasEntries[frame].emplace_back(entry);
			}

			if (emptyGeometry)
			{
				continue;
			}

			if (needsDeformation)
			{
				m_gltfDynamicMeshes.emplace_back(std::move(dynamicMesh));
			}
			else
			{
				blasInputs.emplace_back(std::move(staticBlasInput));
			}
		}
	}


	m_blas = std::vector<BlasEntry>(blasInputs.begin(), blasInputs.end());
	uint32_t blasCount = to_u32_checked(m_blas.size());

	// Only deformed BLASes may be refitted every frame
	std::vector<VkBuildAccelerationStructureFlagsKHR> blasBuildFlags(blasCount, buildAccelerationStructureFlags);
	for (GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
	{
		for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
		{
			const uint32_t blasIndex = dynamicMesh.blasIndices[frame];
			blasBuildFlags[blasIndex] |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

			BlasEntry &blas = m_blas[blasIndex];
			auto &offsets = dynamicMesh.buildRangeOffsets[frame];
			offsets.resize(blas.input.asBuildRangeInfo.size());
			for (size_t i = 0; i < blas.input.asBuildRangeInfo.size(); ++i)
			{
				offsets[i] = &blas.input.asBuildRangeInfo[i];
			}
		}
	}

	// Preparing the build information array for the acceleration build command.
	// This is mostly just a fancy pointer to the user-passed arrays of VkAccelerationStructureGeometryKHR.
	// dstAccelerationStructure will be filled later once we allocated the acceleration structures.
	std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos(blasCount);
	for (uint32_t idx = 0; idx < blasCount; idx++)
	{
		buildInfos[idx].sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
		buildInfos[idx].flags = blasBuildFlags[idx];
		buildInfos[idx].geometryCount = (uint32_t)m_blas[idx].input.asGeometry.size();
		buildInfos[idx].pGeometries = m_blas[idx].input.asGeometry.data();
		buildInfos[idx].mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		buildInfos[idx].type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		buildInfos[idx].srcAccelerationStructure = VK_NULL_HANDLE;
	}

	// Finding sizes to create acceleration structures and scratch
	// Keep the largest scratch buffer size, to use only one scratch for all build
	VkDeviceSize              maxScratch{ 0ull };          // Largest scratch buffer for our BLAS

	for (size_t idx = 0; idx < blasCount; idx++)
	{
		// Query both the size of the finished acceleration structure and the  amount of scratch memory
		// needed (both written to sizeInfo). The `vkGetAccelerationStructureBuildSizesKHR` function
		// computes the worst case memory requirements based on the user-reported max number of
		// primitives. Later, compaction can fix this potential inefficiency.
		std::vector<uint32_t> maxPrimCount(m_blas[idx].input.asBuildRangeInfo.size());
		for (auto tt = 0; tt < m_blas[idx].input.asBuildRangeInfo.size(); tt++)
			maxPrimCount[tt] = m_blas[idx].input.asBuildRangeInfo[tt].primitiveCount;  // Number of primitives/triangles
		VkAccelerationStructureBuildSizesInfoKHR sizeInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
		vkGetAccelerationStructureBuildSizesKHR(device->getHandle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfos[idx],
			maxPrimCount.data(), &sizeInfo);

		// Create acceleration structure object. Not yet bound to memory.
		VkAccelerationStructureCreateInfoKHR createInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
		createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		createInfo.size = sizeInfo.accelerationStructureSize;  // Will be used to allocate memory.

		// Actual allocation of buffer and acceleration structure. Note: This relies on createInfo.offset == 0
		// and fills in createInfo.buffer with the buffer allocated to store the BLAS. The underlying
		// vkCreateAccelerationStructureKHR call then consumes the buffer value.
		m_blas[idx].accelerationStructure = createAccelerationStructure(createInfo);

		setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->accelerationStuctureKHR, std::string("BLAS Acceleration Structure #" + std::to_string(idx)));
		setDebugUtilsObjectName(device->getHandle(), m_blas[idx].accelerationStructure->buffer->getHandle(), std::string("BLAS Acceleration Structure Buffer #" + std::to_string(idx)));
		buildInfos[idx].dstAccelerationStructure = m_blas[idx].accelerationStructure->accelerationStuctureKHR;  // Setting the where the build lands

		// Keeping info
		m_blas[idx].flags = blasBuildFlags[idx];
		m_blas[idx].buildScratchSize = sizeInfo.buildScratchSize;
		maxScratch = std::max(maxScratch, sizeInfo.buildScratchSize);
	}

	// Persistent scratch for the per-frame refits of deformed glTF BLASes
	std::array<VkDeviceSize, maxFramesInFlight> dynamicScratchSizes{};
	for (const GltfDynamicMesh &dynamicMesh : m_gltfDynamicMeshes)
	{
		for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
		{
			dynamicScratchSizes[frame] = std::max(dynamicScratchSizes[frame], m_blas[dynamicMesh.blasIndices[frame]].buildScratchSize);
		}
	}

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		if (dynamicScratchSizes[frame] == 0ull)
		{
			continue;
		}

		VkBufferCreateInfo dynamicScratchInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		dynamicScratchInfo.size = dynamicScratchSizes[frame];
		dynamicScratchInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		dynamicScratchInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo dynamicScratchMemoryInfo{};
		dynamicScratchMemoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

		m_gltfDynamicScratchBuffers[frame] = std::make_unique<Buffer>(*device, dynamicScratchInfo, dynamicScratchMemoryInfo,
			device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);
		setDebugUtilsObjectName(device->getHandle(), m_gltfDynamicScratchBuffers[frame]->getHandle(), "glTF Dynamic BLAS Scratch #" + std::to_string(frame));
	}

	// Allocate the scratch buffers holding the temporary data of the
	// acceleration structure builder
	VkBufferCreateInfo bufferCreateInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bufferCreateInfo.size = maxScratch;
	bufferCreateInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo memoryInfo{};
	memoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

	std::unique_ptr<Buffer> scratchBuffer = std::make_unique<Buffer>(*device, bufferCreateInfo, memoryInfo, device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = scratchBuffer->getHandle();
	VkDeviceAddress scratchAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

	// Allocate a command pool for queue of given queue index.
	// To avoid timeout, record and submit one command buffer per AS build.
	CommandPool asCommandPool(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);
	std::vector<std::shared_ptr<CommandBuffer>> allCmdBufs;
	allCmdBufs.reserve(blasCount);

	// Building the acceleration structures
	for (uint32_t idx = 0; idx < blasCount; idx++)
	{
		BlasEntry &blas = m_blas[idx];
		std::shared_ptr<CommandBuffer> cmdBuf = std::make_shared<CommandBuffer>(asCommandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		allCmdBufs.push_back(cmdBuf);
		cmdBuf->begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);

		// All build are using the same scratch buffer
		buildInfos[idx].scratchData.deviceAddress = scratchAddress;

		// Convert user vector of offsets to vector of pointer-to-offset. This defines which (sub)section of the vertex/index arrays will be built into the BLAS.
		std::vector<const VkAccelerationStructureBuildRangeInfoKHR *> pBuildOffset(blas.input.asBuildRangeInfo.size());
		for (size_t infoIdx = 0; infoIdx < blas.input.asBuildRangeInfo.size(); infoIdx++)
			pBuildOffset[infoIdx] = &blas.input.asBuildRangeInfo[infoIdx];

		// Deformed glTF vertices were written from the host before this submission
		if ((blas.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0)
		{
			cmdBuf->memoryBarrier(
				VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
				VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		}

		// Building the AS
		vkCmdBuildAccelerationStructuresKHR(cmdBuf->getHandle(), 1, &buildInfos[idx], pBuildOffset.data());

		// Since the scratch buffer is reused across builds, we need a barrier to ensure one build is finished before starting the next one.
		// The next build writes to the scratch buffer, so the destination access is a write, not a read
		cmdBuf->memoryBarrier(
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
	}

	// Submit and wait
	std::vector<VkCommandBufferSubmitInfo> commandBufferSubmitInfos;
	commandBufferSubmitInfos.reserve(allCmdBufs.size());
	for (const auto &commandBuffer : allCmdBufs)
	{
		commandBuffer->end();
		commandBufferSubmitInfos.push_back(commandBufferSubmitInfo(commandBuffer->getHandle()));
	}

	VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	submitInfo.pNext = nullptr;
	submitInfo.commandBufferInfoCount = to_u32(commandBufferSubmitInfos.size());
	submitInfo.pCommandBufferInfos = commandBufferSubmitInfos.data();

	m_graphicsQueue->submit(submitInfo);
	m_graphicsQueue->waitIdle();
	allCmdBufs.clear();

}

void MainApp::buildTlas()
{
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		if (m_tlases[frame] != nullptr)
		{
			LOGEANDABORT("Cannot call buildTlas twice; use updateTlasInstances and recordTlasBuild");
		}
		m_tlases[frame] = std::make_unique<Tlas>();
		m_accelerationStructureInstances[frame].clear();
		m_rtInstances[frame].clear();
	}

	m_tlasInstanceSources.clear();
	m_buildAccelerationStructureFlags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

	// One template per TLAS instance; the BLAS index and primitive base differ per frame for deformed meshes
	struct TlasInstanceTemplate
	{
		glm::mat4 transform;
		std::array<uint32_t, maxFramesInFlight> blasIndices;
		std::array<int32_t, maxFramesInFlight> dataIndices;
		int32_t kind;
		TlasInstanceSource source;
	};

	std::vector<TlasInstanceTemplate> templates;
	templates.reserve(objInstances.size() + gltfInstances.size() * m_gltfBlasEntries[0].size());

	for (size_t i = 0; i < objInstances.size(); ++i)
	{
		TlasInstanceTemplate instance{};
		instance.transform = objInstances[i].transform;
		instance.blasIndices.fill(to_u32(objInstances[i].objIndex));
		instance.dataIndices.fill(static_cast<int32_t>(i));
		instance.kind = 0;
		instance.source.isGltf = false;
		instance.source.instanceIndex = to_u32(i);
		instance.source.node = nullptr;
		templates.emplace_back(instance);
	}

	for (size_t instanceIndex = 0; instanceIndex < gltfInstances.size(); ++instanceIndex)
	{
		const uint64_t modelIndex = gltfInstances[instanceIndex].modelIndex;

		std::array<std::vector<const GltfBlasEntry *>, maxFramesInFlight> modelEntries;
		for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
		{
			for (const GltfBlasEntry &entry : m_gltfBlasEntries[frame])
			{
				if (entry.modelIndex == modelIndex)
				{
					modelEntries[frame].push_back(&entry);
				}
			}
		}

		if (modelEntries[0].empty())
		{
			continue;
		}

		for (size_t entryIndex = 0; entryIndex < modelEntries[0].size(); ++entryIndex)
		{
			vulkr::gltf::Node *node = modelEntries[0][entryIndex]->node;

			TlasInstanceTemplate instance{};
			instance.transform = gltfInstances[instanceIndex].transform * node->mesh->uniformBlock.matrix;
			instance.kind = 1;
			instance.source.isGltf = true;
			instance.source.instanceIndex = to_u32(instanceIndex);
			instance.source.node = node;

			for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
			{
				if (entryIndex >= modelEntries[frame].size())
				{
					LOGEANDABORT("glTF BLAS entry count differs between frames; cannot build per-frame TLAS");
				}
				instance.blasIndices[frame] = modelEntries[frame][entryIndex]->blasIndex;
				instance.dataIndices[frame] = static_cast<int32_t>(modelEntries[frame][entryIndex]->primitiveBase);
			}

			templates.emplace_back(instance);
		}
	}

	const uint32_t instancesCount = to_u32_checked(templates.size());
	m_tlasInstanceSources.reserve(instancesCount);

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		m_accelerationStructureInstances[frame].reserve(instancesCount);
		m_rtInstances[frame].reserve(instancesCount);

		for (uint32_t instanceIndex = 0u; instanceIndex < instancesCount; ++instanceIndex)
		{
			const TlasInstanceTemplate &source = templates[instanceIndex];

			VkAccelerationStructureInstanceKHR accelerationStructureInstance{};
			accelerationStructureInstance.transform = toTransformMatrixKHR(source.transform);
			accelerationStructureInstance.instanceCustomIndex = instanceIndex; // gl_InstanceCustomIndexEXT
			accelerationStructureInstance.mask = 0xFF;
			accelerationStructureInstance.instanceShaderBindingTableRecordOffset = 0; // We will use the same hit group for all objects
			accelerationStructureInstance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
			accelerationStructureInstance.accelerationStructureReference = getBlasDeviceAddress(source.blasIndices[frame]);

			m_accelerationStructureInstances[frame].emplace_back(accelerationStructureInstance);
			m_rtInstances[frame].emplace_back(RtInstance{ source.dataIndices[frame], source.kind });

			if (frame == 0u)
			{
				m_tlasInstanceSources.emplace_back(source.source);
			}
		}
	}

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	CommandPool asCommandPool(*device, m_graphicsQueue->getFamilyIndex(), VK_COMMAND_POOL_CREATE_TRANSIENT_BIT);

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		m_tlases[frame]->flags = m_buildAccelerationStructureFlags;

		// The instance buffer is persistently mapped: every RT frame rewrites only the transforms in place
		const VkDeviceSize instanceDescsSizeInBytes{ m_accelerationStructureInstances[frame].size() * sizeof(VkAccelerationStructureInstanceKHR) };
		m_instBuffers[frame] = Buffer::createHostVisible(
			*device,
			instanceDescsSizeInBytes,
			VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
			16u); // Alignment expected by the validation layer when geometry.instances.arrayOfPointers is VK_FALSE
		m_instBuffers[frame]->update(m_accelerationStructureInstances[frame].data(), instanceDescsSizeInBytes);
		setDebugUtilsObjectName(device->getHandle(), m_instBuffers[frame]->getHandle(), "Instance Buffer #" + std::to_string(frame));

		bufferDeviceAddressInfo.buffer = m_instBuffers[frame]->getHandle();
		m_tlasInstanceAddresses[frame] = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

		VkAccelerationStructureGeometryKHR topASGeometry = tlasInstanceGeometry(m_tlasInstanceAddresses[frame]);
		VkAccelerationStructureBuildGeometryInfoKHR buildInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
		buildInfo.flags = m_buildAccelerationStructureFlags;
		buildInfo.geometryCount = 1u;
		buildInfo.pGeometries = &topASGeometry;
		buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;

		VkAccelerationStructureBuildSizesInfoKHR sizeInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
		vkGetAccelerationStructureBuildSizesKHR(device->getHandle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &instancesCount, &sizeInfo);

		VkAccelerationStructureCreateInfoKHR accelerationStructureCreateInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
		accelerationStructureCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
		accelerationStructureCreateInfo.size = sizeInfo.accelerationStructureSize;
		m_tlases[frame]->accelerationStructure = createAccelerationStructure(accelerationStructureCreateInfo);
		setDebugUtilsObjectName(device->getHandle(), m_tlases[frame]->accelerationStructure->accelerationStuctureKHR, "TLAS #" + std::to_string(frame));

		// One scratch allocation is reused by every update; the instance count is fixed after setup
		VkBufferCreateInfo scratchBufferInfo{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		scratchBufferInfo.size = sizeInfo.buildScratchSize;
		scratchBufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		scratchBufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VmaAllocationCreateInfo scratchMemoryInfo{};
		scratchMemoryInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;

		m_tlasScratchBuffers[frame] = std::make_unique<Buffer>(
			*device,
			scratchBufferInfo,
			scratchMemoryInfo,
			device->getPhysicalDevice().getAccelerationStructureProperties().minAccelerationStructureScratchOffsetAlignment);
		setDebugUtilsObjectName(device->getHandle(), m_tlasScratchBuffers[frame]->getHandle(), "TLAS Scratch #" + std::to_string(frame));

		bufferDeviceAddressInfo.buffer = m_tlasScratchBuffers[frame]->getHandle();
		m_tlasScratchAddresses[frame] = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);

		buildInfo.dstAccelerationStructure = m_tlases[frame]->accelerationStructure->accelerationStuctureKHR;
		buildInfo.scratchData.deviceAddress = m_tlasScratchAddresses[frame];

		VkAccelerationStructureBuildRangeInfoKHR buildOffsetInfo{ instancesCount, 0u, 0u, 0u };
		const VkAccelerationStructureBuildRangeInfoKHR *pBuildOffsetInfo = &buildOffsetInfo;

		CommandBuffer commandBuffer(asCommandPool, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
		commandBuffer.begin(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr);
		commandBuffer.memoryBarrier(
			VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		vkCmdBuildAccelerationStructuresKHR(commandBuffer.getHandle(), 1u, &buildInfo, &pBuildOffsetInfo);
		commandBuffer.end();
		commandBuffer.submitAndWait(*m_graphicsQueue);
	}
}

void MainApp::updateTlasInstances()
{
	updateGltfRtDeformation();

	const ObjInstance *objectSSBO = static_cast<const ObjInstance *>(objInstanceBuffers[currentFrame]->map());
	VkAccelerationStructureInstanceKHR *gpuInstances = static_cast<VkAccelerationStructureInstanceKHR *>(m_instBuffers[currentFrame]->map());

	const uint32_t particleBegin = to_u32(computeParticlesPushConstants.startingIndex);
	const uint32_t particleEnd = particleBegin + to_u32(computeParticlesPushConstants.particleCount);

	for (size_t i = 0; i < m_tlasInstanceSources.size(); ++i)
	{
		const TlasInstanceSource &source = m_tlasInstanceSources[i];
		// Particle transforms are produced by the integrate dispatch below; reading them here would use the
		// slot's previous contents and lag the TLAS by two frames.
		if (!source.isGltf && source.instanceIndex >= particleBegin && source.instanceIndex < particleEnd)
		{
			continue;
		}
		const glm::mat4 transform = source.isGltf
			? gltfInstances[source.instanceIndex].transform * source.node->mesh->uniformBlock.matrix
			: objectSSBO[source.instanceIndex].transform;
		gpuInstances[i].transform = toTransformMatrixKHR(transform);
	}

	m_instBuffers[currentFrame]->flush();
}

void MainApp::recordTlasBuild(CommandBuffer &commandBuffer)
{
	// Non-particle instance transforms are written from the host; particle transforms are written by the
	// integrate dispatch earlier in this command buffer. Order both before the TLAS reads the instance buffer.
	commandBuffer.memoryBarrier(
		VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

	recordGltfBlasRefits(commandBuffer);

	VkAccelerationStructureGeometryKHR topASGeometry = tlasInstanceGeometry(m_tlasInstanceAddresses[currentFrame]);
	VkAccelerationStructureBuildGeometryInfoKHR buildInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	buildInfo.flags = m_buildAccelerationStructureFlags;
	buildInfo.geometryCount = 1u;
	buildInfo.pGeometries = &topASGeometry;
	buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
	buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	buildInfo.srcAccelerationStructure = m_tlases[currentFrame]->accelerationStructure->accelerationStuctureKHR;
	buildInfo.dstAccelerationStructure = m_tlases[currentFrame]->accelerationStructure->accelerationStuctureKHR;
	buildInfo.scratchData.deviceAddress = m_tlasScratchAddresses[currentFrame];

	const uint32_t instancesCount = to_u32_checked(m_tlasInstanceSources.size());
	VkAccelerationStructureBuildRangeInfoKHR buildOffsetInfo{ instancesCount, 0u, 0u, 0u };
	const VkAccelerationStructureBuildRangeInfoKHR *pBuildOffsetInfo = &buildOffsetInfo;

	vkCmdBuildAccelerationStructuresKHR(commandBuffer.getHandle(), 1u, &buildInfo, &pBuildOffsetInfo);

	// Make the rebuilt TLAS visible to the dispatch that follows
	commandBuffer.memoryBarrier(
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
}

void MainApp::createRaytracingInstanceBuffers()
{
	const auto createStorageBuffer = [&](const void *data, VkDeviceSize dataSize, const std::string &debugName)
	{
		std::unique_ptr<Buffer> buffer = Buffer::createDeviceLocal(
			*device,
			*m_graphicsQueue,
			*frameData.commandPools[0],
			data,
			dataSize,
			VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		setDebugUtilsObjectName(device->getHandle(), buffer->getHandle(), debugName);
		return buffer;
	};

	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		m_rtInstanceBuffers[frame] = createStorageBuffer(m_rtInstances[frame].data(), m_rtInstances[frame].size() * sizeof(RtInstance), "RtInstanceBuffer #" + std::to_string(frame));
		m_gltfPrimitiveBuffers[frame] = createStorageBuffer(m_gltfPrimitiveData[frame].data(), m_gltfPrimitiveData[frame].size() * sizeof(GltfRtPrimitive), "GltfRtPrimitiveBuffer #" + std::to_string(frame));
	}
}

void MainApp::updateParticleTlasDescriptorSets()
{
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		const VkDescriptorBufferInfo instanceBufferInfo{ m_instBuffers[frame]->getHandle(), 0u, m_instBuffers[frame]->getSize() };
		particleComputeDescriptorSets[frame]->update(
		{
			writeDescriptorBuffer(particleComputeDescriptorSets[frame]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, instanceBufferInfo)
		});
	}
}

VkDeviceAddress MainApp::getBlasDeviceAddress(uint64_t blasId)
{
	if (blasId >= m_blas.size()) LOGEANDABORT("Invalid blasId");
	VkAccelerationStructureDeviceAddressInfoKHR addressInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	addressInfo.accelerationStructure = m_blas[blasId].accelerationStructure->accelerationStuctureKHR;
	return vkGetAccelerationStructureDeviceAddressKHR(device->getHandle(), &addressInfo);
}

void MainApp::createRaytracingDescriptorPool()
{
	// One set per frame so the TLAS/output bindings can differ between in-flight frames
	std::vector<VkDescriptorPoolSize> poolSizes
	{
		{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, maxFramesInFlight },
		{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxFramesInFlight },
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2u * maxFramesInFlight },
	};

	m_rtDescPool = std::make_unique<DescriptorPool>(*device, poolSizes, maxFramesInFlight, 0);
}

void MainApp::createRaytracingDescriptorLayout()
{
	VkDescriptorSetLayoutBinding tlasLayoutBinding{};
	tlasLayoutBinding.binding = 0u;
	tlasLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	tlasLayoutBinding.descriptorCount = 1u;
	tlasLayoutBinding.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
	tlasLayoutBinding.pImmutableSamplers = nullptr; // Optional

	VkDescriptorSetLayoutBinding outputImageLayoutBinding{};
	outputImageLayoutBinding.binding = 1u;
	outputImageLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	outputImageLayoutBinding.descriptorCount = 1u;
	outputImageLayoutBinding.stageFlags = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
	outputImageLayoutBinding.pImmutableSamplers = nullptr; // Optional

	VkDescriptorSetLayoutBinding rtInstanceLayoutBinding{};
	rtInstanceLayoutBinding.binding = 2u;
	rtInstanceLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	rtInstanceLayoutBinding.descriptorCount = 1u;
	rtInstanceLayoutBinding.stageFlags = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
	rtInstanceLayoutBinding.pImmutableSamplers = nullptr;

	VkDescriptorSetLayoutBinding gltfPrimitiveLayoutBinding{};
	gltfPrimitiveLayoutBinding.binding = 3u;
	gltfPrimitiveLayoutBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	gltfPrimitiveLayoutBinding.descriptorCount = 1u;
	gltfPrimitiveLayoutBinding.stageFlags = VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
	gltfPrimitiveLayoutBinding.pImmutableSamplers = nullptr;

	std::vector<VkDescriptorSetLayoutBinding> rtDescriptorSetLayoutBindings;
	rtDescriptorSetLayoutBindings.push_back(tlasLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(outputImageLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(rtInstanceLayoutBinding);
	rtDescriptorSetLayoutBindings.push_back(gltfPrimitiveLayoutBinding);

	m_rtDescSetLayout = std::make_unique<DescriptorSetLayout>(*device, rtDescriptorSetLayoutBindings);
}

void MainApp::createRaytracingDescriptorSets()
{
	for (uint32_t frame = 0u; frame < maxFramesInFlight; ++frame)
	{
		raytracingDescriptorSets[frame] = std::make_unique<DescriptorSet>(*device, *m_rtDescPool, *m_rtDescSetLayout);
		setDebugUtilsObjectName(device->getHandle(), raytracingDescriptorSets[frame]->getHandle(), "rtDescriptorSet #" + std::to_string(frame));

		VkWriteDescriptorSetAccelerationStructureKHR descASInfo{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
		descASInfo.accelerationStructureCount = 1u;
		descASInfo.pAccelerationStructures = &m_tlases[frame]->accelerationStructure->accelerationStuctureKHR;

		VkWriteDescriptorSet writeAccelerationStructure{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		writeAccelerationStructure.dstSet = raytracingDescriptorSets[frame]->getHandle();
		writeAccelerationStructure.dstBinding = 0u;
		writeAccelerationStructure.dstArrayElement = 0u;
		writeAccelerationStructure.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
		writeAccelerationStructure.descriptorCount = 1u;
		writeAccelerationStructure.pNext = &descASInfo;

		VkDescriptorImageInfo outputImageInfo{};
		outputImageInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
		outputImageInfo.imageView = outputImageViews[frame]->getHandle();
		outputImageInfo.sampler = {};

		// The buffers are allocated with at least one byte when the lists are empty; the descriptor range must not
		// exceed the allocation.
		const VkDescriptorBufferInfo rtInstanceBufferInfo{ m_rtInstanceBuffers[frame]->getHandle(), 0u, std::min(m_rtInstanceBuffers[frame]->getSize(), std::max<VkDeviceSize>(m_rtInstances[frame].size() * sizeof(RtInstance), sizeof(RtInstance))) };
		const VkDescriptorBufferInfo gltfPrimitiveBufferInfo{ m_gltfPrimitiveBuffers[frame]->getHandle(), 0u, std::min(m_gltfPrimitiveBuffers[frame]->getSize(), std::max<VkDeviceSize>(m_gltfPrimitiveData[frame].size() * sizeof(GltfRtPrimitive), sizeof(GltfRtPrimitive))) };

		raytracingDescriptorSets[frame]->update(
		{
			writeAccelerationStructure,
			writeDescriptorImage(raytracingDescriptorSets[frame]->getHandle(), 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, outputImageInfo),
			writeDescriptorBuffer(raytracingDescriptorSets[frame]->getHandle(), 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, rtInstanceBufferInfo),
			writeDescriptorBuffer(raytracingDescriptorSets[frame]->getHandle(), 3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, gltfPrimitiveBufferInfo)
		});
	}
}

// Pipeline for the ray tracer: raygen, miss, shadow miss, closest hit and any hit
void MainApp::createRaytracingPipeline()
{
	std::shared_ptr<ShaderSource> rayGenShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rgen.spv");
	std::shared_ptr<ShaderSource> rayMissShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rmiss.spv");
	std::shared_ptr<ShaderSource> rayShadowMissShader = std::make_shared<ShaderSource>("ray_tracing/raytraceShadow.rmiss.spv");
	std::shared_ptr<ShaderSource> rayClosestHitShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rchit.spv");
	std::shared_ptr<ShaderSource> rayAnyHitShader = std::make_shared<ShaderSource>("ray_tracing/raytrace.rahit.spv");

	struct SpecializationData
	{
		uint32_t maxLightCount;
		uint32_t totalMaterialCount;
	} specializationData;
	const VkSpecializationMapEntry entries[] =
	{
		{ 0u, offsetof(SpecializationData, maxLightCount), sizeof(uint32_t) },
		{ 1u, offsetof(SpecializationData, totalMaterialCount), sizeof(uint32_t) }
	};
	specializationData.maxLightCount = maxLightCount;
	specializationData.totalMaterialCount = to_u32_checked(allGltfMaterials.size());

	VkSpecializationInfo rayGenSpecializationInfo;
	rayGenSpecializationInfo.mapEntryCount = 0;
	rayGenSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayMissSpecializationInfo;
	rayMissSpecializationInfo.mapEntryCount = 0;
	rayMissSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayShadowMissSpecializationInfo;
	rayShadowMissSpecializationInfo.mapEntryCount = 0;
	rayShadowMissSpecializationInfo.dataSize = 0;
	VkSpecializationInfo rayClosestHitSpecializationInfo =
	{
		2u,
		entries,
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};
	// The any-hit shader only declares totalMaterialCount (constant_id = 1)
	VkSpecializationInfo rayAnyHitSpecializationInfo =
	{
		1u,
		&entries[1],
		to_u32(sizeof(SpecializationData)),
		&specializationData
	};

	std::vector<ShaderModule> raytracingShaderModules;
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rayGenSpecializationInfo, rayGenShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_MISS_BIT_KHR, rayMissSpecializationInfo, rayMissShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_MISS_BIT_KHR, rayShadowMissSpecializationInfo, rayShadowMissShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rayClosestHitSpecializationInfo, rayClosestHitShader);
	raytracingShaderModules.emplace_back(*device, VK_SHADER_STAGE_ANY_HIT_BIT_KHR, rayAnyHitSpecializationInfo, rayAnyHitShader);

	// Shader groups
	enum StageIndices
	{
		eRaygen,
		eMiss,
		eMissShadow,
		eClosestHit,
		eAnyHit,
		eShaderGroupCount
	};

	std::vector<VkRayTracingShaderGroupCreateInfoKHR> rtShaderGroups;
	VkRayTracingShaderGroupCreateInfoKHR group{ VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR };
	group.anyHitShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = VK_SHADER_UNUSED_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.intersectionShader = VK_SHADER_UNUSED_KHR;

	// Raygen
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eRaygen;
	rtShaderGroups.push_back(group);

	// Miss
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eMiss;
	rtShaderGroups.push_back(group);

	// Shadow Miss
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
	group.generalShader = eMissShadow;
	rtShaderGroups.push_back(group);

	// Closest hit + any hit (any hit alpha-tests masked glTF geometry)
	group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
	group.generalShader = VK_SHADER_UNUSED_KHR;
	group.closestHitShader = eClosestHit;
	group.anyHitShader = eAnyHit;
	rtShaderGroups.push_back(group);

	VkPushConstantRange pushConstantRange{ VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR, 0, sizeof(LightData) };

	std::vector<VkDescriptorSetLayout> rtDescSetLayouts = {
		m_rtDescSetLayout->getHandle(),
		globalDescriptorSetLayout->getHandle(),
		objectDescriptorSetLayout->getHandle(),
		textureDescriptorSetLayout->getHandle(),
		allGltfMaterialSamplersDescriptorSetLayout->getHandle(),
		gltfMaterialDescriptorSetLayout->getHandle()
	};

	std::vector<VkPushConstantRange> pushConstantRangeHandles{ pushConstantRange };
	std::unique_ptr<RayTracingPipelineState> rayTracingPipelineState = std::make_unique<RayTracingPipelineState>(
		std::make_unique<PipelineLayout>(*device, raytracingShaderModules, rtDescSetLayouts, pushConstantRangeHandles), rtShaderGroups
	);
	std::unique_ptr<RayTracingPipeline> rayTracingPipeline = std::make_unique<RayTracingPipeline>(*device, *rayTracingPipelineState, nullptr);

	pipelines.rayTracing.pipelineState = std::move(rayTracingPipelineState);
	pipelines.rayTracing.pipeline = std::move(rayTracingPipeline);
}

// Creating the Shader Binding Table (SBT)
void MainApp::createRaytracingShaderBindingTable()
{
	RayTracingPipelineState *rayTracingPipelineState = dynamic_cast<RayTracingPipelineState *>(pipelines.rayTracing.pipelineState.get());
	uint32_t groupCount = to_u32(rayTracingPipelineState->getRayTracingShaderGroups().size());  // raygen, 2 miss, 1 hit group (closest + any hit)
	uint32_t groupHandleSize = device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupHandleSize; // Size of a program identifier
	// Compute the actual size needed per SBT entry (round-up to alignment needed).
	uint32_t groupSizeAligned = align_up(groupHandleSize, device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	// Bytes needed for the SBT.
	VkDeviceSize sbtSize = groupCount * groupSizeAligned;

	// Fetch all the shader handles used in the pipeline. This is opaque data so we store it in a vector of bytes. The order of handles follow the stage entry.
	std::vector<uint8_t> shaderHandleStorage(sbtSize);
	VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(device->getHandle(), pipelines.rayTracing.pipeline->getHandle(), 0, groupCount, to_u32(sbtSize), shaderHandleStorage.data()));

	// Copy the handles into an aligned slot per group, then upload the table
	std::vector<uint8_t> shaderTable(sbtSize, 0u);
	for (uint32_t g = 0; g < groupCount; g++)
	{
		memcpy(shaderTable.data() + g * groupSizeAligned, shaderHandleStorage.data() + g * groupHandleSize, groupHandleSize);
	}

	m_rtSBTBuffer = Buffer::createDeviceLocal(
		*device,
		*m_graphicsQueue,
		*frameData.commandPools[0],
		shaderTable.data(),
		sbtSize,
		VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR,
		device->getPhysicalDevice().getRayTracingPipelineProperties().shaderGroupBaseAlignment);
	setDebugUtilsObjectName(device->getHandle(), m_rtSBTBuffer->getHandle(), "SBT Buffer");

	VkBufferDeviceAddressInfo bufferDeviceAddressInfo{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	bufferDeviceAddressInfo.buffer = m_rtSBTBuffer->getHandle();
	m_rtSbtAddress = vkGetBufferDeviceAddress(device->getHandle(), &bufferDeviceAddressInfo);
	m_rtSbtGroupSize = groupSizeAligned;
}

void MainApp::raytrace()
{
	debugUtilBeginLabel(frameData.commandBuffers[currentFrame][0]->getHandle(), "Raytrace");

	std::array<VkDescriptorSet, 6> descSets{
		raytracingDescriptorSets[currentFrame]->getHandle(),
		globalDescriptorSets[currentFrame]->getHandle(),
		objectDescriptorSets[currentFrame]->getHandle(),
		textureDescriptorSet->getHandle(),
		allGltfMaterialSamplersDescriptorSet->getHandle(),
		gltfMaterialDescriptorSet->getHandle()
	};
	vkCmdBindPipeline(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelines.rayTracing.pipeline->getHandle());
	vkCmdBindDescriptorSets(frameData.commandBuffers[currentFrame][0]->getHandle(), VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipelines.rayTracing.pipelineState->getPipelineLayout().getHandle(), 0,
		to_u32(descSets.size()), descSets.data(), 0, nullptr);
	vkCmdPushConstants(frameData.commandBuffers[currentFrame][0]->getHandle(), pipelines.rayTracing.pipelineState->getPipelineLayout().getHandle(),
		VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR,
		0, sizeof(RaytracingPushConstants), &raytracingPushConstants);


	std::array<VkStridedDeviceAddressRegionKHR, 4> strideAddresses{
		VkStridedDeviceAddressRegionKHR{m_rtSbtAddress + 0u * m_rtSbtGroupSize, m_rtSbtGroupSize, m_rtSbtGroupSize * 1},  // raygen
		VkStridedDeviceAddressRegionKHR{m_rtSbtAddress + 1u * m_rtSbtGroupSize, m_rtSbtGroupSize, m_rtSbtGroupSize * 2},  // miss
		VkStridedDeviceAddressRegionKHR{m_rtSbtAddress + 3u * m_rtSbtGroupSize, m_rtSbtGroupSize, m_rtSbtGroupSize * 1},  // hit
		VkStridedDeviceAddressRegionKHR{0u, 0u, 0u}                                                                       // callable
	};

	vkCmdTraceRaysKHR(frameData.commandBuffers[currentFrame][0]->getHandle(), &strideAddresses[0], &strideAddresses[1], &strideAddresses[2], &strideAddresses[3],
		swapchain->getProperties().imageExtent.width, swapchain->getProperties().imageExtent.height, 1);

	debugUtilEndLabel(frameData.commandBuffers[currentFrame][0]->getHandle());
}

} // namespace vulkr

int main()
{
	vulkr::Platform platform;
	std::unique_ptr<vulkr::MainApp> app = std::make_unique<vulkr::MainApp>(platform, "Vulkr Main");

	platform.initialize(std::move(app));
	platform.prepareApplication();

	platform.runMainProcessingLoop();
	platform.terminate();

	return EXIT_SUCCESS;
}

