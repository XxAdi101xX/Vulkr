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

#pragma once

 // Vulkan Common
#include "common/vulkan_common.h"

// Common files
#include "common/helpers.h"
#include "common/timer.h"
#include "common/debug_util.h"

// Core Files
#include "core/instance.h"
#include "core/device.h"
#include "core/swapchain.h"
#include "core/image_view.h"
#include "core/render_pass.h"
#include "core/descriptor_set_layout.h"
#include "core/descriptor_pool.h"
#include "core/descriptor_set.h"
#include "rendering/camera_controller.h"
#include "rendering/subpass.h"
#include "rendering/shader_module.h"
#include "rendering/pipeline_state.h"
#include "core/pipeline_layout.h"
#include "core/pipeline.h"
#include "core/framebuffer.h"
#include "core/queue.h"
#include "core/command_pool.h"
#include "core/command_buffer.h"
#include "core/buffer.h"
#include "core/image.h"
#include "core/sampler.h"
#include "core/fence_pool.h"
#include "core/semaphore_pool.h"

// Platform files
#include "platform/application.h"
#include "platform/input_event.h"

// Rendering
#include "rendering/gltf_loader.h"
#include "rendering/obj_loader.h"

// GLM
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

// C++ Libraries
#include <array>
#include <algorithm>
#include <memory>
#include <numbers>
#include <string>
#include <unordered_map>
#include <vector>

namespace vulkr
{

// Every mutable render target, buffer, descriptor set and acceleration structure is duplicated per frame, so
// update() only waits for the slot it is reusing. Two resources keep FIFO acquire/present cycling.
constexpr uint32_t maxFramesInFlight{ 2u };
// TAA reads a resource written by the previous frame, so history and previous-frame snapshots need one more
// slot than the frame ring. Reusing an F-slot ring lets frame N+2 overwrite data frame N+1 still reads.
constexpr uint32_t taaFrameCount{ maxFramesInFlight + 1u };
constexpr uint32_t postProcessSetCount{ maxFramesInFlight * taaFrameCount };

/*
 * Command buffer 1: Used for setup before core rendering loop; we ensure all the setup is done before we use it again for the compute/offscreen pass
 * Command buffer 2: Used for the post processing
 * Command buffer 3: Used for image transfers
 * Command buffer 4: Used for geometry buffer pass
 */
constexpr uint32_t commandBufferCountForFrame{ 4u };
constexpr uint32_t taaDepth{ 128u }; // Number of jitter samples in the Halton sequence
constexpr uint32_t taaMaxHistoryFrames{ 15u }; // Frames the history accumulates before the blend weight stops increasing
constexpr uint32_t maxObjInstanceCount{ 1000u };
constexpr uint32_t maxGltfInstanceCount{ 1000u };
constexpr uint32_t maxLightCount{ 100u };
// Shadow maps are duplicated per frame so that a frame in flight never renders into a map the previous frame
// is still sampling.
constexpr uint32_t shadowCascadeCount{ 4u };
constexpr uint32_t shadowCascadeSize{ 2048u };
constexpr uint32_t maxPointShadowLights{ 4u };
constexpr uint32_t pointShadowFaceCount{ 6u };
constexpr uint32_t pointShadowMapSize{ 256u };
constexpr uint32_t maxSpotShadowLights{ 16u };
// Spot lights use six 90-degree cube faces like point lights. A single perspective shadow map is enough for
// narrow spot cones (a half-angle below ~45 degrees fits one face, and one map is still practical up to ~60
// degrees), but these scene spot lights reach a 90-degree half-angle (a hemisphere), which a single planar
// projection cannot cover without an extreme FOV and unusably large texels. Using the cube path for every spot
// keeps one implementation and static/dynamic layer layout; narrow spots such as the entrance spot could use
// one face instead, trading a second spot-shadow path and less uniform slot layout for fewer passes and less
// shadow memory.
constexpr uint32_t spotShadowFaceCount{ 6u };
constexpr uint32_t spotShadowMapSize{ 256u };
static_assert(spotShadowFaceCount == pointShadowFaceCount, "Point and spot cube shadow maps must share the face direction table");

// Shadow projection and filtering tunables. CPU-side depth biases are world-space distances and are converted
// to NDC in the shadow shader (or normalized by the orthographic depth range for CSM).
constexpr float tau{ 2.0f * std::numbers::pi_v<float> }; // pi times two
constexpr float shadowDepthBiasWorld{ 0.005f };
constexpr float shadowNormalBiasWorld{ 0.03f };
constexpr float shadowMapNearPlane{ 0.1f };
constexpr float shadowMapDefaultFarPlane{ 50.0f };
constexpr float shadowMapMinDepthSpan{ 0.1f };
constexpr float shadowMapClearDepth{ 1.0f };
constexpr float cubeShadowFaceFovDegrees{ 90.0f };
constexpr float shadowCascadeLogBlend{ 0.85f };
constexpr float shadowCascadeViewDistanceScale{ 2.0f };
constexpr float shadowCascadeViewDistanceMargin{ 100.0f };
constexpr float shadowCascadeDepthScale{ 2.0f };
constexpr float shadowCascadeDepthMargin{ 200.0f };
constexpr float shadowCascadeMinTexelSize{ 1e-4f };
constexpr float shadowUpVectorParallelThreshold{ 0.99f };
constexpr float csmShadowTexelSize{ 1.0f / static_cast<float>(shadowCascadeSize) };
constexpr float pointShadowTexelSize{ 1.0f / static_cast<float>(pointShadowMapSize) };
constexpr float spotShadowTexelSize{ 1.0f / static_cast<float>(spotShadowMapSize) };

// Must match DIRECTIONAL_INTENSITY_SCALE in shaders/gpu_types.glsl.
constexpr float directionalIntensityShaderScale{ 0.01f };

// Scene-format light defaults shared by LightData initialization and scene.json parsing.
constexpr float defaultLightEmitterRadius{ 0.02f };
constexpr float defaultDirectionalAngularSizeDegrees{ 1.0f };
constexpr float defaultDirectionalAngularRadius{ defaultDirectionalAngularSizeDegrees * std::numbers::pi_v<float> / 180.0f };
constexpr float defaultSpotOuterAngleDegrees{ 90.0f };
constexpr float maxSpotOuterAngleDegrees{ 180.0f };

#ifdef VULKR_DEBUG
constexpr uint32_t particlesPerAttractor{ 64u };
#else
constexpr uint32_t particlesPerAttractor{ 128u };
#endif

constexpr std::array<glm::vec3, 6> attractors = {
	glm::vec3(5.0f, 0.0f, 0.0f),
	glm::vec3(-5.0f, 0.0f, 0.0f),
	glm::vec3(0.0f, 0.0f, 5.0f),
	glm::vec3(0.0f, 0.0f, -5.0f),
	glm::vec3(0.0f, 4.0f, 0.0f),
	glm::vec3(0.0f, -8.0f, 0.0f),
};

const std::string defaultObjModelFilePath = "../../assets/obj_models/";
const std::string defaultGltfModelFilePath = "../../assets/gltf_models/";
const std::string defaultIesProfileFilePath = "../../assets/ies_profiles/";

// #define MULTI_THREAD // TODO: enabling multi-threaded loading tentatively works with rasterization but fails for the raytracing pipeline during the buildTlas second call; still a WIP
enum class RenderingTechnique
{
	FORWARD,
	RAY_TRACING,
	DEFERRED
};

/* Structs shared across the GPU and CPU */
struct CameraData
{
	alignas(16) glm::mat4 view;
	alignas(16) glm::mat4 proj;
};

enum class LightType : int32_t
{
	Point = 0,
	Directional = 1,
	Spot = 2
};

struct LightData
{
	glm::vec3 position{ 10.0f, 4.3f, 7.1f }; // Used for point and spot lights
	float intensity{ 35.0f };
	glm::vec3 color{ 1.0f, 1.0f, 1.0f };
	LightType type{ LightType::Point };
	glm::vec2 rotation{ 75.0f, 40.0f }; // Used for directional lights; represents horizontal (azimuth) and vertical (elevation) rotation in degrees
	glm::vec2 lightSize{ defaultLightEmitterRadius, defaultDirectionalAngularRadius }; // x = point/spot emitter radius (world units), y = directional angular radius (radians)
	// x = point- or spot-light shadow slot, or -1 when this light has no shadow map. The remaining channels are reserved
	// for PCSS light-size/softness parameters so the layout does not have to change again.
	glm::ivec4 shadowInfo{ -1, 0, 0, 0 };
	glm::vec3 direction{ 0.0f, 0.0f, -1.0f }; // Used for spot lights; direction the light travels
	float range{ 0.0f }; // Used for spot lights; distance cutoff, <= 0 means unlimited
	glm::vec2 coneCos{ 0.0f, 0.0f }; // Used for spot lights; x = cos(innerAngle), y = cos(outerAngle)
	uint64_t iesProfileAddress{ 0ull }; // Buffer device address of the spot's IES photometric LUT, 0 when unused
	// TODO: to support area lights, look into vector irradiance (Real time rendering page 379) where you can integrate over the various light vectors that an area light emits and convert it into a directional light source  without introducing any errors
};
static_assert(sizeof(LightData) == 96u, "LightData must remain std140-compatible with shaders/gpu_types.glsl");

struct NamedLight
{
	std::string name;
	LightData light;
};

// Matches ShadowData in shaders/shadow_sampling.glsl (std140).
struct ShadowData
{
	alignas(16) glm::mat4 directionalViewProj[shadowCascadeCount];
	alignas(16) glm::mat4 pointViewProj[maxPointShadowLights * pointShadowFaceCount];
	alignas(16) glm::vec4 cascadeSplits; // Far view depth of each cascade
	alignas(16) glm::vec4 cascadeParams; // x depth bias (NDC), y normal bias, z texel size, w directional depth range
	alignas(16) glm::vec4 pointLightPosition[maxPointShadowLights]; // xyz position, w emitter radius
	alignas(16) glm::vec4 pointLightParams[maxPointShadowLights]; // x near, y far, z world-space depth bias, w texel size
	alignas(16) glm::vec4 shadowFlags; // x = 1 when shadow sampling is enabled
	alignas(16) glm::mat4 spotViewProj[maxSpotShadowLights * spotShadowFaceCount];
	alignas(16) glm::vec4 spotParams[maxSpotShadowLights]; // x near, y far, z world-space depth bias, w texel size
};

struct ShadowPushConstants
{
	alignas(16) glm::mat4 viewProj;
	alignas(16) glm::uvec4 morphInfo;
	int materialIndex;
	int padding[3];
};
static_assert(sizeof(ShadowData) == (shadowCascadeCount + maxPointShadowLights * pointShadowFaceCount + maxSpotShadowLights * spotShadowFaceCount) * sizeof(glm::mat4) + (3u + 2u * maxPointShadowLights + maxSpotShadowLights) * sizeof(glm::vec4), "ShadowData must remain std140-compatible with shaders/shadow_sampling.glsl");
static_assert(sizeof(ShadowPushConstants) == 96u, "ShadowPushConstants must match the shadow shaders");

// Matches ShadowDrawData in shaders/shadows/gltf_shadow_static.vert (std430).
struct ShadowDrawData
{
	alignas(16) glm::mat4 worldMatrix;
	alignas(16) glm::uvec4 materialInfo; // x = material index
};
static_assert(sizeof(ShadowDrawData) == 80u, "ShadowDrawData must match shaders/shadows/gltf_shadow_static.vert");

struct ObjInstance
{
	alignas(16) glm::mat4 transform;
	alignas(16) glm::mat4 transformIT;
	alignas(8) uint64_t objIndex;
	alignas(8) uint64_t textureOffset;
	alignas(8) VkDeviceAddress vertices;
	alignas(8) VkDeviceAddress indices;
	alignas(8) VkDeviceAddress materials;
	alignas(8) VkDeviceAddress materialIndices;

	bool operator == (const ObjInstance &other) const
	{
		return
			transform == other.transform &&
			transformIT == other.transformIT &&
			objIndex == other.objIndex &&
			textureOffset == other.textureOffset &&
			vertices == other.vertices &&
			indices == other.indices &&
			materials == other.materials &&
			materialIndices == other.materialIndices;
	}

	bool operator != (const ObjInstance &other) const
	{
		return !(*this == other);
	}
};

struct GltfInstance
{
	alignas(16) glm::mat4 transform;
	alignas(8) uint64_t modelIndex;
	alignas(8) uint64_t blank; // padding; not required??
};

// Per-top-level-instance record indexed by gl_InstanceCustomIndexEXT in the ray tracing shaders.
// The OBJ path resolves the instance through the existing ObjInstance buffer; the glTF path
// resolves its primitives through GltfRtPrimitive starting at dataIndex.
struct RtInstance
{
	int32_t dataIndex{ 0 };
	int32_t kind{ 0 }; // 0: obj, 1: glTF
};

// One entry per glTF primitive geometry inside a node-mesh BLAS, indexed by dataIndex + gl_GeometryIndexEXT.
struct GltfRtPrimitive
{
	alignas(8) VkDeviceAddress vertices{ 0 };
	alignas(8) VkDeviceAddress indices{ 0 };
	int32_t materialIndex{ 0 }; // Index into allGltfMaterials / the concatenated material sampler arrays
	int32_t firstIndex{ 0 };
	int32_t firstVertex{ 0 };
	int32_t indexed{ 0 };
	int32_t baseColorTextureSet{ -1 };
	int32_t doubleSided{ 0 };
};

static_assert(sizeof(RtInstance) == 8u, "RtInstance must match the std430 layout in raytrace.rchit");
static_assert(sizeof(GltfRtPrimitive) == 40u, "GltfRtPrimitive must match the std430 layout in raytrace.rchit");

struct Particle
{
	alignas(16) glm::vec4 position; // xyz = position, w = mass
	alignas(16) glm::vec4 velocity; // xyz = velocity, w = gradient texture position
};

struct alignas(16) GltfMaterial
{
	glm::vec4 baseColorFactor;
	glm::vec4 emissiveFactor;
	glm::vec4 diffuseFactor;
	glm::vec4 specularFactor;
	float workflow;
	int colorTextureSet;
	int PhysicalDescriptorTextureSet;
	int normalTextureSet;
	int occlusionTextureSet;
	int emissiveTextureSet;
	float metallicFactor;
	float roughnessFactor;
	float alphaMask;
	float alphaMaskCutoff;
	float emissiveStrength;
	float normalScale;
};

// Push constants; note that any modifications to push constants must be matched in the shaders and offsets must be set appropriately including when multiple push constants are defined for different stages (see layout(offset = 16))
// ensure push constants fall under the max size (128 bytes is the min size so we shouldn't expect more than this); be careful of implicit padding (eg. vec3 should always be followed by a 4 byte datatype if possible or else it might pad to 16 bytes)
struct RasterizationPushConstants
{
	int lightCount{ 0 };
};

struct RaytracingPushConstants
{
	int lightCount{ 0 };
	int frameSinceViewChange{ -1 };
};

struct TaaPushConstants
{
	glm::vec2 jitter{ glm::vec2(0.0f) };
	int frameSinceViewChange{ -1 };
	int blank{ 0 }; // alignment
};

struct PostProcessPushConstants
{
	glm::vec2 imageExtent;
	glm::vec2 currentJitter;  // This frame's sub-pixel jitter in pixels (x right, y down)
	glm::vec2 previousJitter; // Jitter used to render the history image, in pixels (x right, y down)
	float historyWeight{ 0.0f }; // Weight of the history sample; 0 disables temporal accumulation
	float brightness{ 1.0f }; // Global exposure applied by the post-process resolve
};

struct ComputeParticlesPushConstants
{
	int startingIndex{ 0 };
	int particleCount{ 0 };
	float deltaTime{ 0.0f };
	int blank{ 0 }; // alignment
};

struct GltfPushConstants
{
	glm::vec3 cameraPos;
	int materialIndex{ 0 };
	int lightCount{ 0 };
	int blank{ 0 }; // Alignment; std430 places the following vec2 at offset 24
	glm::vec2 jitter{ glm::vec2(0.0f) }; // Sub-pixel jitter in normalized device coordinates
	glm::uvec4 morphInfo{ 0u }; // x = morph target base, y = vertex stride, z = first vertex, w = target count
};

struct MrtGeometryBufferPushConstants
{
	glm::uvec4 morphInfo{ 0u };
	int materialIndex{ 0 };
	int baseColorTextureSet{ -1 };
	float alphaMaskCutoff{ 0.0f };
	int alphaMask{ 0 };
	float baseColorAlpha{ 1.0f };
};

// OBJ geometry is drawn with its own MRT pipeline, so it only needs the start of the model's block in the
// combined material buffer; the per-triangle material comes from the instance's material-index buffer address.
struct MrtGeometryBufferObjPushConstants
{
	int materialOffset{ 0 };
};

struct DeferredShadingPushConstants
{
	glm::vec3 cameraPos;
	int lightCount{ 0 };
};

/* CPU only structs */

// Holds all of the necessary rendering data to display a .obj file model
struct ObjModelRenderingData
{
	std::string objFilePath;
	uint64_t txtOffset;
	uint32_t verticesCount;
	uint32_t indicesCount;
	std::unique_ptr<Buffer> vertexBuffer;
	std::unique_ptr<Buffer> indexBuffer;
	std::unique_ptr<Buffer> materialsBuffer;
	std::unique_ptr<Buffer> materialsIndexBuffer;
	// Start of this model's converted materials in allGltfMaterials, alongside the glTF materials
	uint32_t materialBufferOffset{ 0 };
	// OBJ diffuse texture index per material (-1 when untextured); resolved against txtOffset in the bindless set
	std::vector<int32_t> materialTextureIDs;
	// Local-space bounds used to cull shadow casters; invalid models are always submitted.
	glm::vec3 boundsMin{ 0.0f };
	glm::vec3 boundsMax{ 0.0f };
	bool boundsValid{ false };
};

// PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES reuses the metallic-roughness lighting path for converted OBJ
// materials, whose diffuse textures are stored in SRGB image views (the sampler has already decoded them).
enum PBRWorkflows { PBR_WORKFLOW_METALLIC_ROUGHNESS = 0, PBR_WORKFLOW_SPECULAR_GLOSINESS = 1, PBR_WORKFLOW_METALLIC_ROUGHNESS_SRGB_TEXTURES = 2 };

// Holds all of the necessary rendering data to display a .gltf file model
struct GltfModelRenderingData
{
	std::string filePath;
	gltf::SceneAsset gltfModel;
	std::unique_ptr<Buffer> materialsBuffer;
	std::unique_ptr<DescriptorSet> materialsBufferDescriptorSet;
	uint32_t materialBufferOffset;
	float animationTime{ 0.0f };
	uint32_t activeAnimationIndex{ 0 };
	// Node indices targeted by at least one animation channel. These nodes must update the dynamic point-light
	// shadow layer even when they are not skinned or morph-targeted.
	std::vector<bool> animatedNodeFlags;
	// Whether this model has any static or dynamic primitives; lets dynamic shadow passes skip static-only
	// models such as Bistro without walking their full node hierarchy for every cube face.
	bool hasStaticShadowCasters{ false };
	bool hasDynamicShadowCasters{ false };
	// Lights imported from the scene.json sitting next to a glTF asset, if one exists. Copied into sceneLights
	// (transformed by the instance matrix) when the instance is created.
	std::vector<NamedLight> sceneLighting;
};

struct PipelineData
{
	std::unique_ptr<Pipeline> pipeline;
	std::unique_ptr<PipelineState> pipelineState;
};

struct AccelerationStructure
{
	AccelerationStructure(Device &device) : device(device)
	{
	}

	~AccelerationStructure()
	{
		buffer.reset();
		vkDestroyAccelerationStructureKHR(device.getHandle(), accelerationStuctureKHR, nullptr);
	}

	Device &device;
	VkAccelerationStructureKHR accelerationStuctureKHR = VK_NULL_HANDLE;
	std::unique_ptr<Buffer> buffer;
};

// Inputs used to build the bottom-level acceleration structure.
struct BlasInput
{
	// Data used to build acceleration structure geometry
	std::vector<VkAccelerationStructureGeometryKHR> asGeometry;
	std::vector<VkAccelerationStructureBuildRangeInfoKHR> asBuildRangeInfo;
};

// Bottom-level acceleration structure, along with the information needed to re-build it.
struct BlasEntry
{
	BlasEntry(BlasInput input_) : input(input_)
	{
	}

	~BlasEntry()
	{
		accelerationStructure.reset();
	}

	// User provided input.
	BlasInput input;

	// VkAccelerationStructureKHR plus extra info needed for our memory allocator.
	std::unique_ptr<AccelerationStructure> accelerationStructure; // This struct will be initialized externally

	// Additional parameters for acceleration structure builds
	VkBuildAccelerationStructureFlagsKHR flags = 0;

	// Scratch memory required for an update build of this BLAS
	VkDeviceSize buildScratchSize{ 0 };
};

struct Tlas
{
	std::unique_ptr<AccelerationStructure> accelerationStructure;
	VkBuildAccelerationStructureFlagsKHR flags = 0;
};

/* MainApp class */
class MainApp : public Application
{
public:
	MainApp(Platform &platform, std::string name);

	~MainApp();

	virtual void prepare() override;

	virtual void update() override;

	virtual float getUncappedFps() const override;

	virtual void recreateSwapchain() override;

	virtual void handleInputEvents(const InputEvent &inputEvent) override;

	virtual void handleFocusChange(bool isFocused) override;
private:
	/* IMPORTANT NOTICE: To enable/disable features, depending on whether it's core or packed into another feature extension struct, you might have to go into device.cpp to enabled them through another struct using the pNext chain */
	const std::vector<const char *> deviceExtensions{
		VK_KHR_SWAPCHAIN_EXTENSION_NAME, // Required to have access to the swapchain and render images to the screen
		VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, // Required by VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME
		VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, // To build acceleration structures
		VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, // Provides access to vkCmdTraceRaysKHR
		VK_EXT_HOST_QUERY_RESET_EXTENSION_NAME, // Provides access to vkResetQueryPool
		VK_KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION_NAME, // Required to use debugPrintfEXT in shaders
		VK_KHR_SHADER_DRAW_PARAMETERS_EXTENSION_NAME,
		VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME
	};

	std::unique_ptr<Instance> m_instance{ nullptr };
	VkSurfaceKHR m_surface{ VK_NULL_HANDLE };
	std::unique_ptr<Device> device{ nullptr };
	Queue *m_graphicsQueue{ VK_NULL_HANDLE };
	Queue *m_computeQueue{ VK_NULL_HANDLE };
	Queue *m_presentQueue{ VK_NULL_HANDLE };
	Queue *m_transferQueue{ VK_NULL_HANDLE };
	uint32_t m_workGroupSize;

	std::unique_ptr<Swapchain> swapchain{ nullptr };

	struct RenderPassData
	{
		std::unique_ptr<RenderPass> renderPass{ nullptr };
		std::vector<Subpass> subpasses;
		std::vector<VkAttachmentReference2> inputAttachments;
		std::vector<VkAttachmentReference2> colorAttachments;
		std::vector<VkAttachmentReference2> resolveAttachments;
		std::vector<VkAttachmentReference2> depthStencilAttachments;
		std::vector<uint32_t> preserveAttachments;

		/* Releases the render pass and clears the attachment references it was built from */
		void reset();
	};

	// Forward rendering main render pass
	RenderPassData mainRenderPass;
	// Deferred rendering render passes
	RenderPassData mrtGeometryBufferRenderPass;
	RenderPassData deferredShadingRenderPass;
	// Directional CSM and point-light cube faces are rendered depth-only into this pass
	RenderPassData shadowRenderPass;
	// Post processing render pass (TAA resolve)
	RenderPassData postRenderPass;
	// UI composite render pass (ImGui is kept out of the TAA history)
	RenderPassData postProcessUiRenderPass;

	std::unique_ptr<DescriptorSetLayout> globalDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> objectDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> textureDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> postProcessingDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> taaDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> particleComputeDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> gltfMaterialSamplersDescriptorSetLayout{ nullptr }; // Contains the samplers for a specific material
	std::unique_ptr<DescriptorSetLayout> allGltfMaterialSamplersDescriptorSetLayout{ nullptr }; // Contains all the samplers for all materials
	std::unique_ptr<DescriptorSetLayout> gltfNodeDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> gltfMaterialDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorSetLayout> geometryBufferDescriptorSetLayout{ nullptr };
	std::unique_ptr<DescriptorPool> descriptorPool;
	std::unique_ptr<DescriptorPool> imguiPool;

	std::unique_ptr<Sampler> textureSampler{ nullptr };
	std::unique_ptr<Sampler> gBufferSampler{ nullptr };
	std::unique_ptr<Sampler> taaSampler{ nullptr }; // Linear filtering, clamped to edge; used to reproject the TAA history
	std::unique_ptr<Sampler> shadowSampler{ nullptr }; // Comparison sampler for the CSM and point-light depth maps
	std::unique_ptr<Sampler> shadowDepthSampler{ nullptr }; // Unfiltered raw depth sampler for PCSS blocker search

	std::unique_ptr<SemaphorePool> semaphorePool;
	std::unique_ptr<FencePool> fencePool;
	std::vector<VkFence> imagesInFlight;

	std::unique_ptr<CameraController> cameraController;
	std::unique_ptr<Timer> drawingTimer;

	std::array<glm::vec2, taaDepth> haltonSequence;
	glm::vec2 previousTaaJitter{ glm::vec2(0.0f) }; // Pixel jitter used to render the history image

	struct FrameData
	{
		std::array<std::unique_ptr<Framebuffer>, maxFramesInFlight> offscreenFramebuffers;
		std::array<std::unique_ptr<Framebuffer>, maxFramesInFlight> postProcessFramebuffers;
		std::array<std::unique_ptr<Framebuffer>, maxFramesInFlight> geometryBufferFramebuffers;
		std::array<std::unique_ptr<Framebuffer>, maxFramesInFlight> deferredShadingFramebuffers;

		std::array<VkSemaphore, maxFramesInFlight> imageAvailableSemaphores;
		std::array<VkSemaphore, maxFramesInFlight> geometryBufferPopulationFinishedSemaphores;
		std::array<VkSemaphore, maxFramesInFlight> offscreenRenderingFinishedSemaphores;
		std::array<VkSemaphore, maxFramesInFlight> postProcessRenderingFinishedSemaphores;
		// One semaphore per swapchain image: a binary semaphore that was signalled for a presentation cannot be
		// signalled again until that presentation has finished, which is only guaranteed once the image is re-acquired
		std::vector<VkSemaphore> outputImageCopyFinishedSemaphores;
		std::array<VkFence, maxFramesInFlight> inFlightFences;

		std::array<std::unique_ptr<CommandPool>, maxFramesInFlight> commandPools;
		std::array<std::array<std::shared_ptr<CommandBuffer>, commandBufferCountForFrame>, maxFramesInFlight> commandBuffers;
	} frameData;

	// Clear values
	std::vector<VkClearValue> offscreenFramebufferClearValues;
	std::vector<VkClearValue> geometryBufferFramebufferClearValues;
	std::vector<VkClearValue> deferredShadingFramebufferClearValues;

	// Per-frame buffers (indexed by currentFrame)
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> lightBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> cameraBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> shadowDataBuffers;
	// Per-frame host-visible buffers for batched shadow casters: per-draw glTF transforms/materials and
	// indirect draw commands for glTF and OBJ shadow passes.
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> shadowDrawDataBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> shadowIndirectBuffers;
	uint32_t shadowDrawDataCapacity{ 0u };
	uint32_t shadowIndirectCommandCapacity{ 0u };
	uint32_t shadowDrawDataCursor{ 0u };
	uint32_t shadowIndirectCursor{ 0u };
	std::array<std::unique_ptr<Buffer>, taaFrameCount> previousFrameCameraBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> objInstanceBuffers;
	std::array<std::unique_ptr<Buffer>, taaFrameCount> previousFrameObjInstanceBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> particleBuffers;
	// Setup-only buffers
	std::unique_ptr<Buffer> gltfInstanceBuffer;
	std::unique_ptr<Buffer> gltfMaterialsBuffer;
	// Resampled IES photometric LUTs addressed by LightData::iesProfileAddress
	std::unique_ptr<Buffer> iesProfileBuffer;
	std::unordered_map<std::string, uint64_t> iesProfileAddresses;

	std::vector<GltfMaterial> allGltfMaterials{};

	// Per-frame render targets (indexed by currentFrame); TAA history uses its own taaFrameCount ring
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> outputImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> postProcessImageViews;
	std::array<std::unique_ptr<ImageView>, taaFrameCount> historyImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> velocityImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> positionImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> normalImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> uv0ImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> uv1ImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> color0ImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> materialIndexImageViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> depthImageViews;
	// Shadow maps: four directional cascades and six faces for every point-light slot, per frame. Each group is a
	// 2D array image sampled through one descriptor; the non-owning layer views expose individual layers as
	// framebuffer attachments.
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> csmShadowViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> pointShadowViews;
	std::array<std::unique_ptr<ImageView>, maxFramesInFlight> spotShadowViews;
	std::array<std::array<std::unique_ptr<ImageView>, shadowCascadeCount>, maxFramesInFlight> csmShadowLayerViews;
	std::array<std::array<std::unique_ptr<ImageView>, maxPointShadowLights * pointShadowFaceCount>, maxFramesInFlight> pointShadowLayerViews;
	std::array<std::array<std::unique_ptr<ImageView>, maxSpotShadowLights * spotShadowFaceCount>, maxFramesInFlight> spotShadowLayerViews;
	std::array<std::array<std::unique_ptr<Framebuffer>, shadowCascadeCount>, maxFramesInFlight> csmShadowFramebuffers;
	std::array<std::array<std::unique_ptr<Framebuffer>, maxPointShadowLights * pointShadowFaceCount>, maxFramesInFlight> pointShadowFramebuffers;
	std::array<std::array<std::unique_ptr<Framebuffer>, maxSpotShadowLights * spotShadowFaceCount>, maxFramesInFlight> spotShadowFramebuffers;
	// Cached static layers for point-light cube faces and spot projection maps. Unlike the per-frame dynamic
	// maps above, these are rendered only when a light or a static caster changes.
	std::unique_ptr<ImageView> staticPointShadowView;
	std::array<std::unique_ptr<ImageView>, maxPointShadowLights * pointShadowFaceCount> staticPointShadowLayerViews;
	std::array<std::unique_ptr<Framebuffer>, maxPointShadowLights * pointShadowFaceCount> staticPointShadowFramebuffers;
	std::unique_ptr<ImageView> staticSpotShadowView;
	std::array<std::unique_ptr<ImageView>, maxSpotShadowLights * spotShadowFaceCount> staticSpotShadowLayerViews;
	std::array<std::unique_ptr<Framebuffer>, maxSpotShadowLights * spotShadowFaceCount> staticSpotShadowFramebuffers;
	bool staticShadowMapsDirty{ true };
	ShadowData shadowData{};

	// Per-frame descriptor sets; post-processing and TAA sets use their own rings
	std::array<std::unique_ptr<DescriptorSet>, maxFramesInFlight> globalDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, maxFramesInFlight> objectDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, postProcessSetCount> postProcessingDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, taaFrameCount> taaDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, maxFramesInFlight> particleComputeDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, maxFramesInFlight> raytracingDescriptorSets;
	std::array<std::unique_ptr<DescriptorSet>, maxFramesInFlight> geometryBufferDescriptorSets;
	// Shared descriptor sets
	std::unique_ptr<DescriptorSet> textureDescriptorSet; // This is currently only read by shaders
	std::unique_ptr<DescriptorSet> allGltfMaterialSamplersDescriptorSet;
	std::unique_ptr<DescriptorSet> gltfMaterialDescriptorSet;

	size_t currentFrame{ 0 };
	uint64_t frameCounter{ 0 };

	VkQueryPool m_frameTimeQueryPool{ VK_NULL_HANDLE };
	float m_timestampPeriod{ 0.0f };
	uint32_t m_timestampValidBits{ 0u };
	double m_gpuFrameSeconds{ 0.0 };
	float m_uncappedFps{ 0.0f };

	uint32_t getHistoryWriteIndex() const { return static_cast<uint32_t>(frameCounter % taaFrameCount); }
	// The previous frame wrote this slot; TAA reads it before the current slot is overwritten
	uint32_t getHistoryReadIndex() const { return static_cast<uint32_t>((frameCounter + maxFramesInFlight) % taaFrameCount); }
	uint32_t getTaaSetIndex() const { return static_cast<uint32_t>(frameCounter % taaFrameCount); }
	uint32_t getPostProcessSetIndex() const { return to_u32(currentFrame) * taaFrameCount + static_cast<uint32_t>(frameCounter % taaFrameCount); }

	RenderingTechnique activeRenderingTechnique{ RenderingTechnique::FORWARD };
	bool temporalAntiAliasingEnabled{ false };
	bool shadowMapsDisabled{ false };

	RasterizationPushConstants rasterizationPushConstants;
	RaytracingPushConstants raytracingPushConstants;
	TaaPushConstants taaPushConstants;
	PostProcessPushConstants postProcessPushConstants;
	ComputeParticlesPushConstants computeParticlesPushConstants;
	GltfPushConstants gltfPushConstants;
	MrtGeometryBufferPushConstants mrtGeometryBufferPushConstants;
	MrtGeometryBufferObjPushConstants mrtGeometryBufferObjPushConstants;
	DeferredShadingPushConstants deferredShadingPushConstants;

	struct Pipelines
	{
		PipelineData pbr;
		PipelineData pbrDoubleSided;
		PipelineData offscreen;
		PipelineData postProcess;
		PipelineData computeParticleCalculate;
		PipelineData computeParticleIntegrate;
		PipelineData rayTracing;
		PipelineData mrtGeometryBuffer;
		PipelineData mrtGeometryBufferObj;
		PipelineData mrtGeometryBufferDoubleSided;
		PipelineData mrtGeometryBufferAlphaTest;
		PipelineData mrtGeometryBufferAlphaTestDoubleSided;
		PipelineData deferredShading;
		PipelineData shadowGltf;
		PipelineData shadowGltfStatic;
		PipelineData shadowGltfPoint;
		PipelineData shadowGltfStaticPoint;
		PipelineData shadowGltfSpot;
		PipelineData shadowGltfStaticSpot;
		PipelineData shadowObj;
		PipelineData shadowObjPoint;
		PipelineData shadowObjSpot;
	} pipelines;

	std::vector<GltfModelRenderingData> gltfModelRenderingDataList;
	std::vector<ObjModelRenderingData> objModelRenderingDataList;
	std::vector<std::unique_ptr<ImageView>> textureImageViews;
	std::vector<ObjInstance> objInstances;
	// Parallel to objInstances: true when that instance is animated and must update the dynamic shadow layer.
	std::vector<bool> objInstanceDynamicShadow;
	std::vector<GltfInstance> gltfInstances;
	std::vector<LightData> sceneLights;
	// Parallel to sceneLights: display names for the ImGui light list
	std::vector<std::string> sceneLightNames;

	bool haveLightsUpdated{ false };

	VkDeviceSize particleBufferSize{ 0 };
	std::vector<Particle> allParticleData;

	// Subroutines
	enum class AlphaMaskFilter
	{
		ALL,
		OPAQUE_ONLY,
		MASKED_ONLY
	};

	enum class ShadowCasterFilter
	{
		ALL,
		STATIC,
		DYNAMIC
	};

	void drawImGuiInterface();
	void animateWusonInstances();
	void computeParticles();
	void renderNode(PipelineData *pipelineData, vulkr::gltf::Node *node, uint32_t instanceIndex, uint32_t modelIndex, AlphaMaskFilter alphaMaskFilter, bool doubleSided);
	void dataUpdatePerFrame();
	void updateGltfAnimations(float deltaTime);
	void rasterizeObj();
	void rasterizeObjDeferred();
	void rasterizeGltf();
	void initiateDeferredShadingPass();
	void postProcess();
	void cleanupSwapchain();
	void createInstance();
	void createSurface();
	void createDevice();
	void createSwapchain();
	void createImageResourcesForFrames();
	void createMainRenderPass();
	void createPostRenderPass();
	void createPostProcessUiRenderPass();
	void createMrtGeometryBufferRenderPass();
	void createDeferredShadingRenderPass();
	void createDescriptorSetLayouts();
	void createMainRasterizationPipeline();
	void createPbrRasterizationPipeline();
	void createMrtGeometryBufferPipeline();
	void createDeferredShadingPipeline();
	void createPostProcessingPipeline();
	void createParticleCalculateComputePipeline();
	void createParticleIntegrateComputePipeline();
	void createFramebuffers();
	void createCommandPools();
	void createCommandBuffers();
	void createDepthResources();
	std::unique_ptr<Image> createTextureImage(const std::string &filename); // Reads a texture file and populate the texture image with the contents
	void createTextureSampler();
	void createGBufferSampler();
	void createTaaSampler();
	void loadTextureImages(const std::vector<std::string> &textureFiles);
	void createVertexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader);
	void createIndexBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader);
	void createMaterialBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader);
	void createMaterialBuffer(GltfModelRenderingData &gltfModelRenderingData);
	void createMaterialIndicesBuffer(ObjModelRenderingData &objModelRenderingData, const ObjLoader &objLoader);
	void createUniformBuffers();
	void createSSBOs();
	void createShadowRenderPass();
	void createShadowResources();
	void createShadowFramebuffers();
	void createShadowPipelines();
	void createShadowBatchBuffers();
	void updateShadowData();
	void renderShadowMaps();
	void renderStaticShadowMaps();
	void drawGltfShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj);
	void drawGltfStaticShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj);
	void drawObjShadowCasters(VkCommandBuffer commandBuffer, PipelineData &pipelineData, const glm::mat4 &viewProj, ShadowCasterFilter filter);
	void prepareParticleData();
	void createDescriptorPool();
	void createDescriptorSets();
	void setupNodeDescriptorSet(vulkr::gltf::Node *node, Buffer *morphTargetBuffer);
	void createSceneLights();
	void createIesProfiles();
	void loadGltfModel(const std::string &gltfFilePath);
	void loadObjModel(const std::string &objFilePath);
	void createObjInstance(const std::string &objFilePath, glm::mat4 transform);
	void createGltfInstance(const std::string &gltfFilePath, glm::mat4 transform);
	void loadModels();
	uint64_t getObjModelIndex(const std::string &name);
	uint64_t getGltfModelIndex(const std::string &name);
	void createSceneInstances();
	void createSemaphoreAndFencePools();
	void createFrameTimeQueryPool();
	void readFrameTime();
	void updateUncappedFps(double cpuFrameSeconds);
	void setupSynchronizationObjects();
	void setupTimer();
	void initializeHaltonSequenceArray();
	void setupCamera();
	void initializeImGui();
	void resetFrameSinceViewChange();
	void initializeBufferData();

	// Raytracing member variables
	std::vector<BlasEntry> m_blas; // Static BLASes plus per-frame BLASes for deformed meshes
	std::array<std::unique_ptr<Tlas>, maxFramesInFlight> m_tlases;
	std::array<std::vector<VkAccelerationStructureInstanceKHR>, maxFramesInFlight> m_accelerationStructureInstances;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> m_instBuffers; // Instance buffer containing the matrices and BLAS ids
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> m_tlasScratchBuffers; // Scratch memory reused by every TLAS rebuild
	std::array<VkDeviceAddress, maxFramesInFlight> m_tlasScratchAddresses{};
	std::array<VkDeviceAddress, maxFramesInFlight> m_tlasInstanceAddresses{};

	// glTF ray tracing data. The TLAS instance custom index selects a record in m_rtInstances.
	struct GltfBlasEntry
	{
		uint32_t modelIndex;
		uint32_t blasIndex;
		uint32_t primitiveBase;
		vulkr::gltf::Node *node;
	};
	std::array<std::vector<GltfBlasEntry>, maxFramesInFlight> m_gltfBlasEntries;
	std::array<std::vector<GltfRtPrimitive>, maxFramesInFlight> m_gltfPrimitiveData;
	std::array<std::vector<RtInstance>, maxFramesInFlight> m_rtInstances;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> m_rtInstanceBuffers;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> m_gltfPrimitiveBuffers;

	// Per-node mesh whose vertices are deformed (skinned/morph) every frame. Each entry owns a
	// host-visible vertex buffer and a BLAS per frame, refitted after each update.
	struct GltfDynamicMesh
	{
		uint32_t modelIndex{ 0 };
		vulkr::gltf::Node *node{ nullptr };
		std::array<uint32_t, maxFramesInFlight> blasIndices{};
		std::array<std::unique_ptr<Buffer>, maxFramesInFlight> vertexBuffers;
		std::array<VkDeviceAddress, maxFramesInFlight> vertexAddresses{};
		std::vector<vulkr::gltf::SceneAsset::Vertex> deformedVertices;
		std::array<std::vector<const VkAccelerationStructureBuildRangeInfoKHR *>, maxFramesInFlight> buildRangeOffsets;
	};
	std::vector<GltfDynamicMesh> m_gltfDynamicMeshes;
	std::array<std::unique_ptr<Buffer>, maxFramesInFlight> m_gltfDynamicScratchBuffers;

	// Source for refreshing a TLAS instance transform every frame
	struct TlasInstanceSource
	{
		bool isGltf;
		uint32_t instanceIndex; // OBJ instance index or glTF instance index
		vulkr::gltf::Node *node; // glTF only
	};
	std::vector<TlasInstanceSource> m_tlasInstanceSources;

	std::unique_ptr<DescriptorPool> m_rtDescPool;
	std::unique_ptr<DescriptorSetLayout> m_rtDescSetLayout;

	VkBuildAccelerationStructureFlagsKHR m_buildAccelerationStructureFlags = 0;
	const VkBufferUsageFlags m_rayTracingBufferUsageFlags = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

	std::unique_ptr<Buffer> m_rtSBTBuffer; // The raytracing shader binding table
	VkDeviceAddress m_rtSbtAddress{ 0 };
	uint32_t m_rtSbtGroupSize{ 0 };

	// Raytracing helpers
	VkDeviceAddress getBlasDeviceAddress(uint64_t blasId);
	BlasInput objectToVkGeometryKHR(size_t objModelIndex);
	BlasInput gltfNodeToVkGeometryKHR(uint32_t gltfModelIndex, vulkr::gltf::Node *node, VkDeviceAddress vertexAddress, uint32_t frameIndex);
	bool gltfNodeNeedsDeformation(const vulkr::gltf::Node *node) const;
	void updateGltfRtDeformation();
	void recordGltfBlasRefits(CommandBuffer &commandBuffer);
	std::unique_ptr<AccelerationStructure> createAccelerationStructure(VkAccelerationStructureCreateInfoKHR &accelerationStructureInfo);

	// Raytracing core subroutines
	void buildBlas();
	void buildTlas();
	void updateTlasInstances();
	void recordTlasBuild(CommandBuffer &commandBuffer);
	void createRaytracingInstanceBuffers();
	void updateParticleTlasDescriptorSets();

	void createRaytracingDescriptorPool();
	void createRaytracingDescriptorLayout();
	void createRaytracingDescriptorSets();

	void createRaytracingPipeline();
	void createRaytracingShaderBindingTable(); // https://www.willusher.io/graphics/2019/11/20/the-sbt-three-ways is a great resource on how the SBT works and how we should be organizing our shaders into primary and occlusion hit groups

	void raytrace();
}; // class MainApp

} // namespace vulkr