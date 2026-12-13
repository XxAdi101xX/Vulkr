/**
 * Vulkan glTF model and texture loading class based on tinyglTF (https://github.com/syoyo/tinygltf)
 *
 * Copyright (C) 2018-2024 by Sascha Willems - www.saschawillems.de
 *
 * This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
 *
 * Note that this file has been modified to integrate into the Vulkr engine, but the core logic remains the same and is covered under the license above.
 */

#pragma once

#include <iostream>
#include <stdlib.h>
#include <string>
#include <fstream>
#include <vector>

#include "common/vulkan_common.h"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include "basisu_transcoder.h"

#include "tiny_gltf_v3.h"

// Changing this value here also requires changing it in the vertex shader
#define MAX_NUM_JOINTS 128u
#define MAX_MORPH_TARGETS 16u
static_assert(MAX_MORPH_TARGETS % 4u == 0u, "Morph weights are stored as vec4s in the node uniform block");

namespace vulkr
{
// Forward declarations
class Device;
class CommandPool;
class Buffer;
class Image;
}

namespace vulkr::gltf
{

struct Node;

struct BoundingBox
{
	glm::vec3 min;
	glm::vec3 max;
	bool valid = false;
	BoundingBox();
	BoundingBox(glm::vec3 min, glm::vec3 max);
	BoundingBox getAABB(glm::mat4 m);
};

struct TextureSampler
{
	VkFilter magFilter;
	VkFilter minFilter;
	VkSamplerAddressMode addressModeU;
	VkSamplerAddressMode addressModeV;
	VkSamplerAddressMode addressModeW;
};

struct Texture
{
	vulkr::Device *device;
	VkImage image;
	VmaAllocation allocation{ VK_NULL_HANDLE };
	VkImageLayout imageLayout;
	VkImageView view;
	uint32_t width, height;
	uint32_t mipLevels;
	uint32_t layerCount;
	VkDescriptorImageInfo descriptor;
	VkSampler sampler;
	void updateDescriptor();
	void destroy();
	void fromImage(const tg3_image &image, const tg3_model &model, std::string path, TextureSampler textureSampler, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue copyQueue);
};

struct Material
{
	enum AlphaMode { ALPHAMODE_OPAQUE, ALPHAMODE_MASK, ALPHAMODE_BLEND };
	AlphaMode alphaMode = ALPHAMODE_OPAQUE;
	float alphaCutoff = 1.0f;
	float metallicFactor = 1.0f;
	float roughnessFactor = 1.0f;
	glm::vec4 baseColorFactor = glm::vec4(1.0f);
	glm::vec4 emissiveFactor = glm::vec4(0.0f);
	vulkr::gltf::Texture *baseColorTexture;
	vulkr::gltf::Texture *metallicRoughnessTexture;
	vulkr::gltf::Texture *normalTexture;
	vulkr::gltf::Texture *occlusionTexture;
	vulkr::gltf::Texture *emissiveTexture;
	bool doubleSided = false;
	struct TexCoordSets
	{
		uint8_t baseColor = 0;
		uint8_t metallicRoughness = 0;
		uint8_t specularGlossiness = 0;
		uint8_t normal = 0;
		uint8_t occlusion = 0;
		uint8_t emissive = 0;
	} texCoordSets;
	struct Extension
	{
		vulkr::gltf::Texture *specularGlossinessTexture;
		vulkr::gltf::Texture *diffuseTexture;
		glm::vec4 diffuseFactor = glm::vec4(1.0f);
		glm::vec3 specularFactor = glm::vec3(0.0f);
	} extension;
	struct PbrWorkflows
	{
		bool metallicRoughness = true;
		bool specularGlossiness = false;
	} pbrWorkflows;
	VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
	int index = 0;
	bool unlit = false;
	float emissiveStrength = 1.0f;
	float normalScale = 1.0f;
};

struct MorphTargetVertex
{
	glm::vec4 position;
	glm::vec4 normal;
};

struct Primitive
{
	uint32_t firstIndex;
	uint32_t indexCount;
	uint32_t firstVertex;
	uint32_t vertexCount;
	vulkr::gltf::Material &material;
	bool hasIndices;
	glm::uvec4 morphInfo{ 0u }; // x = morph target base, y = vertex stride, z = first vertex, w = target count
	BoundingBox bb;
	Primitive(uint32_t firstIndex, uint32_t indexCount, uint32_t firstVertex, uint32_t vertexCount, Material &material);
	void setBoundingBox(glm::vec3 min, glm::vec3 max);
};

struct Mesh
{
	Device *device;
	std::vector<Primitive *> primitives;
	BoundingBox bb;
	BoundingBox aabb;
	struct UniformBuffer
	{
		std::vector<std::unique_ptr<vulkr::Buffer>> buffers;
		std::vector<VkDescriptorBufferInfo> descriptors;
		std::vector<VkDescriptorSet> descriptorSets; // Will be filled in in the vulkr.cpp code, one per frame in flight
	} uniformBuffer;
	struct UniformBlock
	{
		glm::mat4 matrix;
		glm::mat4 jointMatrix[MAX_NUM_JOINTS]{};
		uint32_t jointcount{ 0u };
		uint32_t index;
		uint32_t morphWeightsPadding[2]{}; // std140 aligns the vec4 array to 16 bytes
		glm::vec4 morphWeights[MAX_MORPH_TARGETS / 4]{};
		uint32_t morphTargetCount{ 0u };
	} uniformBlock;
	Mesh(Device *device, glm::mat4 matrix, uint32_t framesInFlight);
	~Mesh();
	void setBoundingBox(glm::vec3 min, glm::vec3 max);
};

struct Skin
{
	std::string name;
	Node *skeletonRoot = nullptr;
	std::vector<glm::mat4> inverseBindMatrices;
	std::vector<Node *> joints;
};

struct Node
{
	Node *parent;
	uint32_t index;
	std::vector<Node *> children;
	glm::mat4 matrix;
	std::string name;
	Mesh *mesh;
	Skin *skin;
	int32_t skinIndex = -1;
	glm::vec3 translation{};
	glm::vec3 scale{ 1.0f };
	glm::quat rotation{};
	BoundingBox bvh;
	BoundingBox aabb;
	bool useCachedMatrix{ false };
	glm::mat4 cachedLocalMatrix{ glm::mat4(1.0f) };
	glm::mat4 cachedMatrix{ glm::mat4(1.0f) };
	glm::mat4 localMatrix();
	glm::mat4 getMatrix();
	void update(uint32_t frameIndex);
	~Node();
};

struct AnimationChannel
{
	enum PathType { TRANSLATION, ROTATION, SCALE, WEIGHTS };
	PathType path;
	Node *node;
	uint32_t samplerIndex;
	uint32_t weightCount{ 0 };
};

struct AnimationSampler
{
	enum InterpolationType { LINEAR, STEP, CUBICSPLINE };
	InterpolationType interpolation;
	std::vector<float> inputs;
	std::vector<glm::vec4> outputsVec4;
	std::vector<float> outputs;
	glm::vec4 cubicSplineInterpolation(size_t index, float time, uint32_t stride);
	void translate(size_t index, float time, vulkr::gltf::Node *node);
	void scale(size_t index, float time, vulkr::gltf::Node *node);
	void rotate(size_t index, float time, vulkr::gltf::Node *node);
	void weights(size_t index, float time, vulkr::gltf::Node *node, uint32_t weightCount);
};

struct Animation
{
	std::string name;
	std::vector<AnimationSampler> samplers;
	std::vector<AnimationChannel> channels;
	float start = std::numeric_limits<float>::max();
	float end = std::numeric_limits<float>::min();
};

/*
 * Full glTF scene loader for the rasterization and ray-tracing paths (vulkr_main).
 *
 * This class is not used for mesh shading. The mesh-shader app has its own flattened,
 * meshlet-oriented asset loader in apps/mesh/gltf_mesh.h/.cpp.
 */
struct SceneAsset
{
	Device *device;
	uint32_t framesInFlight{ 2u };

	struct Vertex
	{
		glm::vec3 pos;
		glm::vec3 normal;
		glm::vec2 uv0;
		glm::vec2 uv1;
		glm::uvec4 joint0;
		glm::vec4 weight0;
		glm::vec4 color;
	};

	std::unique_ptr<vulkr::Buffer> vertexBuffer;
	std::unique_ptr<vulkr::Buffer> indexBuffer;
	std::unique_ptr<vulkr::Buffer> morphTargetBuffer;
	uint32_t vertexCount{ 0 };
	uint32_t morphTargetVertexCount{ 0 };

	// Retained only for models with skinned or morph-target geometry; the ray tracing path deforms
	// these on the CPU and refits the affected BLASes. Static models (e.g. Bistro) keep no CPU copy.
	std::vector<Vertex> cpuVertices;
	std::vector<MorphTargetVertex> cpuMorphTargets;

	glm::mat4 aabb;

	std::vector<Node *> nodes;
	std::vector<Node *> linearNodes;

	std::vector<Skin *> skins;

	std::vector<Texture> textures;
	std::vector<TextureSampler> textureSamplers;
	std::vector<Material> materials;
	std::vector<Animation> animations;
	std::vector<std::string> extensions;

	struct Dimensions
	{
		glm::vec3 min = glm::vec3(FLT_MAX);
		glm::vec3 max = glm::vec3(-FLT_MAX);
	} dimensions;

	struct LoaderInfo
	{
		uint32_t *indexBuffer;
		Vertex *vertexBuffer;
		size_t indexPos = 0;
		size_t vertexPos = 0;
		std::vector<MorphTargetVertex> morphTargetData;
	};

	std::string filePath;

	void destroy(Device *device);
	void loadNode(vulkr::gltf::Node *parent, const tg3_node &node, uint32_t nodeIndex, const tg3_model &model, LoaderInfo &loaderInfo, float globalscale);
	void getNodeProps(const tg3_node &node, const tg3_model &model, size_t &vertexCount, size_t &indexCount);
	void loadSkins(const tg3_model &gltfModel);
	void loadTextures(const tg3_model &gltfModel, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue transferQueue);
	VkSamplerAddressMode getVkWrapMode(int32_t wrapMode);
	VkFilter getVkFilterMode(int32_t filterMode);
	void loadTextureSamplers(const tg3_model &gltfModel);
	void loadMaterials(const tg3_model &gltfModel);
	void loadAnimations(const tg3_model &gltfModel);
	void loadFromFile(std::string filename, vulkr::Device *device, vulkr::CommandPool *commandPool, VkQueue transferQueue, float scale = 1.0f, uint32_t framesInFlight = 2u);
	void drawNode(Node *node, VkCommandBuffer commandBuffer);
	void draw(VkCommandBuffer commandBuffer);
	void calculateBoundingBox(Node *node, Node *parent);
	void getSceneDimensions();
	void updateAnimation(uint32_t index, float time, uint32_t frameIndex);
	Node *findNode(Node *parent, uint32_t index);
	Node *nodeFromIndex(uint32_t index);
};

} // vulkr