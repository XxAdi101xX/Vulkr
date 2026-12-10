// Shared glTF ray tracing data, descriptor bindings and vertex fetch helpers.
// Include after ../common.glsl from a shader stage that declares
// GL_EXT_buffer_reference2, GL_EXT_scalar_block_layout and GL_EXT_nonuniform_qualifier.

#ifndef GLTF_RAY_COMMON_GLSL
#define GLTF_RAY_COMMON_GLSL

layout(constant_id = 1) const uint totalMaterialCount = 1;

// Must match RtInstance in main_app.h
struct RtInstance
{
	int dataIndex; // OBJ: instance index in objectBuffer; glTF: first GltfRtPrimitive
	int kind;      // 0: OBJ, 1: glTF
};

// Must match GltfRtPrimitive in main_app.h
struct GltfRtPrimitive
{
	uint64_t vertices;
	uint64_t indices;
	int materialIndex;
	int firstIndex;
	int firstVertex;
	int indexed;
	int baseColorTextureSet;
	int doubleSided;
};

layout(std430, set = 0, binding = 2) readonly buffer RtInstanceBuffer {
	RtInstance rtInstances[];
} rtInstanceBuffer;
layout(std430, set = 0, binding = 3) readonly buffer GltfPrimitiveBuffer {
	GltfRtPrimitive primitives[];
} gltfPrimitiveBuffer;

// SceneAsset::Vertex is 88 bytes: position (3 floats), normal (3), uv0 (2), uv1 (2),
// joint0 (uvec4), weight0 (vec4), color (vec4). Read it as flat floats so the shader does
// not depend on scalar/relaxed block layout being enabled on the device.
layout(buffer_reference, scalar) buffer GltfVertexBuffer { float data[]; };
layout(buffer_reference, scalar) buffer GltfIndices { uint i[]; };

struct GltfVertexFetch
{
	vec3 position;
	vec3 normal;
	vec2 uv0;
	vec2 uv1;
	vec4 color;
};

const uint gltfVertexStrideInFloats = 22u; // 88 bytes

GltfVertexFetch fetchGltfVertex(GltfVertexBuffer vertexBuffer, uint vertexIndex)
{
	const uint base = vertexIndex * gltfVertexStrideInFloats;
	GltfVertexFetch vertex;
	vertex.position = vec3(vertexBuffer.data[base + 0u], vertexBuffer.data[base + 1u], vertexBuffer.data[base + 2u]);
	vertex.normal = vec3(vertexBuffer.data[base + 3u], vertexBuffer.data[base + 4u], vertexBuffer.data[base + 5u]);
	vertex.uv0 = vec2(vertexBuffer.data[base + 6u], vertexBuffer.data[base + 7u]);
	vertex.uv1 = vec2(vertexBuffer.data[base + 8u], vertexBuffer.data[base + 9u]);
	vertex.color = vec4(vertexBuffer.data[base + 18u], vertexBuffer.data[base + 19u], vertexBuffer.data[base + 20u], vertexBuffer.data[base + 21u]);
	return vertex;
}

// One texture array per material (not per model), matching the deferred shading path
layout(set = 4, binding = 0) uniform sampler2D colorMap[totalMaterialCount];
layout(set = 4, binding = 1) uniform sampler2D physicalDescriptorMap[totalMaterialCount];
layout(set = 4, binding = 2) uniform sampler2D normalMap[totalMaterialCount];
layout(set = 4, binding = 3) uniform sampler2D aoMap[totalMaterialCount];
layout(set = 4, binding = 4) uniform sampler2D emissiveMap[totalMaterialCount];
layout(std430, set = 5, binding = 0) readonly buffer GltfMaterialBuffer {
	GltfMaterial materials[];
} gltfMaterialBuffer;

#endif // GLTF_RAY_COMMON_GLSL
