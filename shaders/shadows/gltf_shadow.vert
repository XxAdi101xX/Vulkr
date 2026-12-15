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

#version 460

#extension GL_GOOGLE_include_directive : enable

#include "../gpu_types.glsl"

#define MAX_NUM_JOINTS 128
#define MAX_MORPH_TARGETS 16

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV0;
layout (location = 3) in vec2 inUV1;
layout (location = 4) in uvec4 inJoint0;
layout (location = 5) in vec4 inWeight0;
layout (location = 6) in vec4 inColor0;

layout(std140, set = 0, binding = 1) readonly buffer CurrentFrameGltfInstanceBuffer
{
	GltfInstance gltfInstances[];
} currentFrameGltfInstanceBuffer;

layout (set = 1, binding = 0) uniform UBONode
{
	mat4 matrix;
	mat4 jointMatrix[MAX_NUM_JOINTS];
	uint jointCount;
	int index;
	vec4 morphWeights[MAX_MORPH_TARGETS / 4];
	int morphTargetCount;
} node;

struct MorphTargetVertexData
{
	vec4 position;
	vec4 normal;
};

layout (set = 1, binding = 1) readonly buffer MorphTargetBuffer
{
	MorphTargetVertexData morphTargets[];
} morphTargetBuffer;

layout(push_constant) uniform ShadowPushConstants
{
	mat4 viewProj;
	uvec4 morphInfo;
	int materialIndex;
	int padding[3];
} pushConstants;

layout (location = 0) out vec2 outUV0;
layout (location = 1) out vec2 outUV1;
layout (location = 2) flat out int outMaterialIndex;

void main()
{
	const mat4 modelMatrix = currentFrameGltfInstanceBuffer.gltfInstances[gl_BaseInstance].transform;

	vec3 morphPosition = inPos;
	for (uint i = 0u; i < pushConstants.morphInfo.w; ++i)
	{
		const MorphTargetVertexData target = morphTargetBuffer.morphTargets[pushConstants.morphInfo.x + i * pushConstants.morphInfo.y + (uint(gl_VertexIndex) - pushConstants.morphInfo.z)];
		const float weight = node.morphWeights[i >> 2][i & 3u];
		morphPosition += target.position.xyz * weight;
	}

	vec4 worldPosition;
	if (node.jointCount > 0u)
	{
		const mat4 skinMat =
			inWeight0.x * node.jointMatrix[int(inJoint0.x)] +
			inWeight0.y * node.jointMatrix[int(inJoint0.y)] +
			inWeight0.z * node.jointMatrix[int(inJoint0.z)] +
			inWeight0.w * node.jointMatrix[int(inJoint0.w)];
		worldPosition = modelMatrix * node.matrix * skinMat * vec4(morphPosition, 1.0);
	}
	else
	{
		worldPosition = modelMatrix * node.matrix * vec4(morphPosition, 1.0);
	}

	outUV0 = inUV0;
	outUV1 = inUV1;
	outMaterialIndex = pushConstants.materialIndex;
	gl_Position = pushConstants.viewProj * worldPosition;
}
