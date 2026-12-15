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
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#version 460

#extension GL_GOOGLE_include_directive : enable

#include "../gpu_types.glsl"

layout (location = 0) in vec3 inPos;
layout (location = 1) in vec3 inNormal;
layout (location = 2) in vec2 inUV0;
layout (location = 3) in vec2 inUV1;
layout (location = 4) in uvec4 inJoint0;
layout (location = 5) in vec4 inWeight0;
layout (location = 6) in vec4 inColor0;

struct ShadowDrawData
{
	mat4 worldMatrix;
	uvec4 materialInfo; // x = material index
};

layout(std430, set = 0, binding = 2) readonly buffer ShadowDrawDataBuffer
{
	ShadowDrawData draws[];
} shadowDrawDataBuffer;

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
	const ShadowDrawData draw = shadowDrawDataBuffer.draws[gl_BaseInstance];
	outUV0 = inUV0;
	outUV1 = inUV1;
	outMaterialIndex = int(draw.materialInfo.x);
	gl_Position = pushConstants.viewProj * draw.worldMatrix * vec4(inPos, 1.0);
}
