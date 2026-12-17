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

layout(location = 0) in vec3 inPosition;

layout(std140, set = 0, binding = 0) readonly buffer CurrentFrameObjInstanceBuffer
{
	ObjInstance objInstances[];
} currentFrameObjInstanceBuffer;

layout(push_constant) uniform ShadowPushConstants
{
	mat4 viewProj;
	uvec4 morphInfo;
	int materialIndex;
	int padding[3];
} pushConstants;

void main()
{
	const mat4 modelMatrix = currentFrameObjInstanceBuffer.objInstances[gl_InstanceIndex].transform;
	gl_Position = pushConstants.viewProj * modelMatrix * vec4(inPosition, 1.0);
}
